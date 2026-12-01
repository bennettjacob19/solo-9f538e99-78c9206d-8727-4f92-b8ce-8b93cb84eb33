"""Orchestration of one mixed-precision training step across two processes.

Protocol implemented here (one HTTP request == one synchronized step attempt):

1. **Round 1** – both process groups compute an FP32 MSE gradient per segment,
   multiply by the loss scale, and cast to FP16.  Reports from both workers are
   collected before any decision is made.
2. If **either** process overflowed, *both* sides' scaled FP16 gradients for
   that round are discarded.  The scale is halved and exactly one retry round
   runs over the original samples.
3. The retry may **reuse** previously computed, unscaled FP32 gradients.  The
   number of reused segments is capped by ``reuse_segment_limit``; the reading
   points that must be recomputed are capped by ``recompute_point_limit``.  If
   the plan fits both budgets the retry *must* run; if it does not fit, the
   original training state is returned untouched.
4. If the retry still overflows, the original training state is returned and
   nothing is applied.
5. When a round has both sides finite, its FP16 gradients are unscaled by that
   round's scale, averaged by sample (point-count weighted), and applied with
   exactly one momentum update; the step number advances by one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .mathcore import momentum_update, sample_weighted_average
from .records import (
    ComparisonRecord,
    FinalStateRecord,
    ProcessRecord,
    RoundRecord,
    SegmentRecord,
    encode_components,
    input_summary,
    record_request_digest,
    stable_meta,
)
from .schemas import (
    CalibrationParameters,
    ProcessRoundReport,
    RetainedSample,
    RetentionReport,
    RetryLimits,
    RetryPlan,
    RoundReport,
    SampleGroup,
    TrainingRequest,
    TrainingResult,
)
from .worker import DualProcessGroup, WorkerFailure

DEFAULT_REUSE_SEGMENT_LIMIT = int(
    os.environ.get("CALIBRATION_REUSE_SEGMENT_LIMIT", "4")
)
DEFAULT_RECOMPUTE_POINT_LIMIT = int(
    os.environ.get("CALIBRATION_RECOMPUTE_POINT_LIMIT", "64")
)

__all__ = [
    "DEFAULT_RECOMPUTE_POINT_LIMIT",
    "DEFAULT_REUSE_SEGMENT_LIMIT",
    "WorkerFailure",
    "run_drill",
]


@dataclass
class SegmentValue:
    """FP32 gradient of one segment, as reported by its worker."""

    process_id: str
    segment_index: int
    points: int
    gradient_fp32: np.ndarray
    mode: str = "recomputed"

    @property
    def reusable(self) -> bool:
        return bool(np.all(np.isfinite(self.gradient_fp32)))

    @property
    def key(self) -> tuple[str, int]:
        return (self.process_id, self.segment_index)

    def as_retained(self) -> RetainedSample:
        return RetainedSample(
            process_id=self.process_id,
            segment_index=self.segment_index,
            points=self.points,
            mode="reused" if self.mode == "reused" else "recomputed",
        )


def retention_from(samples: Sequence[RetainedSample]) -> RetentionReport:
    reused = [s for s in samples if s.mode == "reused"]
    recomputed = [s for s in samples if s.mode == "recomputed"]
    return RetentionReport(
        reused=reused,
        recomputed=recomputed,
        reused_segments=len(reused),
        recomputed_segments=len(recomputed),
        recomputed_points=sum(sample.points for sample in recomputed),
    )


EMPTY_RETENTION = RetentionReport()


@dataclass
class RoundExecution:
    """Normalized result of one executed round."""

    round_number: int
    scale: float
    reports: list[dict[str, Any]]
    segments: list[SegmentValue] = field(default_factory=list)

    @property
    def overflowed(self) -> bool:
        return any(report["overflow"] for report in self.reports)

    @property
    def overflow_processes(self) -> list[str]:
        return [r["process_id"] for r in self.reports if r["overflow"]]

    @property
    def overflow_components(self) -> dict[str, list[str]]:
        return {
            r["process_id"]: list(r["overflow_components"])
            for r in self.reports
            if r["overflow"]
        }

    def retained(self) -> list[RetainedSample]:
        return [segment.as_retained() for segment in self.segments]

    def retention(self) -> RetentionReport:
        return retention_from(self.retained())


# ---------------------------------------------------------------------------
# Worker interaction
# ---------------------------------------------------------------------------
def _payload(
    group: SampleGroup,
    parameters: list[float],
    scale: float,
    reuse: dict[str, list[float]],
) -> dict[str, Any]:
    return {
        "process_id": group.process_id,
        "parameters": parameters,
        "scale": scale,
        "segments": [
            {
                "index": index,
                "readings": segment.readings,
                "calibrations": segment.calibrations,
            }
            for index, segment in enumerate(group.segments)
        ],
        "reuse": reuse,
    }


def _execute_round(
    workers: DualProcessGroup,
    groups: Sequence[SampleGroup],
    parameters: list[float],
    scale: float,
    round_number: int,
    reuse: dict[str, dict[str, list[float]]] | None = None,
) -> RoundExecution:
    reuse = reuse or {}
    payloads = [
        _payload(group, parameters, scale, reuse.get(group.process_id, {}))
        for group in groups
    ]
    reports = workers.run_round(payloads)
    segments: list[SegmentValue] = []
    for report in reports:
        for segment in report["segments"]:
            segments.append(
                SegmentValue(
                    process_id=segment["process_id"],
                    segment_index=int(segment["segment_index"]),
                    points=int(segment["points"]),
                    gradient_fp32=np.asarray(
                        segment["gradient_fp32"], dtype=np.float32
                    ),
                    mode=segment["mode"],
                )
            )
    return RoundExecution(
        round_number=round_number, scale=scale, reports=reports, segments=segments
    )


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def _round_report(
    execution: RoundExecution,
    *,
    outcome: str,
    discarded: bool,
    plan: RetryPlan | None = None,
) -> RoundReport:
    process_reports = []
    for report in execution.reports:
        process_reports.append(
            ProcessRoundReport(
                process_id=report["process_id"],
                worker_pid=int(report["worker_pid"]),
                segment_count=len(report["segments"]),
                overflowed=bool(report["overflow"]),
                overflow_components=list(report["overflow_components"]),
                reused_segments=sorted(
                    int(s["segment_index"])
                    for s in report["segments"]
                    if s["mode"] == "reused"
                ),
                recomputed_segments=sorted(
                    int(s["segment_index"])
                    for s in report["segments"]
                    if s["mode"] == "recomputed"
                ),
                recomputed_points=sum(
                    int(s["points"])
                    for s in report["segments"]
                    if s["mode"] == "recomputed"
                ),
            )
        )
    return RoundReport(
        round=execution.round_number,
        scale=execution.scale,
        executed=True,
        outcome=outcome,  # type: ignore[arg-type]
        overflowed=execution.overflowed,
        overflow_processes=execution.overflow_processes,
        discarded=discarded,
        processes=process_reports,
        retention=execution.retention(),
        planned=plan,
    )


def _skipped_round(
    first: RoundExecution, plan: RetryPlan, retry_scale: float
) -> RoundReport:
    """Report the retry that budget rules forbade from running."""
    return RoundReport(
        round=2,
        scale=retry_scale,
        executed=False,
        outcome="skipped_budget",
        overflowed=None,
        overflow_processes=[],
        discarded=True,
        processes=[],
        retention=EMPTY_RETENTION,
        planned=plan,
    )


# ---------------------------------------------------------------------------
# Retry planning
# ---------------------------------------------------------------------------
def plan_retry(
    execution: RoundExecution, limits: RetryLimits
) -> tuple[RetryPlan, dict[str, dict[str, list[float]]]]:
    """Decide which unscaled FP32 gradients the retry may carry over.

    Reuse is greedy by point count: larger segments save more recompute work.
    Non-finite FP32 gradients are never reused (they cannot help).  If the
    recompute load after this best-effort choice exceeds the point budget, no
    other reuse selection could fit either, so the plan is marked out of
    budget and the retry is not attempted.
    """
    reusable = [s for s in execution.segments if s.reusable]
    reusable.sort(key=lambda s: (-s.points, s.process_id, s.segment_index))
    chosen = reusable[: max(0, limits.reuse_segment_limit)]
    chosen_keys = {s.key for s in chosen}

    reused: list[RetainedSample] = []
    recomputed: list[RetainedSample] = []
    reuse_payload: dict[str, dict[str, list[float]]] = {}
    for segment in execution.segments:
        if segment.key in chosen_keys:
            reused.append(
                RetainedSample(
                    process_id=segment.process_id,
                    segment_index=segment.segment_index,
                    points=segment.points,
                    mode="reused",
                )
            )
            reuse_payload.setdefault(segment.process_id, {})[
                str(segment.segment_index)
            ] = [float(v) for v in segment.gradient_fp32]
        else:
            recomputed.append(
                RetainedSample(
                    process_id=segment.process_id,
                    segment_index=segment.segment_index,
                    points=segment.points,
                    mode="recomputed",
                )
            )

    recomputed_points = sum(sample.points for sample in recomputed)
    plan = RetryPlan(
        reused=reused,
        recomputed=recomputed,
        recomputed_points=recomputed_points,
        within_budgets=recomputed_points <= limits.recompute_point_limit,
    )
    return plan, reuse_payload


def _forced_plan(execution: RoundExecution) -> RetryPlan:
    """Plan used for reporting when nothing may be reused (budget exceeded)."""
    samples = [
        RetainedSample(
            process_id=s.process_id,
            segment_index=s.segment_index,
            points=s.points,
            mode="recomputed",
        )
        for s in execution.segments
    ]
    return RetryPlan(
        reused=[],
        recomputed=samples,
        recomputed_points=sum(s.points for s in samples),
        within_budgets=False,
    )


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------
def _averaged_gradient(
    execution: RoundExecution,
) -> np.ndarray:
    """Unscale this round's FP16 gradients and average them by sample."""
    gradients: list[np.ndarray] = []
    sizes: list[int] = []
    for report in execution.reports:
        for segment in report["segments"]:
            fp16 = np.asarray(segment["scaled_fp16"], dtype=np.float16)
            if not np.all(np.isfinite(fp16)):
                raise ValueError("refusing to apply a gradient that overflowed FP16")
            unscaled = fp16.astype(np.float32) / np.float32(execution.scale)
            if not np.all(np.isfinite(unscaled)):
                raise ValueError("unscaled gradient is not finite")
            gradients.append(unscaled)
            sizes.append(int(segment["points"]))
    return sample_weighted_average(gradients, sizes)


def _momentum_step(
    gradient: np.ndarray, request: TrainingRequest
) -> tuple[list[float], list[float]]:
    return momentum_update(
        request.parameters.as_list(),
        request.momentum.as_list(),
        gradient,
        learning_rate=request.learning_rate,
        momentum_coefficient=request.momentum_coefficient,
    )


def _apply_update(
    request: TrainingRequest, execution: RoundExecution
) -> tuple[list[float], list[float], list[float]]:
    """Unscale this round's gradients, average by sample, apply momentum once."""
    gradient = _averaged_gradient(execution)
    parameters, momentum = _momentum_step(gradient, request)
    return parameters, momentum, gradient.tolist()


def _calibration(values: Sequence[float]) -> CalibrationParameters:
    return CalibrationParameters(slope=float(values[0]), intercept=float(values[1]))


def _retry_scale(scale: float) -> float:
    return scale / 2.0


# ---------------------------------------------------------------------------
# Record construction
# ---------------------------------------------------------------------------
def _round_decision(outcome: str) -> str:
    """Normalised per-round decision used by record comparison."""
    if outcome == "applied":
        return "applied"
    if outcome == "skipped_budget":
        return "skipped"
    return "discarded"


def _round_record(
    execution: RoundExecution, *, outcome: str
) -> RoundRecord:
    """Encode one executed round; discarded rounds are recorded too.

    ``averaged_gradient`` is only meaningful for a round whose FP16 values are
    all finite and which is allowed to update; for a discarded round it stays
    ``None`` (the round may contain ``inf``/``NaN`` gradients which cannot be
    averaged).  This keeps the record O(segments) and honest.
    """
    processes: list[ProcessRecord] = []
    for report in execution.reports:
        segments = [
            SegmentRecord(
                process_id=segment["process_id"],
                segment_index=int(segment["segment_index"]),
                points=int(segment["points"]),
                mode=segment["mode"],
                gradient_fp32=encode_components(segment["gradient_fp32"]),
                scaled_fp16=encode_components(segment["scaled_fp16"]),
                overflow=bool(segment["overflow"]),
                overflow_components=list(segment["overflow_components"]),
            )
            for segment in report["segments"]
        ]
        segments.sort(key=lambda s: s.segment_index)
        processes.append(
            ProcessRecord(
                process_id=report["process_id"],
                overflowed=bool(report["overflow"]),
                overflow_components=sorted(report["overflow_components"]),
                segments=segments,
            )
        )
    processes.sort(key=lambda p: p.process_id)
    averaged = None
    if not execution.overflowed:
        averaged = encode_components(_averaged_gradient(execution))
    return RoundRecord(
        round=execution.round_number,
        scale=float(execution.scale),
        executed=True,
        outcome=outcome,
        discarded=outcome != "applied",
        overflow_processes=sorted(execution.overflow_processes),
        decision=_round_decision(outcome),
        processes=processes,
        averaged_gradient=averaged,
    )


def _skipped_round_record(retry_scale: float) -> RoundRecord:
    """Record the retry that budget rules forbade from running.

    Nothing was computed, so it carries no process/segment data; its decision
    (``skipped``) and scale are still compared so a version that starts running
    the retry cannot silently look identical.
    """
    return RoundRecord(
        round=2,
        scale=retry_scale,
        executed=False,
        outcome="skipped_budget",
        discarded=True,
        decision="skipped",
        overflow_processes=[],
        processes=[],
        averaged_gradient=None,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_drill(
    request: TrainingRequest, fallback_limits: RetryLimits
) -> tuple[TrainingResult, ComparisonRecord]:
    """Execute the drill and return the response plus its comparison record."""
    result, record = _run(request, fallback_limits, build_record=True)
    assert record is not None
    return result, record


def run_drill_result(
    request: TrainingRequest, fallback_limits: RetryLimits
) -> TrainingResult:
    """Execute the drill for a caller that does not need a comparison record.

    Keeping the record optional means ``include_record=false`` adds no
    per-segment encoding work on the hot path.
    """
    result, _ = _run(request, fallback_limits, build_record=False)
    return result


def _run(
    request: TrainingRequest, fallback_limits: RetryLimits, *, build_record: bool
) -> tuple[TrainingResult, ComparisonRecord | None]:
    """Shared drill body: the response and, optionally, its record."""
    limits = (
        request.retry_limits if request.retry_limits is not None else fallback_limits
    )
    limits = (
        request.retry_limits if request.retry_limits is not None else fallback_limits
    )
    original_parameters = request.parameters.as_list()
    original_momentum = request.momentum.as_list()
    original_step = request.step
    groups = request.processes
    rounds: list[RoundReport] = []
    record_rounds: list[RoundRecord] = []

    def rolled_back(status: str) -> TrainingResult:
        return TrainingResult(
            status=status,  # type: ignore[arg-type]
            step=original_step,
            parameters=_calibration(original_parameters),
            momentum=_calibration(original_momentum),
            gradient=None,
            rounds=rounds,
            retention=EMPTY_RETENTION,
            retry_limits=limits,
            applied_round=None,
            state_restored=True,
        )

    def updated(status: str, execution: RoundExecution) -> TrainingResult:
        parameters, momentum, gradient = _apply_update(request, execution)
        return TrainingResult(
            status=status,  # type: ignore[arg-type]
            step=original_step + 1,
            parameters=_calibration(parameters),
            momentum=_calibration(momentum),
            gradient=_calibration(gradient),
            rounds=rounds,
            retention=execution.retention(),
            retry_limits=limits,
            applied_round=execution.round_number,
            state_restored=False,
        )

    with DualProcessGroup([group.process_id for group in groups]) as workers:
        first = _execute_round(
            workers, groups, original_parameters, float(request.scale), round_number=1
        )

        if not first.overflowed:
            rounds.append(_round_report(first, outcome="applied", discarded=False))
            if build_record:
                record_rounds.append(_round_record(first, outcome="applied"))
            return _finish(
                request, limits, updated("updated", first), record_rounds, build_record
            )

        # Either side overflowed: both sides discard this round's FP16 gradients.
        rounds.append(
            _round_report(first, outcome="discarded_overflow", discarded=True)
        )
        if build_record:
            record_rounds.append(_round_record(first, outcome="discarded_overflow"))

        plan, reuse_payload = plan_retry(first, limits)
        retry_scale = _retry_scale(first.scale)
        if not plan.within_budgets:
            rounds.append(_skipped_round(first, plan, retry_scale))
            if build_record:
                record_rounds.append(_skipped_round_record(retry_scale))
            return _finish(
                request,
                limits,
                rolled_back("rolled_back_retry_budget"),
                record_rounds,
                build_record,
            )

        second = _execute_round(
            workers,
            groups,
            original_parameters,
            retry_scale,
            round_number=2,
            reuse=reuse_payload,
        )
        if second.overflowed:
            rounds.append(
                _round_report(
                    second, outcome="rolled_back_overflow", discarded=True, plan=plan
                )
            )
            if build_record:
                record_rounds.append(
                    _round_record(second, outcome="rolled_back_overflow")
                )
            return _finish(
                request,
                limits,
                rolled_back("rolled_back_overflow"),
                record_rounds,
                build_record,
            )

        rounds.append(
            _round_report(second, outcome="applied", discarded=False, plan=plan)
        )
        if build_record:
            record_rounds.append(_round_record(second, outcome="applied"))
        return _finish(
            request,
            limits,
            updated("updated_after_retry", second),
            record_rounds,
            build_record,
        )


def _finish(
    request: TrainingRequest,
    limits: RetryLimits,
    result: TrainingResult,
    rounds: list[RoundRecord],
    build_record: bool,
) -> tuple[TrainingResult, ComparisonRecord | None]:
    if not build_record:
        return result, None
    summary = input_summary(
        request,
        reuse_limit=limits.reuse_segment_limit,
        recompute_limit=limits.recompute_point_limit,
    )
    record = ComparisonRecord(
        meta=stable_meta(
            record_request_digest(summary),
            origin="train",
            extra=dict(request.record_meta or {}) or None,
        ),
        input=summary,
        rounds=rounds,
        final=FinalStateRecord(
            status=result.status,
            step=result.step,
            parameters=result.parameters.as_list(),
            momentum=result.momentum.as_list(),
            gradient=(
                encode_components(result.gradient.as_list())
                if result.gradient is not None
                else None
            ),
            applied_round=result.applied_round,
            state_restored=result.state_restored,
        ),
    )
    return result, record
