"""Compare an old training record with a freshly replayed one.

The comparison is intentionally *exact*: a replay of the same inputs should
reproduce bit-identical FP32 gradients, FP16 transport values, round decisions
and final state.  Anything else is the first place a release changed the
numbers, which is what the calibration rerun is meant to locate.

Two things are deliberately **not** compared:

* worker PIDs, and
* the order in which the two worker replies arrived.

Records do not store PIDs, and every per-process / per-segment collection is
sorted by its logical key before comparison.

Phases, checked in this order for every round and then once for the final
state: ``processes`` / ``segments`` (structure), ``gradient_fp32``,
``scaled_fp16`` (+ per-segment overflow flag), ``retention`` (reused vs
recomputed), ``overflow`` (per-process flags), ``decision`` (round scale /
executed / outcome / discarded), ``averaged_gradient``, and finally
``final_state``.
"""

from __future__ import annotations

from typing import Any

from .records import ComparisonRecord, InputSummary, RoundRecord, SegmentRecord

COMPONENTS = ("slope", "intercept")

#: Input-summary fields that must be identical before a replay may start.
INPUT_FIELDS = (
    "segment_digests",
    "segment_count",
    "total_points",
    "parameters",
    "momentum",
    "step",
    "scale",
    "learning_rate",
    "momentum_coefficient",
    "retry_limits_reuse_segment",
    "retry_limits_recompute_point",
)


def input_mismatches(expected: InputSummary, actual: InputSummary) -> list[str]:
    """Field names where the supplied request differs from the record's input.

    Comparison is exact; an empty list means "same inputs" and is the only
    condition under which ``/compare`` spawns a replay.
    """
    mismatches: list[str] = []
    for field in INPUT_FIELDS:
        left = getattr(expected, field)
        right = getattr(actual, field)
        if field == "segment_digests":
            if [d.model_dump() for d in left] != [d.model_dump() for d in right]:
                mismatches.append(field)
        elif left != right:
            mismatches.append(field)
    return mismatches


def _values_equal(left: Any, right: Any) -> bool:
    """Equality for encoded numbers.

    Tags compare by tag; finite numbers compare numerically (``-0.0 == 0.0``).
    A tag never equals a finite number, so ``NaN`` is distinguishable.
    """
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    return float(left) == float(right)


def _component_name(index: int) -> str:
    return COMPONENTS[index] if index < len(COMPONENTS) else str(index)


def _first_number_diff(
    old: list[Any],
    new: list[Any],
    *,
    phase: str,
    process_id: str | None,
    segment_index: int | None,
) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    for index in range(max(len(old), len(new))):
        left = old[index] if index < len(old) else None
        right = new[index] if index < len(new) else None
        if index < len(old) and index < len(new) and _values_equal(left, right):
            continue
        diffs.append(
            {
                "process_id": process_id,
                "segment_index": segment_index,
                "component": _component_name(index),
                "phase": phase,
                "expected": left,
                "actual": right,
            }
        )
    return diffs


def _segment_map(round_record: RoundRecord, process_id: str) -> dict[int, SegmentRecord]:
    process = next(
        (p for p in round_record.processes if p.process_id == process_id), None
    )
    if process is None:
        return {}
    return {segment.segment_index: segment for segment in process.segments}


def _compare_round(old: RoundRecord, new: RoundRecord, number: int) -> dict[str, Any] | None:
    """Return the first difference in this round, or ``None``."""

    def structural(phase: str, expected: Any, actual: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "round": number,
            "phase": phase,
            "expected": str(expected),
            "actual": str(actual),
            "gradient_differences": [],
            **kwargs,
        }

    old_ids = sorted(p.process_id for p in old.processes)
    new_ids = sorted(p.process_id for p in new.processes)
    if old_ids != new_ids:
        return structural("processes", old_ids, new_ids)

    for process_id in old_ids:
        old_segments = _segment_map(old, process_id)
        new_segments = _segment_map(new, process_id)
        if sorted(old_segments) != sorted(new_segments):
            return structural(
                "segments",
                sorted(old_segments),
                sorted(new_segments),
                process_id=process_id,
            )

        segment_keys = sorted(old_segments)

        # 1. FP32 gradients, per segment, component by component.
        gradient_diffs: list[dict[str, Any]] = []
        for segment_index in segment_keys:
            old_seg = old_segments[segment_index]
            new_seg = new_segments[segment_index]
            gradient_diffs.extend(
                _first_number_diff(
                    old_seg.gradient_fp32,
                    new_seg.gradient_fp32,
                    phase="gradient_fp32",
                    process_id=process_id,
                    segment_index=segment_index,
                )
            )
        if gradient_diffs:
            first = gradient_diffs[0]
            return {
                "round": number,
                "phase": "gradient_fp32",
                "process_id": first["process_id"],
                "segment_index": first["segment_index"],
                "component": first["component"],
                "expected": first["expected"],
                "actual": first["actual"],
                "gradient_differences": gradient_diffs,
            }

        # 2. FP16 transport values, per segment, component by component.
        fp16_diffs: list[dict[str, Any]] = []
        for segment_index in segment_keys:
            old_seg = old_segments[segment_index]
            new_seg = new_segments[segment_index]
            fp16_diffs.extend(
                _first_number_diff(
                    old_seg.scaled_fp16,
                    new_seg.scaled_fp16,
                    phase="scaled_fp16",
                    process_id=process_id,
                    segment_index=segment_index,
                )
            )
            if old_seg.overflow != new_seg.overflow:
                fp16_diffs.append(
                    {
                        "process_id": process_id,
                        "segment_index": segment_index,
                        "component": None,
                        "phase": "scaled_fp16",
                        "expected": old_seg.overflow,
                        "actual": new_seg.overflow,
                    }
                )
        if fp16_diffs:
            first = fp16_diffs[0]
            return {
                "round": number,
                "phase": "scaled_fp16",
                "process_id": first["process_id"],
                "segment_index": first["segment_index"],
                "component": first["component"],
                "expected": first["expected"],
                "actual": first["actual"],
                "gradient_differences": fp16_diffs,
            }

        # 2b. Retention decision per segment (reused vs recomputed).  The
        # numbers can match while the budget logic changed which segments were
        # reused; that is still a protocol difference worth surfacing.
        for segment_index in segment_keys:
            old_mode = old_segments[segment_index].mode
            new_mode = new_segments[segment_index].mode
            if old_mode != new_mode:
                return {
                    "round": number,
                    "phase": "retention",
                    "process_id": process_id,
                    "segment_index": segment_index,
                    "component": None,
                    "expected": old_mode,
                    "actual": new_mode,
                    "gradient_differences": [],
                }

    # 3. Per-process overflow flags.
    old_by_id = {p.process_id: p for p in old.processes}
    new_by_id = {p.process_id: p for p in new.processes}
    for process_id in old_ids:
        left, right = old_by_id[process_id], new_by_id[process_id]
        if left.overflowed != right.overflowed:
            return structural(
                "overflow", left.overflowed, right.overflowed, process_id=process_id
            )
        if sorted(left.overflow_components) != sorted(right.overflow_components):
            return structural(
                "overflow",
                sorted(left.overflow_components),
                sorted(right.overflow_components),
                process_id=process_id,
            )

    # 4. The round's own decision (scale, executed, outcome, discard, overflow).
    for field in ("scale", "executed", "outcome", "discarded", "decision"):
        left_value = getattr(old, field)
        right_value = getattr(new, field)
        if left_value != right_value:
            return structural("decision", left_value, right_value)
    if sorted(old.overflow_processes) != sorted(new.overflow_processes):
        return structural(
            "decision", sorted(old.overflow_processes), sorted(new.overflow_processes)
        )

    # 5. Unscaled, sample-averaged gradient for the round (applied rounds only).
    old_avg, new_avg = old.averaged_gradient, new.averaged_gradient
    if old_avg != new_avg:
        if old_avg is not None and new_avg is not None:
            diffs = _first_number_diff(
                old_avg, new_avg, phase="averaged_gradient", process_id=None,
                segment_index=None,
            )
            if diffs:
                first = diffs[0]
                return {
                    "round": number,
                    "phase": "averaged_gradient",
                    "component": first["component"],
                    "expected": first["expected"],
                    "actual": first["actual"],
                    "gradient_differences": diffs,
                }
            return structural("averaged_gradient", old_avg, new_avg)
        return structural("averaged_gradient", old_avg, new_avg)

    return None


def _compare_final(
    old: dict[str, Any], new: dict[str, Any], *, after_round: int
) -> dict[str, Any] | None:
    for field in (
        "status",
        "step",
        "parameters",
        "momentum",
        "gradient",
        "applied_round",
        "state_restored",
    ):
        left = old.get(field)
        right = new.get(field)
        if left == right:
            continue
        component = None
        expected: Any = left
        actual: Any = right
        if (
            field in ("parameters", "momentum", "gradient")
            and isinstance(left, list)
            and isinstance(right, list)
        ):
            diffs = _first_number_diff(
                left,
                right,
                phase="final_state",
                process_id=None,
                segment_index=None,
            )
            if diffs:
                component = diffs[0]["component"]
                expected = diffs[0]["expected"]
                actual = diffs[0]["actual"]
        if not isinstance(expected, (int, float, str, type(None))):
            expected = str(expected)
        if not isinstance(actual, (int, float, str, type(None))):
            actual = str(actual)
        return {
            "round": after_round,
            "phase": "final_state",
            "component": component,
            "expected": expected,
            "actual": actual,
            "gradient_differences": [],
        }
    return None


def compare_records(
    old: ComparisonRecord, new: ComparisonRecord
) -> dict[str, Any] | None:
    """Return the first difference between two records, or ``None`` on match.

    ``after_round`` is reported as 0 for a final-state difference: it lies
    outside the per-round comparison.
    """
    if len(old.rounds) != len(new.rounds):
        return {
            "round": min(len(old.rounds), len(new.rounds)) + 1,
            "phase": "round_count",
            "expected": len(old.rounds),
            "actual": len(new.rounds),
            "gradient_differences": [],
        }
    for index, (old_round, new_round) in enumerate(
        zip(old.rounds, new.rounds), start=1
    ):
        difference = _compare_round(old_round, new_round, index)
        if difference is not None:
            return difference
    return _compare_final(
        old.final.model_dump(mode="json"),
        new.final.model_dump(mode="json"),
        after_round=len(old.rounds),
    )
