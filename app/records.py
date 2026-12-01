"""Legal-JSON numeric encoding plus comparison/replay record models.

Records are *calibration artifacts*: one immutable JSON document per training
run, written next to that run's :class:`~app.schemas.TrainingResult`.  Two
invariants drive the whole design:

* **Size and extra memory scale with sample segments, not sample points.**
  A record stores a digest of each segment's readings/calibrations (one hash
  per segment) plus one FP32 gradient pair per segment — never the raw points.
  A round's report is one small dict per process plus one entry per segment,
  so a run's record and a replay's record are O(segments) and the in-memory
  comparison workspace is O(segments) as well.
* **Raw non-finite numbers are never emitted.**  JSON has no ``NaN``/``Inf``
  tokens, and Starlette renders with ``allow_nan=False``.  Every float that
  can legitimately be non-finite (FP32 gradients, FP16 transport values) is
  normalised to a *tagged* value: the strings ``"NaN"``, ``"Infinity"`` and
  ``"-Infinity"``.  Finite values stay plain JSON numbers.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

#: The only legal ways to express a non-finite number in a record.
NonFiniteTag = Literal["NaN", "Infinity", "-Infinity"]

NON_FINITE_TAGS: dict[str, float] = {
    "NaN": math.nan,
    "Infinity": math.inf,
    "-Infinity": -math.inf,
}


def _reject_raw_nonfinite(value: float) -> float:
    """Reject a bare ``NaN``/``inf`` number: it would not be legal JSON.

    Pydantic parses the JSON literals ``NaN`` / ``Infinity``; the tag form
    exists precisely so those never reach a record, so the two forms cannot be
    mixed.
    """
    if not math.isfinite(float(value)):
        raise ValueError(
            "non-finite numbers must use the string tags "
            "'NaN' / 'Infinity' / '-Infinity'"
        )
    return float(value)


#: A record number: a plain finite JSON number, or one of the three tags.
EncodedNumber = Annotated[
    float | NonFiniteTag,
    AfterValidator(
        lambda value: _reject_raw_nonfinite(value)
        if not isinstance(value, str)
        else value
    ),
]


def encode_number(value: float | np.floating[Any]) -> float | NonFiniteTag:
    """Normalise one computed value to a legal-JSON number or a tag."""
    number = float(value)
    if math.isnan(number):
        return "NaN"
    if number == math.inf:
        return "Infinity"
    if number == -math.inf:
        return "-Infinity"
    return number


def decode_number(value: float | NonFiniteTag) -> float:
    """Inverse of :func:`encode_number`."""
    if isinstance(value, str):
        return NON_FINITE_TAGS[value]
    return float(value)


def encode_components(values: Any) -> list[float | NonFiniteTag]:
    """Encode a length-2 gradient-like array component by component."""
    return [encode_number(v) for v in np.asarray(values).ravel()]


def segment_digest(readings: Any, calibrations: Any) -> str:
    """Stable SHA-256 over a segment's readings and calibrations.

    One digest per segment keeps the record size independent of the number of
    points in the segment.  The values are hashed in fixed-size chunks as raw
    big-endian float64, so the *extra memory* needed here is O(1) in the number
    of points (only the caller's input list is O(points), and that is part of
    the request itself).  A canonical length prefix makes ``[1.0]`` and
    ``[1.0, ...]`` distinct.
    """
    x_values = readings if isinstance(readings, (list, tuple)) else readings.tolist()
    y_values = (
        calibrations
        if isinstance(calibrations, (list, tuple))
        else calibrations.tolist()
    )
    if len(x_values) != len(y_values) or not x_values:
        raise ValueError("a segment needs equal-length, non-empty readings/calibrations")

    digest = hashlib.sha256()
    digest.update(b"segment-v1\x00")
    digest.update(struct.pack(">Q", len(x_values)))

    chunk = bytearray()
    for index, (reading, calibration) in enumerate(zip(x_values, y_values)):
        chunk += struct.pack(">dd", float(reading), float(calibration))
        if len(chunk) >= 8192:
            digest.update(chunk)
            chunk.clear()
    if chunk:
        digest.update(chunk)
    return digest.hexdigest()


class SegmentInputDigest(BaseModel):
    """Per-segment input summary stored in a record (never the raw points)."""

    model_config = ConfigDict(extra="forbid")

    process_id: str
    segment_index: int = Field(ge=0)
    points: int = Field(ge=1)
    digest: str = Field(min_length=32, max_length=64)

    @property
    def key(self) -> tuple[str, int]:
        return (self.process_id, self.segment_index)


class InputSummary(BaseModel):
    """The request half of a record: both sides' segments and the run knobs."""

    model_config = ConfigDict(extra="forbid")

    segment_digests: list[SegmentInputDigest]
    segment_count: int = Field(ge=1)
    total_points: int = Field(ge=1)

    parameters: list[float]
    momentum: list[float]
    step: int = Field(ge=0)
    scale: float
    learning_rate: float
    momentum_coefficient: float
    retry_limits_reuse_segment: int = Field(ge=0)
    retry_limits_recompute_point: int = Field(ge=0)


class SegmentRecord(BaseModel):
    """Results for one segment: FP32 gradient and its FP16 transport values."""

    model_config = ConfigDict(extra="forbid")

    process_id: str
    segment_index: int = Field(ge=0)
    points: int = Field(ge=1)
    mode: Literal["reused", "recomputed"]
    gradient_fp32: list[EncodedNumber]
    scaled_fp16: list[EncodedNumber]
    overflow: bool
    overflow_components: list[str]

    @property
    def key(self) -> tuple[str, int]:
        return (self.process_id, self.segment_index)


class ProcessRecord(BaseModel):
    """Per-process round report, deliberately *without* a PID.

    PIDs and the order in which the two replies arrive are process scheduling
    details, not protocol results; comparison ignores them.
    """

    model_config = ConfigDict(extra="forbid")

    process_id: str
    overflowed: bool
    overflow_components: list[str]
    segments: list[SegmentRecord]


class RoundRecord(BaseModel):
    """Everything one round computed, including rounds that were discarded."""

    model_config = ConfigDict(extra="forbid")

    round: int = Field(ge=1)
    scale: float
    executed: bool
    outcome: str
    discarded: bool
    overflow_processes: list[str]
    decision: str
    processes: list[ProcessRecord]
    #: Unscaled, sample-averaged gradient this round would apply (None when no
    #: update could be derived, e.g. a skipped retry that never ran).
    averaged_gradient: list[EncodedNumber] | None = None


class FinalStateRecord(BaseModel):
    """Training state after the run: what the API actually returned."""

    model_config = ConfigDict(extra="forbid")

    status: str
    step: int = Field(ge=0)
    parameters: list[float]
    momentum: list[float]
    gradient: list[EncodedNumber] | None = None
    applied_round: int | None = None
    state_restored: bool


class ComparisonRecord(BaseModel):
    """One calibration record, served by ``/train`` and accepted by compare.

    ``meta`` carries the origin (``train`` vs ``replay``), the environment
    snapshot and a digest of the input summary, so a compare call can verify
    "same inputs" purely from the record before spawning workers.
    """

    model_config = ConfigDict(extra="forbid")

    format: Literal["calibration-record/1"] = "calibration-record/1"
    meta: dict[str, Any]
    input: InputSummary
    rounds: list[RoundRecord]
    final: FinalStateRecord

    @model_validator(mode="after")
    def _consistent_counts(self) -> ComparisonRecord:
        if self.input.segment_count != len(self.input.segment_digests):
            raise ValueError("segment_count must match the digest list length")
        if sum(d.points for d in self.input.segment_digests) != self.input.total_points:
            raise ValueError("total_points must equal the sum of segment points")
        return self


def input_summary(
    request: Any,
    *,
    reuse_limit: int,
    recompute_limit: int,
) -> InputSummary:
    """Build the input half of a record from a validated request."""
    digests: list[SegmentInputDigest] = []
    total_points = 0
    for group in request.processes:
        for index, segment in enumerate(group.segments):
            digests.append(
                SegmentInputDigest(
                    process_id=group.process_id,
                    segment_index=index,
                    points=segment.points,
                    digest=segment_digest(segment.readings, segment.calibrations),
                )
            )
            total_points += segment.points
    return InputSummary(
        segment_digests=digests,
        segment_count=len(digests),
        total_points=total_points,
        parameters=request.parameters.as_list(),
        momentum=request.momentum.as_list(),
        step=int(request.step),
        scale=float(request.scale),
        learning_rate=float(request.learning_rate),
        momentum_coefficient=float(request.momentum_coefficient),
        retry_limits_reuse_segment=int(reuse_limit),
        retry_limits_recompute_point=int(recompute_limit),
    )


def record_request_digest(summary: InputSummary) -> str:
    """Digest of the *input summary* (not the whole record), stored in meta."""
    payload = summary.model_dump(mode="json")
    canonical = json.dumps(
        payload, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def stable_meta(
    request_digest: str, *, origin: str, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Record metadata: stable and comparable, free of PIDs/timestamps."""
    meta: dict[str, Any] = {
        "format_version": 1,
        "origin": origin,
        "request_digest": request_digest,
    }
    if extra:
        meta.update(extra)
    return meta
