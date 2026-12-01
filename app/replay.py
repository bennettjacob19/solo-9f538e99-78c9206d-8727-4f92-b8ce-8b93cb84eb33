"""Replay a stored record against its original request and compare.

``/compare`` is the read side of the calibration record:

1. The old record and the candidate request are both validated.  The request's
   *input summary* is rebuilt with the same code that built the record's.
2. The two summaries must be identical **before** any worker process starts.
   A mismatch is reported as ``match=false`` with a reason, and no subprocess
   is spawned.
3. On a match, the drill runs again through the same two-process protocol,
   and its fresh record is compared round by round with the old one.

Replay itself is deterministic (FP32 NumPy, fixed casts); the comparison is
exact and ignores only PIDs and reply order.
"""

from __future__ import annotations

from .comparison import compare_records, input_mismatches
from .records import input_summary
from .schemas import CompareRequest, CompareResult, RetryLimits
from .training import run_drill

__all__ = ["run_comparison"]


def run_comparison(
    payload: CompareRequest, fallback_limits: RetryLimits
) -> CompareResult:
    """Replay ``payload.request`` and compare it with ``payload.record``."""
    old = payload.record
    request = payload.request

    # The record pins the budgets in force during the original run.  A replay
    # without explicit limits adopts them; explicit different limits are a
    # different input and fail the equality check below.
    if request.retry_limits is None:
        request = request.model_copy(
            update={
                "retry_limits": RetryLimits(
                    reuse_segment_limit=old.input.retry_limits_reuse_segment,
                    recompute_point_limit=old.input.retry_limits_recompute_point,
                )
            }
        )
    limits = request.retry_limits or fallback_limits

    summary = input_summary(
        request,
        reuse_limit=limits.reuse_segment_limit,
        recompute_limit=limits.recompute_point_limit,
    )
    mismatches = input_mismatches(old.input, summary)
    if mismatches:
        return CompareResult(
            match=False,
            reason=(
                "request inputs differ from the record; replay not started "
                f"(fields: {', '.join(mismatches)})"
            ),
        )

    _, fresh = run_drill(request, limits)
    fresh.meta["origin"] = "replay"
    difference = compare_records(old, fresh)
    return CompareResult(
        match=difference is None,
        first_difference=difference,  # type: ignore[arg-type]
        replay_record=fresh,
    )
