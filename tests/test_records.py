"""Tests for calibration records and the /compare replay.

Run as a real pytest module (spawn-based workers need a file entry point).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.records import decode_number, encode_number, segment_digest
from tests.conftest import base_request, overflowing_request

client = TestClient(app)


def _train_with_record(body: dict) -> dict:
    response = client.post("/train", json={**body, "include_record": True})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["record"] is not None
    return data


def _assert_legal_json(payload: dict) -> str:
    """Serialize strictly; Python's non-strict dumps would allow NaN/inf."""
    text = json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return text


# ---------------------------------------------------------------------------
# Record shape and legality
# ---------------------------------------------------------------------------
def test_record_is_omitted_unless_requested() -> None:
    data = client.post("/train", json=base_request()).json()
    assert data["record"] is None


def test_record_covers_inputs_and_results() -> None:
    body = base_request()
    data = _train_with_record(body)
    record = data["record"]

    inp = record["input"]
    # Digests of both sides' segments, in request order.
    assert inp["segment_count"] == 3
    assert [d["process_id"] for d in inp["segment_digests"]] == [
        "sensor-a", "sensor-a", "sensor-b"
    ]
    assert [d["segment_index"] for d in inp["segment_digests"]] == [0, 1, 0]
    assert inp["total_points"] == 7
    # All run knobs are pinned.
    assert inp["parameters"] == [1.0, 0.0]
    assert inp["momentum"] == [0.0, 0.0]
    assert inp["step"] == 7
    assert inp["scale"] == 1.0
    assert inp["learning_rate"] == 0.01
    assert inp["momentum_coefficient"] == 0.9
    assert inp["retry_limits_reuse_segment"] == 4
    assert inp["retry_limits_recompute_point"] == 64

    # Per round, each segment stores FP32 gradient + FP16 transport values.
    assert len(record["rounds"]) == 1
    round_record = record["rounds"][0]
    assert round_record["round"] == 1
    assert round_record["decision"] == "applied"
    assert round_record["discarded"] is False
    segment_records = [
        segment
        for process in round_record["processes"]
        for segment in process["segments"]
    ]
    assert len(segment_records) == 3
    for segment_record in segment_records:
        assert set(segment_record) >= {
            "gradient_fp32", "scaled_fp16", "overflow", "overflow_components"
        }
        assert len(segment_record["gradient_fp32"]) == 2
        assert len(segment_record["scaled_fp16"]) == 2
    assert round_record["averaged_gradient"] == [
        data["gradient"]["slope"], data["gradient"]["intercept"]
    ]

    final = record["final"]
    assert final["status"] == data["status"]
    assert final["step"] == data["step"]
    assert final["parameters"] == [data["parameters"]["slope"], data["parameters"]["intercept"]]
    assert final["state_restored"] is False


def test_record_has_no_pid_and_is_strict_json() -> None:
    data = _train_with_record(base_request())
    text = _assert_legal_json(data["record"])
    assert '"pid"' not in text
    assert "worker_pid" not in text


def test_record_segment_count_scales_not_points() -> None:
    """Record size grows with segment count, not with points per segment."""
    small = base_request()
    # Same number of segments, 300x the points per segment.
    big = base_request()
    for group in big["processes"]:
        for seg in group["segments"]:
            factor = 300
            seg["readings"] = seg["readings"] * factor
            seg["calibrations"] = seg["calibrations"] * factor

    rec_small = _train_with_record(small)["record"]
    rec_big = _train_with_record(big)["record"]

    # Same segment/process structure and same segment-count-driven payload.
    def segment_payload(record):
        return [
            (process["process_id"], len(process["segments"]))
            for process in record["rounds"][0]["processes"]
        ]

    assert segment_payload(rec_small) == segment_payload(rec_big)
    # The *input summary* (which replaces raw points with one digest per
    # segment) is the same size to within the digits of a few numbers; it does
    # not grow with the 300x more points.
    small_summary = len(json.dumps(rec_small["input"]))
    big_summary = len(json.dumps(rec_big["input"]))
    assert abs(small_summary - big_summary) < 50


def test_segment_digest_extra_memory_is_constant_in_points() -> None:
    """The digest hashes in fixed chunks, so its working set is O(1)."""
    import tracemalloc

    from app.records import segment_digest

    def peak_for(points: int) -> int:
        readings = [float(i + 1) for i in range(points)]
        calibrations = [float(i + 1) * 1.5 for i in range(points)]
        tracemalloc.start()
        segment_digest(readings, calibrations)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return peak

    small = peak_for(8)
    large = peak_for(8192)
    # A 1024x larger segment does not need proportionally more memory; the
    # streaming buffer caps it (allow noise, but far below O(points)).
    assert large < small + 32_000


def test_non_finite_values_are_tagged_and_legal() -> None:
    """A discarded round contains an FP16 overflow; the record stays legal."""
    body = overflowing_request()
    data = _train_with_record(body)
    record = data["record"]

    first_round = record["rounds"][0]
    assert first_round["discarded"] is True
    assert first_round["decision"] == "discarded"
    assert "sensor-a" in first_round["overflow_processes"]

    # sensor-a's scaled FP16 slope overflowed -> "Infinity" tag, legal JSON.
    sensor_a = next(
        p for p in first_round["processes"] if p["process_id"] == "sensor-a"
    )
    assert sensor_a["segments"][0]["scaled_fp16"][0] == "Infinity"
    assert sensor_a["segments"][0]["overflow"] is True
    assert sensor_a["segments"][0]["overflow_components"] == ["slope"]
    text = _assert_legal_json(record)
    assert "Infinity" in text

    # The retry round is also recorded.  With the default budgets all segments
    # are reusable: their FP32 gradients (20000 and 0) are finite, so only the
    # FP16 scaling is redone and every segment is "reused".
    second_round = record["rounds"][1]
    assert second_round["scale"] == 2.0
    assert second_round["decision"] == "applied"
    modes = {
        segment["mode"]
        for p in second_round["processes"]
        for segment in p["segments"]
    }
    assert modes == {"reused"}


def test_record_generated_on_overflow_rollback() -> None:
    """A rollback (retry still overflows) still produces a legal record."""
    body = base_request(
        processes=[
            {"process_id": "sensor-a", "segments": [{"readings": [100.0], "calibrations": [0.0]}]},
            {"process_id": "sensor-b", "segments": [{"readings": [1.0], "calibrations": [1.0]}]},
        ],
        parameters={"slope": 1.0, "intercept": 0.0},
        scale=8.0,
    )
    data = _train_with_record(body)
    assert data["status"] == "rolled_back_overflow"
    record = data["record"]
    assert record["final"]["state_restored"] is True
    assert record["final"]["gradient"] is None
    assert record["final"]["applied_round"] is None
    # Both rounds are present; the second is the rolled-back overflow.
    assert [r["decision"] for r in record["rounds"]] == ["discarded", "discarded"]
    assert record["rounds"][1]["outcome"] == "rolled_back_overflow"
    _assert_legal_json(record)
    # And this record replays to a match.
    cmp = client.post("/compare", json={"record": record, "request": body}).json()
    assert cmp["match"] is True


def test_skipped_round_is_recorded() -> None:
    body = overflowing_request(
        retry_limits={"reuse_segment_limit": 0, "recompute_point_limit": 0}
    )
    data = _train_with_record(body)
    record = data["record"]
    assert len(record["rounds"]) == 2
    skipped = record["rounds"][1]
    assert skipped["executed"] is False
    assert skipped["decision"] == "skipped"
    assert skipped["processes"] == []
    _assert_legal_json(record)


def test_negative_infinity_and_nan_encode_round_trip() -> None:
    assert encode_number(np.float32(np.nan)) == "NaN"
    assert encode_number(np.float32(np.inf)) == "Infinity"
    assert encode_number(np.float32(-np.inf)) == "-Infinity"
    assert encode_number(np.float32(1.5)) == 1.5
    assert np.isnan(decode_number("NaN"))
    assert decode_number("Infinity") == float("inf")
    assert decode_number("-Infinity") == float("-inf")
    # The three non-finite tags are distinct legal JSON values.
    assert json.loads(json.dumps(["NaN", "Infinity", "-Infinity"], allow_nan=False)) == [
        "NaN", "Infinity", "-Infinity"
    ]


# ---------------------------------------------------------------------------
# /compare
# ---------------------------------------------------------------------------
def test_compare_identical_replay_matches() -> None:
    body = base_request()
    record = _train_with_record(body)["record"]

    result = client.post("/compare", json={"record": record, "request": body})
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["match"] is True
    assert data["first_difference"] is None
    assert data["replay_record"]["meta"]["origin"] == "replay"


def test_compare_ignores_pids_and_reply_order() -> None:
    """Two replays of the same input still match despite different PIDs."""
    body = base_request()
    record = _train_with_record(body)["record"]
    _train_with_record(body)  # a second run: fresh worker pair, other PIDs

    # The stored records do not carry pids at all.
    assert "pid" not in json.dumps(record)
    # And a fresh worker pair (different pids) still replays to a match.
    result = client.post("/compare", json={"record": record, "request": body})
    assert result.json()["match"] is True
    assert result.json()["replay_record"]["rounds"] == record["rounds"]


def test_compare_ignores_process_and_segment_order() -> None:
    """Worker reply order must not affect matching.

    Reverse every per-process list and every per-segment list in the old
    record; the logical content is unchanged, so the replay must still match.
    """
    body = base_request()
    record = _train_with_record(body)["record"]
    shuffled = json.loads(json.dumps(record))
    for round_record in shuffled["rounds"]:
        round_record["processes"].reverse()
        for process in round_record["processes"]:
            process["segments"].reverse()
    # Sanity: the list order really changed.
    assert shuffled["rounds"][0]["processes"] != record["rounds"][0]["processes"]

    data = client.post("/compare", json={"record": shuffled, "request": body}).json()
    assert data["match"] is True
    assert data["first_difference"] is None


def test_compare_refuses_different_samples_without_replay(monkeypatch) -> None:
    body = base_request()
    record = _train_with_record(body)["record"]

    changed = json.loads(json.dumps(body))
    changed["processes"][0]["segments"][0]["readings"][0] = 1.0000001

    import app.replay as replay_module

    def _fail(*args, **kwargs):
        raise AssertionError("replay must not start when inputs differ")

    monkeypatch.setattr(replay_module, "run_drill", _fail)
    result = client.post("/compare", json={"record": record, "request": changed})
    data = result.json()
    assert data["match"] is False
    assert "segment_digests" in data["reason"]
    assert data["replay_record"] is None


def test_compare_refuses_changed_training_knobs() -> None:
    body = base_request()
    record = _train_with_record(body)["record"]
    for field, value, expected in (
        ("scale", 2.0, "scale"),
        ("learning_rate", 0.02, "learning_rate"),
        ("momentum_coefficient", 0.8, "momentum_coefficient"),
        ("step", 8, "step"),
    ):
        changed = json.loads(json.dumps(body))
        changed[field] = value
        data = client.post("/compare", json={"record": record, "request": changed}).json()
        assert data["match"] is False
        assert expected in data["reason"]


def test_compare_reports_first_gradient_difference() -> None:
    body = base_request()
    record = _train_with_record(body)["record"]

    # Perturb the *record's* round-1 sensor-b segment 0 slope gradient.  The
    # replay itself is unchanged, so the difference is exactly the tampering.
    original = next(
        p for p in record["rounds"][0]["processes"] if p["process_id"] == "sensor-b"
    )["segments"][0]["gradient_fp32"][0]
    tampered = json.loads(json.dumps(record))
    target = next(
        p for p in tampered["rounds"][0]["processes"] if p["process_id"] == "sensor-b"
    )["segments"][0]
    target["gradient_fp32"][0] = original + 1000.0

    data = client.post("/compare", json={"record": tampered, "request": body}).json()
    assert data["match"] is False
    first = data["first_difference"]
    assert first["round"] == 1
    assert first["phase"] == "gradient_fp32"  # gradients checked before FP16
    assert first["process_id"] == "sensor-b"
    assert first["segment_index"] == 0
    assert first["component"] == "slope"
    # ``expected`` is the old (tampered) record, ``actual`` the fresh replay.
    assert first["expected"] == original + 1000.0
    assert first["actual"] == original
    # All differing components are flagged, with process + segment ids.
    assert all(
        d["process_id"] == "sensor-b" and d["segment_index"] == 0
        for d in first["gradient_differences"]
    )


def test_compare_reports_fp16_transport_difference() -> None:
    body = base_request()
    record = _train_with_record(body)["record"]
    tampered = json.loads(json.dumps(record))
    tampered["rounds"][0]["processes"][0]["segments"][1]["scaled_fp16"][1] += 1.0

    data = client.post("/compare", json={"record": tampered, "request": body}).json()
    first = data["first_difference"]
    assert first["phase"] == "scaled_fp16"
    assert first["process_id"] == "sensor-a"
    assert first["segment_index"] == 1
    assert first["component"] == "intercept"


def test_compare_reports_discarded_round_difference() -> None:
    """Round 1 is discarded; its FP16 overflow is still compared."""
    body = overflowing_request()
    record = _train_with_record(body)["record"]
    tampered = json.loads(json.dumps(record))
    tampered["rounds"][0]["processes"][0]["segments"][0]["scaled_fp16"][0] = 99999.0

    data = client.post("/compare", json={"record": tampered, "request": body}).json()
    assert data["match"] is False
    assert data["first_difference"]["round"] == 1
    assert data["first_difference"]["phase"] == "scaled_fp16"


def test_compare_distinguishes_nan_inf_neg_inf() -> None:
    body = overflowing_request()
    record = _train_with_record(body)["record"]
    for tag in ("NaN", "Infinity", "-Infinity"):
        tampered = json.loads(json.dumps(record))
        tampered["rounds"][0]["processes"][0]["segments"][0]["gradient_fp32"][0] = tag
        data = client.post("/compare", json={"record": tampered, "request": body}).json()
        assert data["match"] is False, tag
        assert data["first_difference"]["expected"] == tag
        # Every tag is legal JSON (the request itself serialises strictly).
        _assert_legal_json(tampered)


def test_compare_reports_decision_difference() -> None:
    body = base_request()
    record = _train_with_record(body)["record"]
    tampered = json.loads(json.dumps(record))
    tampered["rounds"][0]["decision"] = "discarded"

    data = client.post("/compare", json={"record": tampered, "request": body}).json()
    first = data["first_difference"]
    assert first["phase"] == "decision"
    assert first["round"] == 1


def test_compare_reports_final_state_difference() -> None:
    body = base_request()
    record = _train_with_record(body)["record"]
    tampered = json.loads(json.dumps(record))
    tampered["final"]["parameters"][0] += 1.0

    data = client.post("/compare", json={"record": tampered, "request": body}).json()
    first = data["first_difference"]
    assert first["phase"] == "final_state"
    assert first["component"] == "slope"
    assert first["round"] == 1  # after the last executed round


def test_compare_adopts_record_budgets_when_request_omits_them() -> None:
    body = base_request()
    body.pop("retry_limits", None)
    record = _train_with_record(body)["record"]
    data = client.post("/compare", json={"record": record, "request": body}).json()
    assert data["match"] is True


def test_compare_carries_explicit_record_budgets_into_replay() -> None:
    """The record pins effective budgets; an omitted request adopts them."""
    body = overflowing_request(
        retry_limits={"reuse_segment_limit": 1, "recompute_point_limit": 2}
    )
    record = _train_with_record(body)["record"]
    assert record["input"]["retry_limits_reuse_segment"] == 1
    assert record["input"]["retry_limits_recompute_point"] == 2

    request_without_limits = {k: v for k, v in body.items() if k != "retry_limits"}
    data = client.post(
        "/compare", json={"record": record, "request": request_without_limits}
    ).json()
    assert data["match"] is True


def test_compare_rejects_different_explicit_budgets() -> None:
    body = overflowing_request(
        retry_limits={"reuse_segment_limit": 1, "recompute_point_limit": 2}
    )
    record = _train_with_record(body)["record"]

    changed = json.loads(json.dumps(body))
    changed["retry_limits"]["reuse_segment_limit"] = 0
    data = client.post("/compare", json={"record": record, "request": changed}).json()
    assert data["match"] is False
    assert "retry_limits_reuse_segment" in data["reason"]


def test_compare_rejects_invalid_record_shape() -> None:
    body = base_request()
    record = _train_with_record(body)["record"]
    broken = json.loads(json.dumps(record))
    broken["input"]["segment_count"] = 99
    response = client.post("/compare", json={"record": broken, "request": body})
    assert response.status_code == 422, response.text


def test_compare_rejects_raw_non_finite_in_record() -> None:
    """A record may not carry a raw NaN; it must use the tag form."""
    body = base_request()
    record = _train_with_record(body)["record"]
    broken = json.loads(json.dumps(record))
    broken["rounds"][0]["processes"][0]["segments"][0]["gradient_fp32"][0] = float("nan")
    # Sent as a JSON literal, which Python's json module emits as NaN.
    response = client.post(
        "/compare",
        content=json.dumps({"record": broken, "request": body}, allow_nan=True),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422, response.text
    assert "tag" in response.text.lower()


def test_compare_locates_a_changed_numeric_kernel(monkeypatch) -> None:
    """Simulate an upgrade that changes the FP32 kernel between runs.

    The old record is produced by the current kernel.  With ``fork`` the child
    workers inherit a monkeypatched kernel, so the replay computes different
    gradients for one process — exactly the before/after rerun this feature
    exists for.  (Spawning would re-import the real kernel.)
    """
    import multiprocessing as mp

    if "fork" not in mp.get_all_start_methods():
        pytest.skip("fork start method unavailable")

    body = base_request()
    record = _train_with_record(body)["record"]

    import app.worker as worker_module
    from app import mathcore

    real = mathcore.linear_mse_gradient

    def shifted(readings, calibrations, slope, intercept):
        gradient = real(readings, calibrations, slope, intercept)
        # sensor-b's single segment is x=[1.0, 2.0]; sensor-a's 2-point segment
        # is x=[4.0, 5.0].  Perturb only sensor-b.
        if readings.size == 2 and float(readings[0]) == 1.0:
            gradient = gradient.copy()
            gradient[1] += np.float32(0.25)
        return gradient

    monkeypatch.setattr(worker_module, "START_METHOD", "fork")
    monkeypatch.setattr(worker_module, "linear_mse_gradient", shifted)

    data = client.post(
        "/compare", json={"record": record, "request": body}
    ).json()
    assert data["match"] is False
    first = data["first_difference"]
    assert first["round"] == 1
    assert first["phase"] == "gradient_fp32"
    assert first["process_id"] == "sensor-b"
    assert first["segment_index"] == 0
    assert first["component"] == "intercept"
    assert first["expected"] == record["rounds"][0]["processes"][1]["segments"][0][
        "gradient_fp32"
    ][1]
    assert first["actual"] == pytest.approx(first["expected"] + 0.25, rel=0, abs=1e-6)


def test_segment_digest_is_order_sensitive_and_stable() -> None:
    a = segment_digest([1.0, 2.0], [3.0, 4.0])
    b = segment_digest([1.0, 2.0], [3.0, 4.0])
    c = segment_digest([2.0, 1.0], [3.0, 4.0])
    assert a == b
    assert a != c
    assert len(a) == 64


def test_compare_reports_retention_mode_difference() -> None:
    """Same numbers but a changed reuse/recompute decision is a difference."""
    body = base_request()
    record = _train_with_record(body)["record"]
    tampered = json.loads(json.dumps(record))
    tampered["rounds"][0]["processes"][0]["segments"][0]["mode"] = "reused"

    data = client.post("/compare", json={"record": tampered, "request": body}).json()
    assert data["match"] is False
    first = data["first_difference"]
    assert first["phase"] == "retention"
    assert first["process_id"] == "sensor-a"
    assert first["segment_index"] == 0
    assert first["expected"] == "reused"
    assert first["actual"] == "recomputed"


def test_compare_reports_structural_differences_without_crashing() -> None:
    """Coarse structural differences still fit the response model."""
    body = base_request()
    record = _train_with_record(body)["record"]

    # Drop a whole process from the old record.
    missing_process = json.loads(json.dumps(record))
    missing_process["rounds"][0]["processes"].pop()
    data = client.post(
        "/compare", json={"record": missing_process, "request": body}
    ).json()
    assert data["match"] is False
    assert data["first_difference"]["phase"] == "processes"

    # Drop one segment: the round's segment set no longer matches.
    missing_segment = json.loads(json.dumps(record))
    missing_segment["rounds"][0]["processes"][0]["segments"].pop()
    data = client.post(
        "/compare", json={"record": missing_segment, "request": body}
    ).json()
    assert data["match"] is False
    assert data["first_difference"]["phase"] == "segments"
    assert data["first_difference"]["process_id"] == "sensor-a"

    # Flip a per-process overflow flag: caught by the overflow phase.
    flipped = json.loads(json.dumps(record))
    flipped["rounds"][0]["processes"][0]["overflowed"] = True
    data = client.post("/compare", json={"record": flipped, "request": body}).json()
    assert data["match"] is False
    assert data["first_difference"]["phase"] == "overflow"
    assert data["first_difference"]["process_id"] == "sensor-a"


def test_compare_reports_round_count_difference() -> None:
    body = base_request()
    record = _train_with_record(body)["record"]
    truncated = json.loads(json.dumps(record))
    truncated["rounds"] = []
    data = client.post("/compare", json={"record": truncated, "request": body}).json()
    assert data["match"] is False
    assert data["first_difference"]["phase"] == "round_count"
    assert data["first_difference"]["round"] == 1


def test_compare_reports_averaged_gradient_difference() -> None:
    body = base_request()
    record = _train_with_record(body)["record"]
    tampered = json.loads(json.dumps(record))
    tampered["rounds"][0]["averaged_gradient"][0] += 1.0
    data = client.post("/compare", json={"record": tampered, "request": body}).json()
    assert data["match"] is False
    assert data["first_difference"]["phase"] == "averaged_gradient"
    assert data["first_difference"]["component"] == "slope"


def test_compare_reports_final_state_step_difference() -> None:
    body = base_request()
    record = _train_with_record(body)["record"]
    tampered = json.loads(json.dumps(record))
    tampered["final"]["step"] += 1
    data = client.post("/compare", json={"record": tampered, "request": body}).json()
    assert data["match"] is False
    assert data["first_difference"]["phase"] == "final_state"
    assert data["first_difference"]["expected"] == body["step"] + 2
    assert data["first_difference"]["actual"] == body["step"] + 1


def test_record_meta_is_stable_across_runs() -> None:
    """The record's own metadata has no PIDs or timestamps, so two runs of the
    same input produce identical meta apart from nothing."""
    body = {"include_record": True, "record_meta": {"release": "before"}}
    first = _train_with_record(base_request(**body))["record"]["meta"]
    second = _train_with_record(base_request(**body))["record"]["meta"]
    assert first == second
    assert first["origin"] == "train"
    assert first["release"] == "before"
