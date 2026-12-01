"""Command-line rehearsal: clean step, single-side overflow + retry, budget stop.

Usage:
    python examples/rehearsal.py --base-url http://127.0.0.1:8000
    python examples/rehearsal.py            # in-process TestClient, no server

Must run under a ``__main__`` guard: the server spawns worker processes, and
this script itself is harmless either way, but the guard keeps the example
copy-pasteable into any spawn-based launcher.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def clean_body() -> dict:
    return {
        "processes": [
            {
                "process_id": "sensor-a",
                "segments": [
                    {"readings": [1.0, 2.0, 3.0, 4.0], "calibrations": [2.1, 4.2, 5.9, 8.1]},
                    {"readings": [5.0, 6.0], "calibrations": [10.2, 11.8]},
                ],
            },
            {
                "process_id": "sensor-b",
                "segments": [
                    {"readings": [1.5, 2.5, 3.5], "calibrations": [3.0, 5.1, 6.8]},
                ],
            },
        ],
        "parameters": {"slope": 1.0, "intercept": 0.0},
        "momentum": {"slope": 0.1, "intercept": -0.05},
        "step": 12,
        "scale": 8.0,
    }


def overflow_body() -> dict:
    """sensor-a overflows at scale 8 but fits at the halved retry scale 4.

    One point (x=100, y=50) with slope=1, intercept=0 gives a slope gradient of
    2 * (100 - 50) * 100 = 10000: 80000 scaled by 8 (overflow), 40000 scaled by
    4 (finite).  sensor-b stays finite, which demonstrates that both sides
    discard round 1 anyway.
    """
    body = clean_body()
    body["processes"] = [
        {"process_id": "sensor-a", "segments": [{"readings": [100.0], "calibrations": [50.0]}]},
        {"process_id": "sensor-b", "segments": [{"readings": [1.0, 2.0], "calibrations": [1.0, 2.0]}]},
    ]
    body["parameters"] = {"slope": 1.0, "intercept": 0.0}
    body["scale"] = 8.0
    return body


def budget_body() -> dict:
    """Same overflow, but no budget to reuse or recompute anything."""
    body = overflow_body()
    body["retry_limits"] = {"reuse_segment_limit": 0, "recompute_point_limit": 0}
    return body


def post(base_url: str | None, path: str, body: dict) -> dict:
    if base_url:
        import urllib.request

        request = urllib.request.Request(
            base_url.rstrip("/") + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())
    from fastapi.testclient import TestClient

    from app.main import app

    response = TestClient(app).post(path, json=body)
    response.raise_for_status()
    return response.json()


def train(base_url: str | None, body: dict) -> dict:
    return post(base_url, "/train", body)


def compare(base_url: str | None, record: dict, body: dict) -> dict:
    return post(base_url, "/compare", {"record": record, "request": body})


def summarize(name: str, result: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"status={result['status']} step={result['step']} restored={result['state_restored']}")
    for round_report in result["rounds"]:
        print(
            f"  round {round_report['round']}: outcome={round_report['outcome']} "
            f"scale={round_report['scale']} overflow={round_report['overflow_processes']}"
        )
        for process in round_report["processes"]:
            print(
                f"    {process['process_id']} pid={process['worker_pid']} "
                f"overflow={process['overflowed']} components={process['overflow_components']} "
                f"reused={process['reused_segments']} recomputed={process['recomputed_segments']}"
            )
    retained = result["retention"]
    print(
        f"  retained: reused={retained['reused_segments']} "
        f"recomputed={retained['recomputed_segments']} "
        f"recomputed_points={retained['recomputed_points']}"
    )
    print(
        "  parameters="
        f"{result['parameters']} momentum={result['momentum']} "
        f"gradient={result['gradient']}"
    )


def record_replay(base_url: str | None) -> None:
    """Generate a record from /train, then replay it via /compare."""
    body = overflow_body()
    print("\n=== record + replay (before/after rerun) ===")
    trained = train(base_url, {**body, "include_record": True,
                              "record_meta": {"release": "before"}})
    record = trained["record"]
    print(f"record: {len(json.dumps(record))} bytes, "
          f"rounds={len(record['rounds'])}, "
          f"segments={record['input']['segment_count']}, "
          f"origin={record['meta']['origin']}")
    print("  non-finite values are tagged:",
          "Infinity" in json.dumps(record) or "NaN" in json.dumps(record))

    same = compare(base_url, record, body)
    print(f"  replay same inputs  -> match={same['match']}")

    changed = json.loads(json.dumps(body))
    changed["processes"][0]["segments"][0]["readings"][0] = 100.5
    refused = compare(base_url, record, changed)
    print(f"  replay changed input -> match={refused['match']} "
          f"reason={refused['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=None, help="Running server; omit for in-process")
    parser.add_argument("--json", action="store_true", help="Print raw JSON too")
    args = parser.parse_args()

    for name, body in (
        ("clean step", clean_body()),
        ("single-side overflow with retry", overflow_body()),
        ("retry budget exceeded", budget_body()),
    ):
        result = train(args.base_url, body)
        summarize(name, result)
        if args.json:
            print(json.dumps(result, indent=2))

    record_replay(args.base_url)


if __name__ == "__main__":
    main()
