"""Measure policy controls including image preprocessing; excludes runner IPC."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from .features import RADAR
from .policy import Drive


def benchmark(weights, steps=300, *, history_mode="contiguous"):
    if steps < 10:
        raise ValueError("Use at least 10 measured actions")
    if history_mode not in ("contiguous", "gapped"):
        raise ValueError("Choose contiguous or gapped frame history")
    policy = Drive()
    policy.load(weights)
    policy.choose_starting_tyre({"total_laps": 10})
    rng = np.random.default_rng(101)
    frames = rng.integers(0, 256, (8, 240, 320, 3), dtype=np.uint8)
    opponents = [{"valid": True, **{key: 0.2 for key, _ in RADAR}} for _ in range(4)]
    situation = dict(lap=3, total_laps=10, pit_window_open=True, pit_requested=False,
                     pit_status="none", mandatory_stop_served=False, tyre_compound="medium",
                     compounds_used=["medium"], two_compound_satisfied=False, grip_fraction=0.9)
    timings = []
    for tick in range(steps + 20):
        previous_index = tick - 1 if history_mode == "contiguous" else tick - 3
        observation = SimpleNamespace(frame=frames[tick % 8], previous_frame=frames[previous_index % 8],
                                      speed_mps=6.0, opponents=opponents, situation=situation,
                                      car_state={"damage_fraction": 0.1, "tyre_wear": 0.3}, tyre_wear=0.3)
        start = perf_counter_ns()
        action = policy.controls(observation)
        elapsed = (perf_counter_ns() - start) / 1e6
        if not np.isfinite(action[:2]).all():
            raise ValueError("Invalid action during benchmark")
        if tick >= 20:
            timings.append(elapsed)
    return {"kind": "synthetic_policy_latency", "steps": steps, "hardware": platform.platform(),
            "checkpoint": policy.checkpoint, "history_mode": history_mode,
            "p50_ms": float(np.percentile(timings, 50)), "p95_ms": float(np.percentile(timings, 95)),
            "p99_ms": float(np.percentile(timings, 99)), "max_ms": max(timings),
            "over_50ms": sum(t >= 50 for t in timings), "includes_preprocessing": True,
            "includes_serialization_ipc": False, "official_deadline_validated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--history-mode", choices=("contiguous", "gapped"), default="contiguous")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = benchmark(args.weights, args.steps, history_mode=args.history_mode)
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
