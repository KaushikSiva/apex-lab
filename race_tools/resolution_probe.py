"""Public-camera resolution stress test; this is not the official Godot renderer."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def run(source, weights, output, track, seed, width, height):
    from simulation.grand_prix.cli import load_driver
    from simulation.grand_prix.time_trial import TimeTrialConfig, run_lap
    from race_tools.benchmark import tree_digest
    from race_tools.public_sim import simulator_info
    identity = {"source": tree_digest(source, source=True), "weights": tree_digest(weights)}
    driver = load_driver(source, "driver:Drive", weights)
    times = []

    def measured(obs):
        start = perf_counter_ns()
        action = driver(obs)
        times.append((perf_counter_ns() - start) / 1e6)
        return action

    result = run_lap(measured, TimeTrialConfig(map_name=track, seed=seed, camera_seed=seed,
                     image_width=width, image_height=height), cutoff_s=180)
    latency = {"steps": len(times), "p99_ms": float(np.percentile(times, 99)),
               "max_ms": max(times), "over_50ms": sum(t >= 50 for t in times),
               "includes_serialization_ipc": False}
    if identity != {"source": tree_digest(source, source=True), "weights": tree_digest(weights)}:
        raise RuntimeError("Source or weights changed during the resolution probe")
    simulator = simulator_info()
    simulator["camera_shape"] = [height, width, 3]
    report = {"kind": "public_camera_resolution_stress", "track": track, "seed": seed,
        "identity": identity, "simulator": simulator,
        "camera_shape": [height, width, 3], "result": result, "latency": latency,
        "passed": bool(result["valid"] and result["track_limit_excursions"] == 0 and not latency["over_50ms"]),
        "competition_camera_validated": False, "note": "Same public CPU renderer at a new resolution; not Godot."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--track", default="Spielberg")
    parser.add_argument("--seed", type=int, default=14001)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
