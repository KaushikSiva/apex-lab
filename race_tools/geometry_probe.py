"""Compare camera geometry blends on validation only; never changes a live driver."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from apex.data import dataset_split, digest
from apex.features import context
from apex.runtime import load_runtime


def compare(dataset, weights, sim_source, output, samples=300):
    sys.path.insert(0, str(Path(sim_source).resolve() / "src"))
    from participants.cv_planner import Driver, _centerline
    from types import SimpleNamespace
    groups, provenance = dataset_split(dataset, "Spa")
    model, pair, filename = load_runtime(weights)
    if model.temporal:
        raise ValueError("This probe compares single-frame policies")
    checksum = digest(Path(weights) / filename)
    cv = Driver()
    rng = np.random.default_rng(99)
    records = []
    for path in groups["validation"]:
        with np.load(path, allow_pickle=False) as shard:
            frames, speeds, actions, wear = (shard[k] for k in ("frames", "speeds", "actions", "tyre_wear"))
            ahead = shard["opponents_ahead"]
            indices = np.sort(rng.choice(len(frames), min(samples, len(frames)), replace=False))
            for i in indices:
                feat = context(float(speeds[i]), wear=float(wear[i]) if np.isfinite(wear[i]) else None)
                learned = model.predict(pair(frames[i], None, False), feat) * [0.4, 8]
                geometric = cv.drive(SimpleNamespace(frame=frames[i], speed_mps=float(speeds[i])))
                x, _ = _centerline(frames[i])
                records.append((actions[i], learned, [geometric.steering_rad, geometric.target_speed_mps],
                                bool(len(x) and x[-1] >= 2.5), bool(ahead[i]), path.name))
        print(json.dumps({"processed": path.name, "samples": len(indices)}), flush=True)
    target, learned, geometric = [np.array([row[i] for row in records]) for i in range(3)]
    confident = np.array([row[3] for row in records])
    traffic = np.array([row[4] for row in records])
    independent = np.array([not row[5].endswith("_vision_lap.npz") for row in records])
    # Both vision_lap and demo_vision_lap are excluded from this independent-teacher view.
    results = []
    for gate in ("all_confident", "no_opponents_ahead"):
        eligible = confident & (~traffic if gate == "no_opponents_ahead" else True)
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            prediction = learned.copy()
            prediction[eligible, 0] = ((1 - fraction) * learned[eligible, 0]
                                       + fraction * geometric[eligible, 0])
            errors = abs(prediction - target)
            results.append({"gate": gate, "geometry_steering_fraction": fraction,
                "eligible_fraction": float(eligible.mean()), "all_score": float((errors / [.4, 8]).mean()),
                "independent_teacher_score": float((errors[independent] / [.4, 8]).mean()),
                "steering_mae_rad": float(errors[:, 0].mean()),
                "independent_steering_mae_rad": float(errors[independent, 0].mean())})
    report = {"kind": "offline_geometry_blend_probe", "weights_sha256": checksum,
        "manifest_sha256": provenance["manifest_sha256"], "samples": len(records), "results": results,
        "selected": min(results, key=lambda row: row["independent_teacher_score"]),
        "official_test_evaluated": False, "race_validated": False,
        "note": "Speed remains learned. Geometry labels are not independent in vision_lap. Traffic gate uses dataset opponents_ahead; runtime parity requires validation."}
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "weights", "sim-source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--samples", type=int, default=300)
    args = parser.parse_args()
    report = compare(args.data, args.weights, args.sim_source, args.output, args.samples)
    print(json.dumps(report["selected"], indent=2))


if __name__ == "__main__":
    main()
