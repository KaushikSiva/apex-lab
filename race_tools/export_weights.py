"""Export a checkpoint with unseen race-context channels fixed to training defaults."""

import argparse
import json
from pathlib import Path

import numpy as np

from apex.data import dataset_split, digest
from apex.features import CONTEXT_SIZE, context
from apex.runtime import load_runtime


def export(dataset, source, output, validation_track="Spa", geometry_fraction=None, geometry_speed_fraction=None,
           geometry_min_distance=2.5, geometry_parameters=None):
    if geometry_fraction is not None and not 0 <= geometry_fraction <= 1:
        raise ValueError("Geometry fraction must be in [0, 1]")
    if geometry_speed_fraction is not None and not 0 <= geometry_speed_fraction <= 1:
        raise ValueError("Geometry speed fraction must be in [0, 1]")
    if not 1 <= geometry_min_distance <= 10:
        raise ValueError("Geometry visibility must be in [1, 10] metres")
    geometry_parameters = geometry_parameters or {}
    if (set(geometry_parameters) - {"max_speed", "lateral_accel", "braking"}
            or any(not 1 <= value <= 8 for value in geometry_parameters.values())):
        raise ValueError("Geometry speed/acceleration/braking parameters must be in [1, 8]")
    groups, provenance = dataset_split(dataset, validation_track)
    # This transformation is only justified when all training contexts are absent.
    for path in groups["train"]:
        with np.load(path, allow_pickle=False) as shard:
            if "contexts" in shard:
                raise ValueError("Context-supervised dataset: export the original checkpoint instead")
    _, _, filename = load_runtime(source)
    source_path = Path(source) / filename
    with np.load(source_path, allow_pickle=False) as checkpoint:
        arrays = {name: checkpoint[name].copy() for name in checkpoint.files}
    if geometry_fraction is not None:
        if filename != "apex-resnet.weights.npz":
            raise ValueError("Geometry variants currently require a ResNet checkpoint")
        arrays["geometry_steer_fraction"] = np.float32(geometry_fraction)
    if geometry_speed_fraction is not None:
        if filename != "apex-resnet.weights.npz":
            raise ValueError("Geometry variants currently require a ResNet checkpoint")
        arrays["geometry_speed_fraction"] = np.float32(geometry_speed_fraction)
    if geometry_fraction is not None or geometry_speed_fraction is not None:
        arrays["geometry_min_distance"] = np.float32(geometry_min_distance)
    for key, value in geometry_parameters.items():
        if filename != "apex-resnet.weights.npz":
            raise ValueError("Geometry variants currently require a ResNet checkpoint")
        arrays["geometry_" + key] = np.float32(value)
    defaults = context(0, wear=0, history=False)
    # Speed, observed wear (duplicated in the car-state wear channel), and history
    # are supervised. Other fields were constant in every training observation.
    fixed = np.array([i for i in range(CONTEXT_SIZE) if i not in (0, 2, 12, 15)])
    if filename == "apex-resnet.weights.npz":
        weights, bias = arrays["head.0.weight"], arrays["head.0.bias"]
        indices = weights.shape[0] - CONTEXT_SIZE + fixed
        bias += defaults[fixed] @ weights[indices]
        weights[indices] = 0
    else:
        weights, bias = arrays["fc.weight"], arrays["fc.bias"]
        indices = weights.shape[1] - CONTEXT_SIZE + fixed
        bias += weights[:, indices] @ defaults[fixed]
        weights[:, indices] = 0
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    destination = output / filename
    np.savez_compressed(destination, **arrays)
    load_runtime(output)
    report = {"kind": "constant_training_context_fold", "checkpoint": filename,
        "source_weights_sha256": digest(source_path), "weights_sha256": digest(destination),
        "source_manifest_sha256": provenance["manifest_sha256"],
        "fixed_context_indices": fixed.tolist(), "supervised_context_indices": [0, 2, 12, 15],
        "validation_track": validation_track, "official_test_evaluated": False,
        "geometry_steer_fraction": geometry_fraction,
        "geometry_speed_fraction": geometry_speed_fraction,
        "geometry_min_distance": geometry_min_distance,
        "geometry_parameters": geometry_parameters,
        "note": "Preserves predictions on training-schema observations; race strategy still receives full context."}
    (output.parent / (output.name + "-export.json")).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-track", default="Spa")
    parser.add_argument("--geometry-fraction", type=float)
    parser.add_argument("--geometry-speed-fraction", type=float)
    parser.add_argument("--geometry-min-distance", type=float, default=2.5)
    for name in ("max-speed", "lateral-accel", "braking"):
        parser.add_argument("--geometry-" + name, type=float)
    args = parser.parse_args()
    print(json.dumps(export(args.data, args.weights, args.output, args.validation_track,
                            args.geometry_fraction, args.geometry_speed_fraction, args.geometry_min_distance,
                            {name: getattr(args, "geometry_" + name) for name in ("max_speed", "lateral_accel", "braking")
                             if getattr(args, "geometry_" + name) is not None}), indent=2))


if __name__ == "__main__":
    main()
