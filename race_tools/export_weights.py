"""Export a checkpoint with unseen race-context channels fixed to training defaults."""

import argparse
import json
from pathlib import Path

import numpy as np

from apex.data import dataset_split, digest
from apex.features import CONTEXT_SIZE, context
from apex.runtime import load_runtime


def export(dataset, source, output, validation_track="Spa"):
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
        "note": "Preserves predictions on training-schema observations; race strategy still receives full context."}
    (output.parent / (output.name + "-export.json")).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-track", default="Spa")
    args = parser.parse_args()
    print(json.dumps(export(args.data, args.weights, args.output, args.validation_track), indent=2))


if __name__ == "__main__":
    main()
