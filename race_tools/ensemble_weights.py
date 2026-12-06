"""Package two validated ResNet checkpoints in one offline inference artifact."""

import argparse
import json
from pathlib import Path

import numpy as np

from apex.data import digest
from apex.resnet_numpy import CHECKPOINT, NumpyPolicy


def combine(base, member, output, fraction=.25):
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Choose a finite ensemble fraction strictly between zero and one")
    base, member, output = Path(base), Path(member), Path(output)
    first, second = NumpyPolicy(base), NumpyPolicy(member)
    if first.ensemble is not None or second.ensemble is not None:
        raise ValueError("Use standalone checkpoints; nested ensembles are not supported")
    if first.speed_cap != second.speed_cap:
        raise ValueError("Ensemble members must use the same speed cap")
    with np.load(base / CHECKPOINT, allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in source.files}
    with np.load(member / CHECKPOINT, allow_pickle=False) as source:
        arrays.update({"ensemble." + key: source[key].copy() for key in source.files})
    arrays["ensemble_fraction"] = np.float32(fraction)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / CHECKPOINT, **arrays)
    NumpyPolicy(output)
    report = {"kind": "prediction_ensemble", "member_fraction": fraction,
        "base_weights_sha256": digest(base / CHECKPOINT),
        "member_weights_sha256": digest(member / CHECKPOINT),
        "weights_sha256": digest(output / CHECKPOINT),
        "temporal": first.temporal or second.temporal,
        "note": "Blend raw predictions before action clipping. Geometry settings come from the base checkpoint."}
    (output.parent / (output.name + "-ensemble.json")).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "member", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=.25)
    print(json.dumps(combine(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
