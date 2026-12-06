"""Cache the Apex camera resize once, preserving labels, temporal indices and splits."""

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .verify_dataset import digest, verify


def prepare(dataset, output, *, architecture="tiny"):
    root = Path(__file__).resolve().parents[1]
    if architecture == "tiny":
        from apex.features import HEIGHT, WIDTH, resize
        feature_paths = [root / "apex/features.py"]
    elif architecture == "resnet":
        from apex.resnet_numpy import HEIGHT, WIDTH, resize
        feature_paths = [root / "apex/resnet_numpy.py", root / "participants/pretrained_policy.py"]
    else:
        raise ValueError("Choose the tiny or resnet cache architecture")
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new cache directory: {output}")
    if output.is_relative_to(dataset):
        raise ValueError("Place the derived cache outside the raw dataset directory")
    verified = verify(dataset)
    manifest = json.loads((dataset / "manifest.json").read_text())
    feature_hashes = {str(p.relative_to(root)): digest(p) for p in feature_paths}
    started = perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gp-cache-", dir=output.parent) as temporary:
        stage = Path(temporary) / "dataset"
        (stage / "shards").mkdir(parents=True)
        result = copy.deepcopy(manifest)
        excluded = [r["path"] for r in result["shards"]
                    if r.get("renderer", result["renderer"]) != "godot"]
        result["shards"] = [r for r in result["shards"] if r["path"] not in excluded]
        by_name = {r["path"]: r for r in result["shards"]}
        for split in result["split"].values():
            split["shards"] = [name for name in split["shards"] if name not in excluded]
            split["frames"] = sum(by_name[name]["frames"] for name in split["shards"])
        result["total_frames"] = sum(r["frames"] for r in result["shards"])
        raw_bytes = cached_bytes = 0
        for row in result["shards"]:
            source = dataset / "shards" / row["path"]
            destination = stage / "shards" / row["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            # One raw shard at a time. Only the RGB tensor changes; all labels,
            # rollout IDs, timestamps, radar/context and split membership survive.
            with np.load(source, allow_pickle=False) as shard:
                frames = shard["frames"]
                resized = np.empty((len(frames), HEIGHT, WIDTH, 3), dtype=np.uint8)
                for index, frame in enumerate(frames):
                    resized[index] = resize(frame)
                del frames
                arrays = {name: shard[name] for name in shard.files if name != "frames"}
                arrays["frames"] = resized
                # Uncompressed NPZ trades some disk space for less CPU work per epoch.
                np.savez(destination, **arrays)
            raw_bytes += source.stat().st_size
            cached_bytes += destination.stat().st_size
            row["source_sha256"] = row["sha256"]
            row["sha256"] = digest(destination)
            row["bytes"] = destination.stat().st_size
            print(json.dumps({"cached": row["path"], "frames": len(resized)}), flush=True)
        if any(digest(root / path) != expected for path, expected in feature_hashes.items()):
            raise RuntimeError("The resize implementation changed while building the cache")
        if digest(dataset / "manifest.json") != verified["manifest_sha256"]:
            raise RuntimeError("The raw manifest changed while building the cache")
        # Detect raw-shard mutations during preparation, not just at its start.
        for row in verified["shards"]:
            if digest(dataset / "shards" / row["path"]) != row["sha256"]:
                raise RuntimeError(f"Raw shard changed while building the cache: {row['path']}")
        result["total_bytes"] = cached_bytes
        result["preprocessing"] = {
            "kind": "apex_camera_resize_cache", "image_shape": [HEIGHT, WIDTH, 3],
            "architecture": architecture, "feature_code_sha256": feature_hashes,
            "source_manifest_sha256": verified["manifest_sha256"],
            "source_verification": verified,
            "excluded_other_renderer_shards": excluded,
            "labels_and_splits_preserved": True, "compression": "uncompressed_npz",
            "raw_bytes": raw_bytes, "cached_bytes": cached_bytes,
            "preparation_seconds": perf_counter() - started,
        }
        (stage / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
        stage.rename(output)
    return result["preprocessing"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", choices=("tiny", "resnet"), default="tiny")
    args = parser.parse_args()
    try:
        report = prepare(args.dataset, args.output, architecture=args.architecture)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Cache preparation failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
