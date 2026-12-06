"""Verify an organizer dataset, or verify and extract its downloaded ZIP."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from tempfile import TemporaryDirectory
import zipfile

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_headers(path):
    """Inspect shapes without decompressing the full image tensors into RAM."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if not item.filename.endswith(".npy"):
                continue
            key = item.filename[:-4]
            if key in result:
                raise ValueError(f"Duplicate array {key} in {path.name}")
            with archive.open(item) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError(f"Unsupported NPY header version: {version}")
            if dtype.hasobject:
                raise ValueError(f"Object/pickle array {key} in {path.name}")
            result[key] = (shape, dtype)
    return result


def verify(root):
    root = Path(root).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = manifest["shards"]
    by_name = {row["path"]: row for row in rows}
    if not rows or len(by_name) != len(rows):
        raise ValueError("Expected a nonempty list of distinct manifest shards")
    split = manifest["split"]
    train = set(split["train"]["shards"])
    test = set(split["test"]["shards"])
    if not train or not test or train & test or train | test != set(by_name):
        raise ValueError("Train/test split is empty, overlapping, or incomplete")
    tracks = {name: sorted({by_name[p]["map"] for p in group})
              for name, group in (("train", train), ("test", test))}
    if set(tracks["train"]) & set(tracks["test"]):
        raise ValueError("A circuit occurs in both train and test splits")
    verified = []
    seen_hashes = set()
    for row in rows:
        path = (root / "shards" / row["path"]).resolve()
        if not path.is_relative_to(root / "shards"):
            raise ValueError("Shard path escapes the dataset directory")
        actual = digest(path)
        if actual != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {row['path']}")
        if actual in seen_hashes:
            raise ValueError(f"Duplicate shard contents: {row['path']}")
        seen_hashes.add(actual)
        renderer = row.get("renderer", manifest.get("renderer"))
        expanded_cpu = (manifest.get("renderer") == "godot" and renderer == "numpy"
                        and row.get("segment_type") == "race_overtake")
        if renderer != "godot" and not expanded_cpu:
            raise ValueError(f"Expected current Godot data: {row['path']}")
        headers = array_headers(path)
        shape, dtype = headers["frames"]
        expected_shape = (120, 160, 3) if expanded_cpu else (240, 320, 3)
        if len(shape) != 4 or shape[1:] != expected_shape or dtype != np.dtype("uint8") or shape[0] < 1:
            raise ValueError(f"Expected N×{expected_shape} uint8 frames: {row['path']}")
        count = shape[0]
        for field, expected in (("speeds", (count,)), ("actions", (count, 2))):
            if headers[field][0] != expected or not np.issubdtype(headers[field][1], np.number):
                raise ValueError(f"Invalid {field} header: {row['path']}")
        for field in ("episode_ids", "ticks", "is_recovery", "contexts", "tyre_wear"):
            if field in headers and headers[field][0] != (count,):
                raise ValueError(f"Invalid {field} header: {row['path']}")
        if "frames" in row and row["frames"] != count:
            raise ValueError(f"Manifest frame count mismatch: {row['path']}")
        # The much smaller action/state arrays can be checked without loading RGB.
        with np.load(path, allow_pickle=False) as shard:
            speeds, actions = shard["speeds"], shard["actions"]
            if not np.isfinite(speeds).all() or not np.isfinite(actions).all():
                raise ValueError(f"Nonfinite action/speed data: {row['path']}")
            if (speeds < 0).any() or (actions[:, 1] < 0).any():
                raise ValueError(f"Negative speed data: {row['path']}")
            for field in ("renderer", "map", "segment_type"):
                expected = row.get(field, manifest.get(field))
                if field in shard and expected is not None and shard[field].item() != expected:
                    raise ValueError(f"Shard {field} disagrees with manifest: {row['path']}")
        verified.append({"path": row["path"], "sha256": actual, "frames": count, "renderer": renderer,
                         "track": row["map"], "split": "train" if row["path"] in train else "test",
                         "has_temporal_indices": "episode_ids" in headers and "ticks" in headers,
                         "has_contexts": "contexts" in headers})
    return {"kind": "verified_dataset", "manifest_sha256": digest(manifest_path),
            "frames": sum(row["frames"] for row in verified), "tracks": tracks,
            "shards": verified, "geometry_verified": False,
            "note": "Use the current garage ZIP hash to establish release/geometry provenance."}


def extract_verified(archive_path, expected_sha256, output):
    archive_path, output = Path(archive_path), Path(output).resolve()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("Supply the 64-character SHA-256 shown in the current garage")
    if output.exists():
        raise FileExistsError(f"Choose a new dataset directory: {output}")
    archive_hash = digest(archive_path)
    if archive_hash != expected_sha256.lower():
        raise ValueError("ZIP SHA-256 does not match the supplied garage release")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gp-dataset-", dir=output.parent) as temporary:
        stage = Path(temporary)
        with zipfile.ZipFile(archive_path) as archive:
            seen = set()
            total_bytes = 0
            for item in archive.infolist():
                relative = PurePosixPath(item.filename)
                mode = item.external_attr >> 16
                if (relative.is_absolute() or ".." in relative.parts or "\\" in item.filename
                        or stat.S_ISLNK(mode) or item.filename in seen):
                    raise ValueError(f"Unsafe or duplicate ZIP member: {item.filename}")
                seen.add(item.filename)
                total_bytes += item.file_size
                if total_bytes > 64 * 1024**3:
                    raise ValueError("Dataset extraction exceeds 64 GiB")
                target = stage.joinpath(*relative.parts)
                if item.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(item) as source, target.open("xb") as destination:
                        shutil.copyfileobj(source, destination)
        manifests = list(stage.rglob("manifest.json"))
        if len(manifests) != 1:
            raise ValueError("Expected exactly one manifest.json in the downloaded ZIP")
        dataset = manifests[0].parent
        report = verify(dataset)
        report["archive_sha256"] = archive_hash
        report["matches_supplied_garage_hash"] = True
        (dataset / "race-tools-verification.json").write_text(json.dumps(report, indent=2) + "\n")
        # Rename only after every shard passes. Never leave a partial output dataset.
        dataset.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset", type=Path, help="verify an already extracted dataset")
    mode.add_argument("--archive", type=Path, help="verify and extract a garage ZIP")
    parser.add_argument("--sha256", help="current garage ZIP digest; required with --archive")
    parser.add_argument("--output", type=Path, help="new extracted dataset directory")
    args = parser.parse_args()
    if args.archive and not (args.sha256 and args.output):
        parser.error("--archive requires --sha256 and --output")
    if args.dataset and (args.sha256 or args.output):
        parser.error("--sha256 and --output apply only to --archive")
    try:
        report = (extract_verified(args.archive, args.sha256, args.output)
                  if args.archive else verify(args.dataset))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Dataset verification failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
