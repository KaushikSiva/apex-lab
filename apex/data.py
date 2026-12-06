"""Verified manifest splits and temporal pairing for organizer NPZ shards."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .features import context, resize


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dataset_split(root, validation_track, *, smoke=False):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("renderer") != "godot" and not (smoke and manifest.get("renderer") == "synthetic"):
        raise ValueError("Expected a Godot dataset; legacy geometry/renderers must not be mixed in")
    rows = manifest["shards"]
    by_name = {r["path"]: r for r in rows}
    if not rows or len(by_name) != len(rows):
        raise ValueError("Manifest must contain distinct shards")
    split = manifest["split"]
    train_names, test_names = set(split["train"]["shards"]), set(split["test"]["shards"])
    if train_names & test_names or train_names | test_names != set(by_name):
        raise ValueError("Train/test membership is overlapping or incomplete")
    train_tracks = {by_name[n]["map"] for n in train_names}
    test_tracks = {by_name[n]["map"] for n in test_names}
    if train_tracks & test_tracks or validation_track not in train_tracks:
        raise ValueError("Validation must be a whole training circuit; official test circuits stay untouched")
    groups = {"train": [], "validation": [], "test": []}
    excluded = []
    hashes = set()
    for row in rows:
        path = (root / "shards" / row["path"]).resolve()
        if not path.is_relative_to(root / "shards"):
            raise ValueError("Shard path escapes the dataset directory")
        sha = digest(path)
        if sha != row["sha256"] or sha in hashes:
            raise ValueError(f"Checksum mismatch or duplicate shard contents: {row['path']}")
        hashes.add(sha)
        if row.get("renderer", manifest["renderer"]) != manifest["renderer"]:
            excluded.append(row["path"])
            continue
        group = "test" if row["path"] in test_names else (
            "validation" if row["map"] == validation_track else "train")
        groups[group].append(path)
    if any(not group for group in groups.values()):
        raise ValueError("Need nonempty train, validation and untouched test groups")
    return groups, {"manifest_sha256": digest(root / "manifest.json"),
                    "renderer": manifest["renderer"], "validation_track": validation_track,
                    "excluded_other_renderer_shards": excluded,
                    "shards": rows, "split": {k: [p.name for p in v] for k, v in groups.items()}}


def history_indices(episodes, ticks):
    result = np.arange(len(ticks))
    valid = ((episodes[1:] >= 0) & (episodes[1:] == episodes[:-1]) & (ticks[1:] == ticks[:-1] + 1))
    result[1:] -= valid.astype(int)
    return result


def load_shard(path, *, temporal=True, resize_fn=resize):
    with np.load(path, allow_pickle=False) as shard:
        frames = shard["frames"]
        n = len(frames)
        if not n:
            raise ValueError(f"Empty shard: {path}")
        images = np.stack([resize_fn(frame) for frame in frames])
        speeds = shard["speeds"]
        targets = shard["actions"].astype(np.float32)
        if targets.shape != (n, 2) or speeds.shape != (n,) or not np.isfinite(targets).all():
            raise ValueError(f"Invalid actions/speeds in {path}")
        if (targets[:, 1] < 0).any():
            raise ValueError("Negative speed label")
        episodes = shard["episode_ids"] if "episode_ids" in shard else np.full(n, -1)
        ticks = shard["ticks"] if "ticks" in shard else np.zeros(n)
        indices = history_indices(episodes, ticks) if temporal else np.arange(n)
        wear = shard["tyre_wear"] if "tyre_wear" in shard else np.full(n, np.nan)
        states = shard["contexts"] if "contexts" in shard else None
        features = []
        for i in range(n):
            state = json.loads(str(states[i])) if states is not None else {}
            features.append(context(speeds[i], wear=float(wear[i]) if np.isfinite(wear[i]) else None,
                                    situation=state.get("situation"), car_state=state.get("car_state"),
                                    opponents=state.get("opponents", ()), history=indices[i] != i))
        recovery = shard["is_recovery"].astype(bool) if "is_recovery" in shard else np.zeros(n, dtype=bool)
    return images, np.asarray(features), targets / np.array([0.4, 8], np.float32), indices, recovery


def batches(paths, batch_size, *, temporal=True, rng=None, resize_fn=resize):
    order = rng.permutation(len(paths)) if rng is not None else range(len(paths))
    for index in order:
        images, features, labels, history, recovery = load_shard(paths[index], temporal=temporal, resize_fn=resize_fn)
        rows = rng.permutation(len(images)) if rng is not None else np.arange(len(images))
        for start in range(0, len(rows), batch_size):
            selected = rows[start:start + batch_size]
            pairs = np.concatenate((images[selected], images[history[selected]]), axis=3)
            yield pairs, features[selected], labels[selected], recovery[selected]


class MemoryDataset:
    """Keep resized samples in RAM so each batch can mix circuits and segments."""

    def __init__(self, paths, *, temporal=True, resize_fn=resize, max_bytes=2 * 1024**3):
        parts, total, offset = [], 0, 0
        for path in paths:
            item = list(load_shard(path, temporal=temporal, resize_fn=resize_fn))
            total += sum(array.nbytes for array in item)
            if total > max_bytes:
                raise ValueError("Resized training data exceeds the 2 GiB RAM cache limit")
            item[3] = item[3] + offset
            offset += len(item[0])
            parts.append(item)
        if not parts:
            raise ValueError("Cannot cache an empty dataset")
        self.images, self.features, self.labels, self.history, self.recovery = (
            np.concatenate([part[index] for part in parts]) for index in range(5))
        self.nbytes = total

    def batches(self, batch_size, *, rng=None):
        rows = rng.permutation(len(self.images)) if rng is not None else np.arange(len(self.images))
        for start in range(0, len(rows), batch_size):
            selected = rows[start:start + batch_size]
            pairs = np.concatenate((self.images[selected], self.images[self.history[selected]]), axis=3)
            yield pairs, self.features[selected], self.labels[selected], self.recovery[selected]
