import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from apex.data import dataset_split, load_shard
from race_tools.cache_dataset import prepare
from race_tools.tests.test_dataset import fixture
from race_tools.verify_dataset import digest


class CacheTests(unittest.TestCase):
    def test_global_shuffle_preserves_history_within_each_shard(self):
        from apex.data import MemoryDataset, batches
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root)
            paths = [root / "shards/Spielberg.npz", root / "shards/Spa.npz"]
            for index, path in enumerate(paths):
                with np.load(path) as shard:
                    arrays = dict(shard)
                arrays["frames"][0] = 20 + index * 50
                arrays["frames"][1] = 30 + index * 50
                np.savez(path, **arrays)
            cached = MemoryDataset(paths)
            expected = np.concatenate([batch[0] for batch in batches(paths, 2)])
            actual = np.concatenate([batch[0] for batch in cached.batches(3)])
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(cached.history.tolist(), [0, 0, 2, 2])
            shuffled = np.concatenate([batch[0] for batch in cached.batches(3, rng=np.random.default_rng(2026))])
            self.assertCountEqual([tuple(row[0, 0]) for row in shuffled],
                                  [tuple(row[0, 0]) for row in expected])
            with self.assertRaisesRegex(ValueError, "RAM cache"):
                MemoryDataset(paths, max_bytes=1)

    def test_expanded_cpu_overtaking_is_verified_but_excluded_from_godot_training(self):
        from race_tools.verify_dataset import verify
        with TemporaryDirectory() as temporary:
            raw, cached = Path(temporary) / "raw", Path(temporary) / "cached"
            manifest = fixture(raw)
            path = raw / "shards/Spielberg_race_overtake.npz"
            np.savez(path, frames=np.zeros((2, 120, 160, 3), np.uint8),
                     speeds=np.ones(2), actions=np.zeros((2, 2)), renderer="numpy",
                     map="Spielberg", segment_type="race_overtake")
            manifest["shards"].append({"path": path.name, "map": "Spielberg", "frames": 2,
                "sha256": digest(path), "renderer": "numpy", "segment_type": "race_overtake"})
            manifest["split"]["train"]["shards"].append(path.name)
            (raw / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(verify(raw)["frames"], 8)
            groups, provenance = dataset_split(raw, "Spa")
            self.assertEqual([p.name for p in groups["train"]], ["Spielberg.npz"])
            self.assertEqual(provenance["excluded_other_renderer_shards"], [path.name])
            with contextlib.redirect_stdout(io.StringIO()):
                report = prepare(raw, cached, architecture="resnet")
            self.assertEqual(report["excluded_other_renderer_shards"], [path.name])
            result = json.loads((cached / "manifest.json").read_text())
            self.assertEqual(result["total_frames"], 6)
            self.assertNotIn(path.name, result["split"]["train"]["shards"])
            self.assertFalse((cached / "shards" / path.name).exists())

    def test_resnet_cache_preserves_exact_transform_and_temporal_pairs(self):
        from apex.resnet_numpy import resize
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, cached = root / "raw", root / "cached"
            manifest = fixture(raw)
            path = raw / "shards/Spielberg.npz"
            with np.load(path) as shard:
                arrays = dict(shard)
            arrays["frames"] = np.random.default_rng(12).integers(0, 256, (2, 240, 320, 3), dtype=np.uint8)
            np.savez(path, **arrays)
            manifest["shards"][0]["sha256"] = digest(path)
            (raw / "manifest.json").write_text(json.dumps(manifest))
            with contextlib.redirect_stdout(io.StringIO()):
                report = prepare(raw, cached, architecture="resnet")
            self.assertEqual(report["image_shape"], [64, 96, 3])
            self.assertEqual(report["architecture"], "resnet")
            self.assertEqual(len(report["feature_code_sha256"]), 2)
            before = load_shard(path, resize_fn=resize)
            after = load_shard(cached / "shards/Spielberg.npz", resize_fn=resize)
            for expected, actual in zip(before, after):
                np.testing.assert_array_equal(actual, expected)

    def test_cache_is_bit_exact_for_training_and_preserves_holdout(self):
        with TemporaryDirectory() as temporary:
            raw, cached = Path(temporary) / "raw", Path(temporary) / "cached"
            manifest = fixture(raw)
            # Nonconstant pixels, consecutive motion and context exercise the
            # exact transform, feature masks and action normalization together.
            shard_path = raw / "shards/Spielberg.npz"
            with np.load(shard_path) as shard:
                arrays = dict(shard)
            arrays["frames"] = np.random.default_rng(41).integers(0, 256, (2, 240, 320, 3), dtype=np.uint8)
            arrays["actions"] = np.array([[-0.1, 3.2], [0.2, 5.6]], dtype=np.float32)
            arrays["contexts"] = np.asarray([json.dumps({"car_state": {"damage_fraction": 0.2},
                "opponents": [{"valid": True, "longitudinal_m": 4, "lateral_m": -0.5}]})] * 2)
            np.savez_compressed(shard_path, **arrays)
            manifest["shards"][0]["sha256"] = digest(shard_path)
            (raw / "manifest.json").write_text(json.dumps(manifest))
            with contextlib.redirect_stdout(io.StringIO()):
                report = prepare(raw, cached)
            original, _ = dataset_split(raw, "Spa")
            derived, provenance = dataset_split(cached, "Spa")
            self.assertTrue(report["labels_and_splits_preserved"])
            self.assertEqual(provenance["split"]["test"], ["Zandvoort.npz"])
            for group in original:
                before, after = load_shard(original[group][0]), load_shard(derived[group][0])
                for expected, actual in zip(before, after):
                    np.testing.assert_array_equal(actual, expected)
            manifest = json.loads((cached / "manifest.json").read_text())
            self.assertEqual(manifest["preprocessing"]["source_manifest_sha256"], digest(raw / "manifest.json"))
            with np.load(derived["train"][0]) as shard:
                self.assertEqual(shard["frames"].shape, (2, 60, 80, 3))

    def test_cache_does_not_overwrite_existing_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root / "raw")
            (root / "existing").mkdir()
            with self.assertRaises(FileExistsError):
                prepare(root / "raw", root / "existing")
            with self.assertRaisesRegex(ValueError, "outside"):
                prepare(root / "raw", root / "raw/cache")


if __name__ == "__main__":
    unittest.main()
