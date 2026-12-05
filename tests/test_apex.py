import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from apex.data import dataset_split, history_indices, load_shard
from apex.features import CONTEXT_SIZE, MIRROR_INDICES, context, image_pair
from apex.model import NumpyPolicy, make_model, save
from apex.policy import Drive
from apex.propose import validate_plan
from apex.research import summarize
from apex.smoke import make_dataset
from apex.strategy import PitStrategy
from apex.train import tensors


class ModelTests(unittest.TestCase):
    def test_numpy_matches_torch(self):
        import torch
        torch.manual_seed(7)
        rng = np.random.default_rng(6)
        model = make_model().eval()
        frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        image = image_pair(frame, frame[:, ::-1])
        features = context(6, history=True)
        with TemporaryDirectory() as directory:
            save(model, directory)
            numpy_output = NumpyPolicy(directory).predict(image, features)
            with torch.inference_mode():
                torch_output = model(torch.from_numpy(image.transpose(2, 0, 1)[None].copy()).float() / 255,
                                     torch.from_numpy(features[None])).numpy()[0]
            np.testing.assert_allclose(numpy_output, torch_output, atol=2e-6, rtol=2e-5)
            driver = Drive()
            driver.load(directory)
            steering, speed, pit, _ = driver.controls(SimpleNamespace(frame=frame, speed_mps=5))
            self.assertTrue(-0.4 <= steering <= 0.4 and 0 <= speed <= 8 and not pit)

    def test_corrupt_weights_rejected(self):
        with TemporaryDirectory() as directory:
            save(make_model(), directory)
            path = Path(directory) / "apex.weights.npz"
            with np.load(path) as archive:
                values = dict(archive)
            values["fc.bias"][0] = np.nan
            np.savez(path, **values)
            with self.assertRaisesRegex(ValueError, "tensor"):
                NumpyPolicy(directory)

    def test_mirror_updates_radar_and_steering(self):
        class AlwaysMirror:
            def random(self, n): return np.zeros(n)
            def uniform(self, a, b, shape): return np.ones(shape)
        images = np.zeros((1, 60, 80, 6), dtype=np.uint8)
        images[:, :, 0] = 255
        features = np.ones((1, CONTEXT_SIZE), dtype=np.float32)
        target = np.array([[0.2, 0.8]], np.float32)
        x, c, y, _ = tensors((images, features, target, np.ones(1)), "cpu", rng=AlwaysMirror(), augment=True)
        np.testing.assert_allclose(y.numpy(), [[-0.2, 0.8]])
        np.testing.assert_equal(c.numpy()[0, MIRROR_INDICES], -1)
        self.assertEqual(x[0, 0, 0, -1], 1)
        self.assertEqual(c[0, 0], 1)

    def test_missing_history_duplicates_current(self):
        frame = np.full((64, 96, 3), 127, np.uint8)
        image = image_pair(frame, None)
        np.testing.assert_array_equal(image[:, :, :3], image[:, :, 3:])


class DataTests(unittest.TestCase):
    def test_temporal_pairs_require_adjacent_ticks_same_episode(self):
        np.testing.assert_equal(history_indices(np.array([-1, -1, 1, 1, 1, 2, 2]),
                                               np.array([0, 1, 0, 1, 3, 4, 5])),
                                [0, 1, 2, 2, 4, 5, 5])

    def test_split_integrity_and_test_isolation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            make_dataset(root, samples=4)
            groups, _ = dataset_split(root, "ToyValidation", smoke=True)
            self.assertEqual([p.stem for p in groups["train"]], ["ToyTrain"])
            self.assertEqual([p.stem for p in groups["test"]], ["ToyTest"])
            images, features, targets, indices, _ = load_shard(groups["train"][0])
            self.assertEqual(images.shape, (4, 60, 80, 3))
            self.assertEqual(features.shape, (4, CONTEXT_SIZE))
            np.testing.assert_array_equal(indices, np.arange(4))
            with self.assertRaises(ValueError):
                dataset_split(root, "ToyTest", smoke=True)
            with groups["train"][0].open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                dataset_split(root, "ToyValidation", smoke=True)

    def test_rejects_cross_split_track_leakage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            make_dataset(root, samples=2)
            path = root / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["shards"][2]["map"] = "ToyTrain"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "whole training circuit"):
                dataset_split(root, "ToyValidation", smoke=True)


class StrategyTests(unittest.TestCase):
    def observation(self, **changes):
        values = dict(lap=8, total_laps=10, pit_window_open=True, pit_requested=False,
                      pit_status="none", mandatory_stop_served=False, tyre_compound="medium",
                      compounds_used=["medium"], two_compound_satisfied=False)
        values.update(changes)
        return SimpleNamespace(situation=values, tyre_wear=0.2)

    def test_owed_stop_changes_compound(self):
        pit, compound = PitStrategy().decide(self.observation())
        self.assertTrue(pit)
        self.assertNotEqual(compound, "medium")

    def test_no_repeat_during_pit_or_after_requirements_met(self):
        strategy = PitStrategy()
        for fields in ({"pit_requested": True}, {"pit_window_open": False}, {"pit_status": "approach"},
                       {"mandatory_stop_served": True, "two_compound_satisfied": True}):
            self.assertEqual(strategy.decide(self.observation(**fields)), (False, None))

    def test_custom_early_window(self):
        strategy = PitStrategy()
        strategy.choose_starting_tyre(dict(total_laps=10, pit_window_start_lap=2, pit_window_end_lap=3))
        self.assertTrue(strategy.decide(self.observation(lap=2))[0])

    def test_solo_without_situation(self):
        self.assertEqual(PitStrategy().decide(SimpleNamespace()), (False, None))


class ResearchTests(unittest.TestCase):
    def test_rejects_unbounded_or_executable_proposals(self):
        for config in ({"epochs": 100000}, {"seed": 2.5}, {"temporal": "yes"}, {"command": "run this"}):
            with self.assertRaises((ValueError, TypeError)):
                validate_plan({"experiments": [{"name": "trial", "hypothesis": "Test recovery", "config": config}]})

    def test_slow_or_failed_candidate_cannot_win(self):
        rows = [{"name": "fast", "status": "completed", "selection_score": 0.2,
                 "latency": {"p99_ms": 4, "over_50ms": 0}},
                {"name": "slow", "status": "completed", "selection_score": 0.01,
                 "latency": {"p99_ms": 40, "over_50ms": 1}},
                {"name": "failed", "status": "failed"}]
        self.assertEqual(summarize(rows)["candidate"], "fast")
        self.assertIsNone(summarize(rows[1:])["candidate"])


if __name__ == "__main__":
    unittest.main()
