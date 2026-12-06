"""Export, temporal state, training stages and offline deployment contracts."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from apex.features import CONTEXT_SIZE, context
from apex.policy import Drive
from apex.resnet_model import DrivingNet, save, training_stage
from apex.resnet_numpy import CHECKPOINT, VISION_FEATURES, NumpyPolicy, image_pair
from apex.resnet_train import Config, run
from apex.runtime import load_runtime
from apex.smoke import make_dataset


class ResNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(23)
        cls.model = DrivingNet(pretrained=False).eval()
        cls.directory = TemporaryDirectory()
        cls.checkpoint = save(cls.model, cls.directory.name)
        cls.frames = np.random.default_rng(25).integers(0, 256, (4, 240, 320, 3), dtype=np.uint8)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def expected(self, image, features):
        with torch.inference_mode():
            x = torch.from_numpy(image.transpose(2, 0, 1)[None].copy()).float() / 255
            return self.model(x, torch.from_numpy(features[None])).numpy()[0]

    def test_export_matches_torch_for_missing_contiguous_and_gapped_history(self):
        runtime = NumpyPolicy(self.directory.name)
        sequence = [(0, None), (1, 0), (2, 3), (3, None)]
        for current, previous in sequence:
            with self.subTest(current=current, previous=previous):
                image = image_pair(self.frames[current], None if previous is None else self.frames[previous])
                features = context(5, history=previous is not None, wear=0.3,
                    car_state={"damage_fraction": 0.2},
                    opponents=[{"valid": True, "lateral_m": -1, "closing_speed_mps": 2}])
                np.testing.assert_allclose(runtime.predict(image, features), self.expected(image, features),
                                           atol=3e-6, rtol=3e-5)
        self.assertLess(self.checkpoint.stat().st_size, 25 * 1024**2)

    def test_temporal_cache_only_reuses_matching_previous_frame(self):
        runtime = NumpyPolicy(self.directory.name)
        with patch.object(runtime.encoder, "encode", wraps=runtime.encoder.encode) as encode:
            for current, previous, calls in ((0, None, 1), (1, 0, 1), (2, 0, 2), (3, None, 1)):
                before = encode.call_count
                runtime.predict(image_pair(self.frames[current], None if previous is None else self.frames[previous]),
                                context(4, history=previous is not None))
                self.assertEqual(encode.call_count - before, calls)

    def test_missing_history_masks_motion_and_single_frame_export(self):
        image = image_pair(self.frames[1], self.frames[0])
        runtime = NumpyPolicy(self.directory.name)
        runtime.predict(image, context(4, history=False))
        np.testing.assert_array_equal(runtime.head_features[VISION_FEATURES:2 * VISION_FEATURES], 0)
        with TemporaryDirectory() as directory:
            save(self.model, directory, temporal=False)
            runtime = NumpyPolicy(directory)
            with patch.object(runtime.encoder, "encode", wraps=runtime.encoder.encode) as encode:
                runtime.predict(image, context(4, history=True))
                self.assertEqual(encode.call_count, 1)
            np.testing.assert_array_equal(runtime.head_features[VISION_FEATURES:2 * VISION_FEATURES], 0)

    def test_single_frame_training_matches_masked_temporal_training(self):
        image = image_pair(self.frames[1], self.frames[0])
        features = context(4, history=False)
        expected = self.expected(image, features)
        self.model.temporal = False
        try:
            np.testing.assert_allclose(self.expected(image, features), expected, atol=3e-6, rtol=3e-5)
        finally:
            self.model.temporal = True

    def test_ensemble_matches_independent_torch_predictions_across_history_gaps(self):
        from race_tools.ensemble_weights import combine
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save(self.model, root / "static", temporal=False)
            combine(root / "static", self.directory.name, root / "ensemble", .25)
            runtime = NumpyPolicy(root / "ensemble")
            self.assertTrue(runtime.temporal)
            for current, previous in ((0, None), (1, 0), (2, 0), (3, None)):
                image = image_pair(self.frames[current], None if previous is None else self.frames[previous])
                features = context(4, history=previous is not None)
                temporal_expected = self.expected(image, features)
                self.model.temporal = False
                try:
                    static_expected = self.expected(image, context(4, history=False))
                finally:
                    self.model.temporal = True
                np.testing.assert_allclose(runtime.predict(image, features),
                    .75 * static_expected + .25 * temporal_expected, atol=3e-6, rtol=3e-5)
                self.assertEqual(bool(features[12]), previous is not None)
            self.assertLess((root / "ensemble" / CHECKPOINT).stat().st_size, 25 * 1024**2)

    def test_ensemble_rejects_invalid_weights_and_nested_members(self):
        from race_tools.ensemble_weights import combine
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for fraction in (0, 1, -1, np.nan):
                with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                    combine(self.directory.name, self.directory.name, root / "bad", fraction)
            combine(self.directory.name, self.directory.name, root / "ensemble", .25)
            with self.assertRaisesRegex(ValueError, "nested"):
                combine(root / "ensemble", self.directory.name, root / "nested", .25)
            with np.load(self.checkpoint) as source:
                arrays = {key:source[key].copy() for key in source.files}
            arrays["ensemble_fraction"] = np.float32(.25)
            (root / "missing").mkdir()
            np.savez_compressed(root / "missing" / CHECKPOINT, **arrays)
            with self.assertRaisesRegex(ValueError, "Missing ensemble"):
                NumpyPolicy(root / "missing")

    def test_geometry_blend_preserves_feasible_speed_and_yields_to_nearby_traffic(self):
        driver = Drive()
        driver.load(self.directory.name)
        driver.model.geometry_steer_fraction = 0.75
        obs = SimpleNamespace(frame=self.frames[0], speed_mps=4, opponents=[])
        with patch.object(driver.model, "predict", return_value=np.array([0., .5])), \
             patch("participants.cv_planner.plan", return_value=(.02, 6.8, True)):
            steer, speed, _, _ = driver.controls(obs)
            self.assertAlmostEqual(steer, .015)
            self.assertEqual(speed, 4)
            obs.opponents = [{"valid": True, "longitudinal_m": 3, "lateral_m": 1}]
            self.assertEqual(driver.controls(obs)[0], 0)
            obs.opponents[0]["longitudinal_m"] = -3
            self.assertAlmostEqual(driver.controls(obs)[0], .015)
            driver.model.geometry_speed_fraction = 1
            obs.situation = {"grip_fraction": .64}
            self.assertAlmostEqual(driver.controls(obs)[1], 6.8 * .8)
            obs.opponents[0]["longitudinal_m"] = 3
            self.assertEqual(driver.controls(obs)[1], 4)
        with patch.object(driver.model, "predict", return_value=np.array([0., .5])), \
             patch("participants.cv_planner.plan", return_value=(.2, 6.8, False)):
            self.assertEqual(driver.controls(obs)[0], 0)

    def test_full_planner_skips_network_but_falls_back_when_road_is_unavailable(self):
        driver = Drive()
        driver.load(self.directory.name)
        driver.model.geometry_steer_fraction = driver.model.geometry_speed_fraction = 1
        driver.model.speed_cap = 5
        obs = SimpleNamespace(frame=self.frames[0], speed_mps=4, opponents=[])
        with patch.object(driver.model, "predict", side_effect=AssertionError("Unnecessary neural inference")), \
             patch("participants.cv_planner.plan", return_value=(.2, 6.8, True)):
            self.assertEqual(driver.controls(obs)[:2], (.2, 5))
        with patch.object(driver.model, "predict", return_value=np.array([.1, .5])), \
             patch("participants.cv_planner.plan", return_value=(0, 0, False)):
            self.assertAlmostEqual(driver.controls(obs)[0], .04)
            self.assertEqual(driver.controls(obs)[1], 4)

    def test_context_reaches_head_and_pit_strategy_survives_model_switch(self):
        driver = Drive()
        driver.load(self.directory.name)
        driver.choose_starting_tyre({"total_laps": 10})
        # Route damage to steering and opponent lateral distance to speed.
        weights = driver.model.weights
        for name in weights:
            if name.startswith("head."):
                weights[name].fill(0)
        offset = 2 * VISION_FEATURES
        weights["head.0.weight"][offset + 14, 0] = 1
        weights["head.0.weight"][offset + 20, 1] = 1
        weights["head.2.weight"][0, 0] = 1
        weights["head.2.weight"][1, 1] = 1
        obs = SimpleNamespace(frame=self.frames[0], speed_mps=5,
            car_state={"damage_fraction": 0.1}, opponents=[{"valid": True, "lateral_m": 15}],
            situation={"lap": 8, "total_laps": 10, "pit_window_open": True, "pit_status": "none",
                       "tyre_compound": "medium", "compounds_used": ["medium"]})
        steer, speed, pit, compound = driver.controls(obs)
        self.assertAlmostEqual(steer, 0.04)
        self.assertAlmostEqual(speed, 4)
        self.assertTrue(pit)
        self.assertNotEqual(compound, "medium")

    def test_bad_checkpoint_and_ambiguous_weights_rejected(self):
        with np.load(self.checkpoint) as archive:
            original = dict(archive)
        for field, value in (("speed_cap", np.float32(np.nan)), ("format", np.array("wrong")),
                             ("head.0.bias", np.full(64, np.inf, np.float32))):
            with self.subTest(field=field), TemporaryDirectory() as directory:
                np.savez(Path(directory) / CHECKPOINT, **{**original, field: value})
                with self.assertRaises(ValueError):
                    NumpyPolicy(directory)
        with TemporaryDirectory() as directory:
            for name in ("apex.weights.npz", CHECKPOINT):
                (Path(directory) / name).touch()
            with self.assertRaisesRegex(ValueError, "exactly one"):
                load_runtime(directory)

    def test_direct_single_frame_matches_camera_pair_without_history_cache(self):
        with TemporaryDirectory() as directory:
            save(self.model, directory, temporal=False)
            runtime = NumpyPolicy(directory)
            self.assertTrue(runtime.accepts_single_frame)
            for frame in (self.frames[0], np.zeros((120,160,3), np.uint8),
                          np.full((240,320,3), 123, np.uint8)):
                features = context(4)
                paired = runtime.predict(image_pair(frame, None, False), features).copy()
                np.testing.assert_allclose(runtime.predict(frame, features), paired, atol=3e-6, rtol=3e-5)
                self.assertIsNone(runtime.last_frame)

    def test_refinement_restore_and_export_preserve_static_predictions(self):
        from apex.refine import restore, export
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save(self.model, root/'original', temporal=False)
            restored, metadata = restore(root/'original')
            export(restored, metadata, root/'restored')
            first, second = NumpyPolicy(root/'original'), NumpyPolicy(root/'restored')
            for frame in self.frames[:2]:
                np.testing.assert_allclose(first.predict(frame, context(4)),
                                           second.predict(frame, context(4)), atol=3e-6, rtol=3e-5)

    def test_training_stages_freeze_early_layers_and_batchnorm(self):
        model = DrivingNet(pretrained=False)
        for finetune in (False, True):
            groups = training_stage(model, finetune=finetune)
            names = {name for name, p in model.named_parameters() if p.requires_grad}
            self.assertTrue(all(name.startswith("head.") or (finetune and name.startswith("layer2."))
                                for name in names))
            self.assertEqual(any(name.startswith("layer2.") for name in names), finetune)
            self.assertEqual(len(groups), 2 if finetune else 1)
            self.assertFalse(any(m.training for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)))
        before = model.layer2[0].conv1.weight.detach().clone()
        early = model.conv1.weight.detach().clone()
        running = model.layer2[0].bn1.running_mean.clone()
        optimizer = torch.optim.AdamW(groups)
        x = torch.rand(2, 6, 64, 96)
        features = torch.zeros(2, CONTEXT_SIZE)
        loss = model(x, features).square().mean()
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.layer2[0].conv1.weight))
        self.assertTrue(torch.equal(early, model.conv1.weight))
        self.assertTrue(torch.equal(running, model.layer2[0].bn1.running_mean))

    def test_runtime_does_not_import_torch_or_use_network(self):
        script = """
import sys
class NoTrainingImports:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('torch', 'torchvision'):
            raise AssertionError('Training dependency imported: ' + fullname)
sys.meta_path.insert(0, NoTrainingImports())
def audit(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise AssertionError('Runtime attempted network access')
sys.addaudithook(audit)
import numpy as np
from apex.policy import Drive
driver = Drive()
driver.load(sys.argv[1])
action = driver.controls({'frame': np.zeros((240, 320, 3), np.uint8), 'speed_mps': 4})
assert np.isfinite(action[:2]).all()
"""
        result = subprocess.run([sys.executable, "-c", script, self.directory.name],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_starter_encoder_refactor_preserves_original_head(self):
        from participants.pretrained_policy import _Inference
        runtime = NumpyPolicy(self.directory.name)
        rng = np.random.default_rng(99)
        weights = dict(runtime.weights)
        weights["head.0.weight"] = rng.normal(0, 0.01, (VISION_FEATURES + 1, 64)).astype(np.float32)
        encoder = _Inference()
        frame = self.frames[0]
        encoded = encoder.encode(frame, weights).copy()
        features = np.r_[encoded, np.float32(0.5)]
        expected = np.maximum(features @ weights["head.0.weight"] + weights["head.0.bias"], 0)
        expected = expected @ weights["head.2.weight"] + weights["head.2.bias"]
        np.testing.assert_allclose(encoder.predict(frame, 4, weights), expected, atol=1e-6)

    def test_training_pipeline_exports_best_epoch_and_rejects_tiny_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            make_dataset(root / "data", samples=4)
            with contextlib.redirect_stdout(io.StringIO()):
                report = run(root / "data", root / "training", validation_track="ToyValidation", device="cpu",
                    config=Config(warmup_epochs=1, finetune_epochs=1, batch_size=4, pretrained=False), smoke=True)
            self.assertEqual([row["stage"] for row in report["epochs"]], ["head-warmup", "finetune-layer2"])
            self.assertTrue((root / "training/weights" / CHECKPOINT).is_file())
            self.assertFalse(report["race_validated"])
            self.assertFalse(report["official_test_evaluated"])
            manifest_path = root / "data/manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["preprocessing"] = {"architecture": "tiny", "image_shape": [60, 80, 3]}
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "resnet cache"):
                run(root / "data", root / "invalid", device="cpu", smoke=True)
            self.assertFalse((root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
