import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from race_tools.launch import execute, plan
from race_tools.tests.test_dataset import fixture


def arguments(root):
    return SimpleNamespace(archive=None, dataset=root / "dataset", sha256=None,
        output=root / "run", device="cuda", epochs=5, batch_size=128,
        validation_track="Spa", no_cache=False)


class LaunchTests(unittest.TestCase):
    def test_plan_needs_no_gpu_or_data_and_does_not_create_output(self):
        with TemporaryDirectory() as temporary:
            args = arguments(Path(temporary))
            result = plan(args)
            self.assertEqual(result["config"]["epochs"], 5)
            self.assertFalse(result["will_submit"])
            self.assertFalse(args.output.exists())

    def test_missing_gpu_fails_before_creating_workspace(self):
        with TemporaryDirectory() as temporary:
            args = arguments(Path(temporary))
            with patch("race_tools.launch.check_device", side_effect=RuntimeError("GPU unavailable")):
                with self.assertRaisesRegex(RuntimeError, "GPU unavailable"):
                    execute(args)
            self.assertFalse(args.output.exists())

    def test_training_failure_preserves_stage_and_diagnostic(self):
        with TemporaryDirectory() as temporary:
            args = arguments(Path(temporary))
            fixture(args.dataset)
            with (patch("race_tools.launch.check_device", return_value={"device": "fake-test-device"}),
                  patch("apex.train.run", side_effect=RuntimeError("out of memory")),
                  contextlib.redirect_stdout(io.StringIO())):
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    execute(args)
            status = json.loads((args.output / "status.json").read_text())
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["phase"], "train")
            self.assertFalse(status["checkpoint_exists"])
            self.assertTrue((args.output / "training-cache/manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
