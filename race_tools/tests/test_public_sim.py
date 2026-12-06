"""Public-camera practice evidence must never masquerade as official race validation."""

import contextlib
import copy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from race_tools.public_sim import assess, compare, summarize, validate_plan


def plan(root):
    return {"source": str(root / "source"), "python": "/fake/practice/python", "entry_point": "driver:Drive",
        "candidates": [{"name": name, "weights": str(root / name)} for name in ("old", "new")],
        "tracks": ["Spielberg"], "seeds": [7001, 7002], "cutoff_s": 120, "wall_timeout_s": 180}


def row(name, seed, seconds=75):
    return {"candidate": name, "track": "Spielberg", "seed": seed,
        "result": {"track": "Spielberg", "valid": True, "reason": "completed", "laps": 1,
                   "lap_time_s": seconds, "track_limit_excursions": 0},
        "frame_shapes": [[120, 160, 3]],
        "latency": {"completed_actions": 1500, "errors": 0, "p99_ms": 2, "max_ms": 3, "over_50ms": 0}}


class PublicSimTests(unittest.TestCase):
    def test_all_cases_required_and_camera_scope_is_explicit(self):
        p = plan(Path("/fake"))
        rows = [row(name, seed, 70 if name == "new" else 75) for name in ("old", "new") for seed in p["seeds"]]
        report = summarize(rows, p)
        self.assertEqual(report["candidate"], "new")
        self.assertFalse(report["competition_camera_validated"])
        self.assertFalse(report["official_submission_validated"])
        self.assertEqual(report["scope"], "public_cpu_camera_practice_only")
        self.assertEqual(summarize(rows[:-1], p)["candidate"], "old")
        rows[-1]["result"].update(valid=False, reason="track_limits", track_limit_excursions=1)
        self.assertEqual(summarize(rows, p)["candidate"], "old")

    def test_invalid_deadlines_laps_and_camera_are_rejected(self):
        original = row("old", 7001)
        for field, value in (("max_ms", 50), ("over_50ms", 1), ("errors", 1), ("max_ms", float("nan"))):
            modified = copy.deepcopy(original)
            modified["latency"][field] = value
            self.assertIn("practice_policy_latency", assess(modified))
        for values in ({"laps": 0}, {"reason": "cutoff"}, {"valid": False}, {"lap_time_s": -1}, {"track": "Spa"}):
            modified = copy.deepcopy(original)
            modified["result"].update(values)
            self.assertTrue(assess(modified))
        original["frame_shapes"] = [[240, 320, 3]]
        self.assertIn("unexpected_practice_camera", assess(original))

    def test_duplicates_and_bad_plans_rejected(self):
        p = plan(Path("/fake"))
        with self.assertRaises(ValueError):
            summarize([row("old", 7001), row("old", 7001)], p)
        for changes in ({"tracks": []}, {"seeds": [1, 1]}, {"cutoff_s": float("inf")}, {"candidates": []}):
            with self.assertRaises(ValueError):
                validate_plan({**p, **changes})

    def fixture(self, root):
        p = plan(root)
        (root / "source").mkdir()
        (root / "source/driver.py").write_text("Drive = object\n")
        for name in ("old", "new"):
            (root / name).mkdir()
            (root / name / "weights.npz").write_bytes(name.encode())
        return p

    def test_comparison_uses_separate_interpreter_and_rotates_order(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            p = self.fixture(root)
            calls = []
            def job(request, directory, **kwargs):
                self.assertEqual(kwargs["python_executable"], "/fake/practice/python")
                calls.append((request["candidate"], request["seed"]))
                return row(request["candidate"], request["seed"], 70 if request["candidate"] == "new" else 75)
            with patch("apex.rsi_jobs.run_job", side_effect=job), contextlib.redirect_stdout(io.StringIO()):
                report = compare(p, root / "results")
            self.assertEqual(calls, [("old", 7001), ("new", 7001), ("new", 7002), ("old", 7002)])
            self.assertEqual(report["candidate"], "new")
            self.assertEqual(report, json.loads((root / "results/comparison.json").read_text()))

    def test_timeout_preserves_failed_case_and_cannot_select_partial_candidate(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            p = self.fixture(root)
            def job(request, directory, **kwargs):
                if request["candidate"] == "new" and request["seed"] == 7002:
                    raise TimeoutError("test job limit")
                return row(request["candidate"], request["seed"], 60 if request["candidate"] == "new" else 75)
            with patch("apex.rsi_jobs.run_job", side_effect=job), contextlib.redirect_stdout(io.StringIO()):
                report = compare(p, root / "results")
            self.assertEqual(report["candidate"], "old")
            self.assertEqual(report["candidates"]["new"]["completed_runs"], 2)
            self.assertIn("practice_runner_error", report["candidates"]["new"]["failures"][0]["reasons"])

    def test_input_changes_invalidate_current_case_and_halt(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            p = self.fixture(root)
            def job(request, directory, **kwargs):
                (root / "source/driver.py").write_text("Drive = dict\n")
                return row(request["candidate"], request["seed"])
            with patch("apex.rsi_jobs.run_job", side_effect=job), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "Inputs changed"):
                    compare(p, root / "results")
            report = json.loads((root / "results/comparison.json").read_text())
            self.assertIsNone(report["candidate"])
            self.assertIn("Inputs changed", report["runs"][0]["error"])


if __name__ == "__main__":
    unittest.main()
