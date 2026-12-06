"""Promotion, feedback, resume, budget and proposer boundaries for autonomous research."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from apex.data import digest
from apex.rsi import IntegrityError, Loop, validate_settings
from apex.rsi_jobs import Stopped, run_job
from apex.rsi_search import (baseline, key, latency_rejections, propose, track_decision, validate_experiment)
from apex.rsi_worker import modal_proposal
from race_tools.tests.test_dataset import fixture


def settings(root, **changes):
    return {"data": str(root / "data"), "scoring": str(root / "scoring"), "mode": "offline",
        "device": "cpu", "validation_track": "Spa", "architectures": ["resnet", "tiny"],
        "tracks": ["Spielberg"], "seeds": [7001, 7002], "initial_epochs": 2, "max_epochs": 8,
        "max_trials": 3, "max_minutes": 2, "trial_minutes": 1, "patience": 6,
        "latency_steps": 10, "min_improvement": 0.005, "max_regression": 0.02,
        "proposer": "adaptive", "model_url": None, "model_name": None, "cache": False, "smoke": False,
        **changes}


def timings(p99=2, maximum=3, misses=0):
    return {mode: {"steps": 10, "p99_ms": p99, "max_ms": maximum, "over_50ms": misses}
            for mode in ("contiguous", "gapped")}


def comparison(plan, times=None, invalid=None):
    rows = []
    for candidate in plan["candidates"]:
        for track in plan["tracks"]:
            for seed in plan["seeds"]:
                name = candidate["name"]
                row = {"candidate": name, "track": track, "seed": seed,
                    "result": {"status": "classified", "termination_reason": "completed_two_laps",
                               "valid_laps": 2, "best_lap_s": (times or {}).get((name, seed), 50)},
                    "latency": {"completed_actions": 100, "max_ms": 5, "timeouts": 0, "worker_errors": 0}}
                if invalid == (name, seed):
                    row["result"]["valid_laps"] = 1
                rows.append(row)
    return {"plan": plan, "runs": rows}


class SearchTests(unittest.TestCase):
    def test_rejects_code_nonfinite_configs_and_excessive_budgets(self):
        s = settings(Path("/tmp/example"))
        base = baseline("resnet", s)
        for bad in ({**base, "command": "run"}, {**base, "architecture": []},
                    {**base, "config": {"head_lr": float("nan")}},
                    {**base, "config": {"pretrained": "yes"}},
                    {**base, "config": {"warmup_epochs": 5, "finetune_epochs": 20}},
                    {**base, "config": {"head_lr": True}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_experiment(bad, epoch_limit=8)
        for changes in ({"max_trials": 10000}, {"max_minutes": float("nan")},
                        {"mode": "track", "scoring": None}, {"smoke": True, "mode": "track"}):
            with self.assertRaises(ValueError):
                validate_settings({**s, **changes})

    def test_next_experiment_uses_incumbent_and_recent_track_failure(self):
        s = settings(Path("/tmp/example"), mode="track")
        a, b = baseline("resnet", s), baseline("tiny", s)
        state = {"trials": [{"id": "a", "experiment": a},
                            {"id": "b", "experiment": b, "rejection_reasons": ["two_clean_laps_required"]}],
                 "champion": "a", "best_offline": "b"}
        candidate, parent = propose(state, s)
        self.assertEqual(parent, "a")
        self.assertEqual(candidate["config"]["speed_cap"], 7.5)
        self.assertNotIn(key(candidate), {key(a), key(b)})
        state["trials"].append({"id": "c", "experiment": candidate, "rejection_reasons": ["gapped_latency_gate"]})
        candidate, _ = propose(state, s)
        self.assertFalse(candidate["config"]["temporal"])

    def test_offline_latency_gate_checks_both_history_paths(self):
        training = {"selection_score": 0.1, "latency": timings()}
        self.assertEqual(latency_rejections(training), [])
        training["latency"]["gapped"]["max_ms"] = 50
        self.assertEqual(latency_rejections(training), ["gapped_latency_gate"])
        training["selection_score"] = float("nan")
        self.assertIn("invalid_validation_score", latency_rejections(training))

    def test_track_promotion_requires_complete_paired_gain_without_large_regression(self):
        plan = {"candidates": [{"name": "old"}, {"name": "new"}], "tracks": ["Spielberg"], "seeds": [1, 2]}
        def decide(times=None, invalid=None):
            return track_decision(comparison(plan, times, invalid), "new", "old", min_improvement=0.005, max_regression=0.02)
        self.assertFalse(decide()[0])
        self.assertTrue(decide({("new", 1): 49, ("new", 2): 49})[0])
        # A very quick partial run can never promote a challenger.
        self.assertFalse(decide({("new", 1): 20, ("new", 2): 20}, ("new", 2))[0])
        promoted, reasons, _, _ = decide({("new", 1): 40, ("new", 2): 52})
        self.assertFalse(promoted)
        self.assertIn("per_case_lap_regression", reasons)
        report = comparison(plan)
        report["runs"].pop()
        self.assertFalse(track_decision(report, "new", "old", min_improvement=0, max_regression=0.02)[0])

    def test_model_api_proposal_is_validated_and_credentials_not_in_result(self):
        s = settings(Path("/tmp/example"), proposer="modal", model_url="https://model.invalid/v1", model_name="test")
        candidate = baseline("resnet", s)
        class Response(io.BytesIO):
            pass
        class Opener:
            def open(self, request, timeout):
                self.request = request
                return Response(json.dumps({"choices": [{"message": {"content": json.dumps(candidate)}}],
                                            "usage": {"total_tokens": 123}}).encode())
        opener = Opener()
        with (patch.dict(os.environ, MODAL_PROXY_TOKEN_ID="test-id", MODAL_PROXY_TOKEN_SECRET="test-secret"),
              patch("urllib.request.build_opener", return_value=opener)):
            result = modal_proposal({"settings": s, "evidence": {"trials": []}})
            self.assertEqual(result["experiment"], candidate)
            self.assertEqual(result["usage"]["total_tokens"], 123)
            self.assertNotIn("test-secret", json.dumps(result))
            candidate["command"] = "untrusted"
            with self.assertRaisesRegex(RuntimeError, "proposal failed"):
                modal_proposal({"settings": s, "evidence": {}})


class FakeLoop(Loop):
    """Deterministic fake jobs exercise decisions; no fake telemetry is presented as real."""
    def __init__(self, *args, stop_trial=None, failed_trial=None, stop_evaluation=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []
        self.stop_trial = stop_trial
        self.failed_trial = failed_trial
        self.stop_evaluation = stop_evaluation

    def job(self, request, *, seconds=None):
        self.calls.append(request)
        action = request["action"]
        if action == "preflight":
            return {"hardware": {"device": "fake"}, "data": {"manifest": digest(Path(request["data"]) / "manifest.json")}}
        if action == "propose":
            raise RuntimeError("Fake unavailable API")
        if action == "practice_probe":
            return {"package": "fake-test-only", "camera_backend": "public_cpu"}
        if action == "public_practice":
            return {"plan": request["plan"], "scope": "public_cpu_camera_practice_only",
                    "candidates": {"fake": {"eligible": False, "reason": "collision"}}}
        if action == "cache":
            from apex.rsi_worker import execute
            return execute(request)
        if action == "train":
            index = len(self.state["trials"])
            if index == self.stop_trial:
                raise Stopped("test interruption")
            if index == self.failed_trial:
                raise RuntimeError("fake out of memory")
            path = Path(request["output"]) / "weights"
            path.mkdir(parents=True)
            name = "apex.weights.npz"
            (path / name).write_bytes(f"FAKE-TEST-ONLY-{index}".encode())
            return {"selection_score": [0.3, 0.5, 0.1, 0.2][(index - 1) % 4], "latency": timings(),
                "weights": str(path), "checkpoint": name, "weights_sha256": digest(path / name)}
        if action == "evaluate":
            if self.stop_evaluation:
                raise Stopped("test evaluation interruption")
            plan = request["plan"]
            times = {(row["name"], seed): 50 - int(row["name"][1:5]) for row in plan["candidates"] for seed in plan["seeds"]}
            return comparison(plan, times)
        raise AssertionError(action)


class LoopTests(unittest.TestCase):
    def make(self, root):
        fixture(root / "data")
        (root / "scoring/simulation/grand_prix").mkdir(parents=True)
        (root / "scoring/simulation/grand_prix/time_trial.py").touch()

    def run_quiet(self, loop):
        with contextlib.redirect_stdout(io.StringIO()):
            return loop.run()

    def test_feedback_loop_promotes_best_offline_and_never_claims_track_champion(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            loop = FakeLoop(root / "run", settings(root))
            state = self.run_quiet(loop)
            self.assertEqual(state["status"], "trial_limit")
            self.assertEqual(state["best_offline"], "r0003-resnet")
            self.assertEqual(state["trials"][2]["parent"], "r0001-resnet")
            self.assertIsNone(state["champion"])
            self.assertFalse((root / "run/champion.json").exists())
            pointer = json.loads((root / "run/best-offline.json").read_text())
            self.assertEqual(pointer["evidence"], "offline_validation_only")
            self.assertFalse(pointer["official_submission_validated"])

    def test_resume_preserves_completed_trials_and_retries_interruption(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            state = self.run_quiet(FakeLoop(root / "run", settings(root), stop_trial=2))
            self.assertEqual(state["status"], "stopped")
            self.assertEqual(state["trials"][1]["status"], "interrupted")
            resumed = FakeLoop(root / "run", resume=True)
            state = self.run_quiet(resumed)
            self.assertEqual(len([r for r in resumed.calls if r["action"] == "train"]), 2)
            self.assertEqual(state["trials"][0]["attempts"], 1)
            self.assertEqual(state["trials"][1]["attempts"], 2)
            self.assertEqual(state["best_offline"], "r0003-resnet")

    def test_failed_trial_does_not_destroy_previous_best_and_search_continues(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            state = self.run_quiet(FakeLoop(root / "run", settings(root), failed_trial=2))
            self.assertEqual(state["trials"][1]["status"], "failed")
            self.assertEqual(state["trials"][2]["parent"], "r0001-resnet")
            self.assertEqual(state["trials"][2]["experiment"]["config"]["batch_size"], 32)
            self.assertEqual(state["best_offline"], "r0003-resnet")
            self.assertTrue(Path(state["trials"][0]["training"]["weights"]).is_dir())

    def test_track_mode_compares_incumbent_on_same_cases_and_preserves_offline_ranking(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            loop = FakeLoop(root / "run", settings(root, mode="track", max_trials=2))
            state = self.run_quiet(loop)
            self.assertEqual(state["champion"], "r0002-tiny")
            self.assertEqual(state["best_offline"], "r0001-resnet")
            plans = [r["plan"] for r in loop.calls if r["action"] == "evaluate"]
            self.assertEqual([r["name"] for r in plans[1]["candidates"]], ["r0001-resnet", "r0002-tiny"])
            self.assertEqual(plans[0]["seeds"], plans[1]["seeds"])
            self.assertTrue((root / "run/champion.json").exists())

    def test_official_test_circuit_is_never_used_for_search(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            loop = FakeLoop(root / "run", settings(root, mode="track", tracks=["Zandvoort"]))
            with self.assertRaisesRegex(ValueError, "official test"):
                self.run_quiet(loop)
            self.assertFalse(loop.calls)

    def test_interrupted_evaluation_reuses_completed_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            state = self.run_quiet(FakeLoop(root / "run", settings(root, mode="track", max_trials=1), stop_evaluation=True))
            self.assertEqual(state["trials"][0]["status"], "interrupted")
            resumed = FakeLoop(root / "run", resume=True)
            state = self.run_quiet(resumed)
            self.assertFalse(any(request["action"] == "train" for request in resumed.calls))
            self.assertEqual(state["champion"], "r0001-resnet")

    def test_changed_dataset_prevents_resume_before_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            self.run_quiet(FakeLoop(root / "run", settings(root, max_trials=1)))
            path = root / "data/manifest.json"
            path.write_text(path.read_text() + "\n")
            resumed = FakeLoop(root / "run", resume=True, max_trials=3)
            with self.assertRaisesRegex(RuntimeError, "Dataset provenance changed"):
                self.run_quiet(resumed)
            self.assertFalse(any(request["action"] == "train" for request in resumed.calls))

    def test_each_architecture_gets_its_exact_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            state = self.run_quiet(FakeLoop(root / "run", settings(root, cache=True, max_trials=2)))
            for architecture, shape in (("resnet", [64, 96, 3]), ("tiny", [60, 80, 3])):
                path = Path(state["caches"][architecture]["path"]) / "manifest.json"
                manifest = json.loads(path.read_text())
                self.assertEqual(manifest["preprocessing"]["image_shape"], shape)
                self.assertEqual(manifest["preprocessing"]["architecture"], architecture)

    def test_integrity_failure_halts_before_any_candidate_promotion(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            loop = FakeLoop(root / "run", settings(root))
            with patch.object(loop, "verify_artifacts", side_effect=IntegrityError("Source changed")):
                with self.assertRaises(IntegrityError):
                    self.run_quiet(loop)
            state = json.loads((root / "run/state.json").read_text())
            self.assertEqual(len(state["trials"]), 1)
            self.assertIsNone(state["best_offline"])

    def test_public_camera_diagnostics_cannot_change_offline_or_official_champions(self):
        for mode in ("offline", "track"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                root = Path(directory)
                self.make(root)
                state = self.run_quiet(FakeLoop(root / "run", settings(root, mode=mode,
                    max_trials=1, practice_python="/fake/python", practice_cutoff=120)))
                evidence = state["trials"][0]["public_practice"]
                self.assertFalse(evidence["used_for_promotion"])
                self.assertFalse(evidence["competition_camera_validated"])
                self.assertEqual(state["best_offline"], "r0001-resnet")
                self.assertEqual(state["champion"], "r0001-resnet" if mode == "track" else None)

    def test_public_simulator_provenance_change_prevents_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            self.run_quiet(FakeLoop(root / "run", settings(root, max_trials=1, practice_python="/fake/python")))
            path = root / "run/state.json"
            state = json.loads(path.read_text())
            state["practice_simulator"]["camera_backend"] = "changed"
            path.write_text(json.dumps(state))
            with self.assertRaisesRegex(IntegrityError, "simulator changed"):
                self.run_quiet(FakeLoop(root / "run", resume=True))

    def test_corrupted_weights_or_snapshot_prevent_resume(self):
        for kind in ("weights", "source"):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                root = Path(directory)
                self.make(root)
                state = self.run_quiet(FakeLoop(root / "run", settings(root, max_trials=1)))
                if kind == "weights":
                    path = Path(state["trials"][0]["training"]["weights"]) / "apex.weights.npz"
                else:
                    path = root / "run/source/driver.py"
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    self.run_quiet(FakeLoop(root / "run", resume=True))

    def test_stop_and_cumulative_time_budget_survive_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            self.run_quiet(FakeLoop(root / "run", settings(root, max_trials=1)))
            (root / "run/STOP").touch()
            resumed = FakeLoop(root / "run", resume=True, max_trials=3)
            self.assertEqual(self.run_quiet(resumed)["status"], "stopped")
            self.assertFalse(resumed.calls)
            (root / "run/STOP").unlink()
            state_path = root / "run/state.json"
            state = json.loads(state_path.read_text())
            state["used_seconds"] = 121
            state_path.write_text(json.dumps(state))
            resumed = FakeLoop(root / "run", resume=True)
            self.assertEqual(self.run_quiet(resumed)["status"], "budget_exhausted")
            self.assertFalse(resumed.calls)

    def test_modal_failure_uses_adaptive_fallback_and_records_reason(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make(root)
            state = self.run_quiet(FakeLoop(root / "run", settings(root, proposer="modal",
                model_url="https://model.invalid/v1", model_name="test")))
            self.assertIn("fallback_reason", state["trials"][2]["proposal"])
            self.assertEqual(state["trials"][2]["proposal"]["provider"], "adaptive")


class ProcessTests(unittest.TestCase):
    def test_time_limit_and_stop_terminate_worker_process(self):
        for stopped in (False, True):
            with self.subTest(stopped=stopped), TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "source"
                (source / "apex").mkdir(parents=True)
                (source / "apex/__init__.py").touch()
                (source / "apex/rsi_worker.py").write_text("import time\nprint('started', flush=True)\ntime.sleep(60)\n")
                stop = root / "STOP"
                if stopped:
                    stop.touch()
                real_popen, processes = subprocess.Popen, []
                def start(*args, **kwargs):
                    process = real_popen(*args, **kwargs)
                    processes.append(process)
                    return process
                with patch("apex.rsi_jobs.subprocess.Popen", side_effect=start):
                    with self.assertRaises(Stopped if stopped else TimeoutError):
                        run_job({"action": "test"}, root / "job", source=source, timeout=0.25, stop_file=stop)
                self.assertIsNotNone(processes[0].poll())
                self.assertTrue((root / "job/request.json").exists())


if __name__ == "__main__":
    unittest.main()
