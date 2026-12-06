import contextlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from race_tools.benchmark import run


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    """Exercise the adapter against a fake API, not the private race simulator."""

    async def exercise(self, *, fail_fast=False, mutate=False):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, scoring = root / "source", root / "scoring"
            source.mkdir()
            (source / "driver.py").write_text("Drive = object\n")
            (scoring / "simulation/grand_prix").mkdir(parents=True)
            (scoring / "simulation/grand_prix/time_trial.py").touch()
            candidates = []
            for name in ("baseline", "fast"):
                weights = root / name
                weights.mkdir()
                (weights / "model.npz").write_bytes(name.encode())
                candidates.append({"name": name, "weights": str(weights)})
            plan = {"source": str(source), "scoring": str(scoring), "entry_point": "driver:Drive",
                    "candidates": candidates, "tracks": ["Spielberg"], "seeds": [7001, 7002],
                    "deadline_ms": 50}
            order = []

            class Worker:
                async def act(self, observation, timeout_s):
                    return SimpleNamespace(steering_rad=0, target_speed_mps=4)

            def local_worker(entry_point, weights, *, cwd, source_only):
                self.assertEqual(entry_point, "driver:Drive")
                self.assertTrue(source_only)
                self.assertEqual(cwd, source)
                return Worker()

            async def phase(factory, config, phase_name, name):
                self.assertEqual(phase_name, "official")
                order.append((name, config.seed))
                worker = factory()
                await worker.act(None, timeout_s=1)
                if mutate:
                    (source / "driver.py").write_text("Drive = dict\n")
                if fail_fast and name == "fast":
                    raise RuntimeError("deliberate fake simulator failure")
                result = {"status": "classified", "termination_reason": "completed_two_laps",
                          "valid_laps": 2, "best_lap_s": 40 if name == "fast" else 50}
                return SimpleNamespace(to_dict=lambda: result)

            modules = {name: ModuleType(name) for name in (
                "simulation", "simulation.grand_prix", "simulation.grand_prix.client",
                "simulation.grand_prix.time_trial")}
            modules["simulation.grand_prix.client"].local_worker = local_worker
            api = modules["simulation.grand_prix.time_trial"]
            api.TimeTrialConfig = SimpleNamespace(grand_prix=lambda **kwargs: SimpleNamespace(**kwargs))
            api.run_phase_with_factory = phase
            output = root / "results"
            old_path = sys.path.copy()
            try:
                with patch.dict(sys.modules, modules), patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
                    if mutate:
                        with self.assertRaisesRegex(RuntimeError, "changed during evaluation"):
                            await run(plan, output)
                        report = json.loads((output / "comparison.json").read_text())
                        self.assertIsNone(report["candidate"])
                        self.assertIn("Inputs changed", report["runs"][0]["error"])
                        return
                    report = await run(plan, output)
            finally:
                sys.path[:] = old_path
            self.assertEqual(report, json.loads((output / "comparison.json").read_text()))
            self.assertEqual(len(report["runs"]), 4)
            self.assertEqual(order, [("baseline", 7001), ("fast", 7001), ("fast", 7002), ("baseline", 7002)])
            self.assertEqual(report["candidate"], "baseline" if fail_fast else "fast")
            self.assertTrue((output / "provenance.json").is_file())

    async def test_matrix_results_persist_and_order_rotates(self):
        await self.exercise()

    async def test_runner_failure_is_recorded_and_other_candidates_continue(self):
        await self.exercise(fail_fast=True)

    async def test_mutating_inputs_invalidates_run(self):
        await self.exercise(mutate=True)


if __name__ == "__main__":
    unittest.main()
