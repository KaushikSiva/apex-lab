import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from race_tools.benchmark import DeadlineWorker, assess, latency_summary, parse_candidates, summarize, tree_digest


def successful(name="baseline", track="Spielberg", seed=7001, lap=50.0):
    return {"candidate": name, "track": track, "seed": seed,
            "result": {"status": "classified", "termination_reason": "completed_two_laps",
                       "valid_laps": 2, "best_lap_s": lap, "collision": False},
            "latency": {"completed_actions": 100, "max_ms": 12, "timeouts": 0, "worker_errors": 0}}


class SelectionTests(unittest.TestCase):
    def test_fastest_partial_candidate_cannot_win(self):
        rows = [successful(seed=7001, lap=50), successful(seed=7002, lap=51),
                successful("fast", seed=7001, lap=40)]
        report = summarize(rows, ["baseline", "fast"], [("Spielberg", 7001), ("Spielberg", 7002)])
        self.assertEqual(report["candidate"], "baseline")
        self.assertFalse(report["candidates"]["fast"]["eligible"])
        self.assertEqual(report["candidates"]["fast"]["missing"], [{"track": "Spielberg", "seed": 7002}])

    def test_one_timeout_disqualifies_a_fast_driver(self):
        rows = [successful(), successful("fast", lap=30)]
        rows[1]["latency"]["timeouts"] = 1
        report = summarize(rows, ["baseline", "fast"], [("Spielberg", 7001)])
        self.assertEqual(report["candidate"], "baseline")
        self.assertIn("action_timeout", assess(rows[1]))

    def test_each_failed_run_reason_is_preserved(self):
        mutations = [("status", "dnf", "not_classified"), ("valid_laps", 1, "two_clean_laps_required"),
                     ("best_lap_s", float("nan"), "missing_valid_lap_time"),
                     ("collision", True, "collision")]
        for field, value, expected in mutations:
            with self.subTest(field=field):
                row = successful()
                row["result"][field] = value
                self.assertIn(expected, assess(row))
        row = successful()
        row["latency"]["max_ms"] = 51
        self.assertIn("action_deadline", assess(row))
        row["latency"] = {}
        self.assertIn("missing_action_latency", assess(row))

    def test_compare_relative_pace_across_same_cases(self):
        rows = [successful(lap=100), successful(track="Spa", lap=50),
                successful("new", lap=90), successful("new", track="Spa", lap=45)]
        report = summarize(rows, ["baseline", "new"], [("Spielberg", 7001), ("Spa", 7001)])
        self.assertEqual(report["candidate"], "new")
        self.assertAlmostEqual(report["candidates"]["baseline"]["mean_paired_lap_ratio"], 100 / 90)
        self.assertFalse(report["pit_stops_validated"])

    def test_duplicates_and_unknown_runs_fail_closed(self):
        row = successful()
        with self.assertRaises(ValueError):
            summarize([row, row], ["baseline"], [("Spielberg", 7001)])
        with self.assertRaises(ValueError):
            summarize([row], ["other"], [("Spielberg", 7001)])

    def test_candidate_paths_and_names(self):
        self.assertEqual(parse_candidates(["one=/tmp/a=b"])[0]["weights"], str(Path("/tmp/a=b").resolve()))
        for args in (["bad"], ["../escape=/tmp/w"], ["one=/a", "one=/b"]):
            with self.assertRaises(ValueError):
                parse_candidates(args)

    def test_source_digest_tracks_code_not_generated_artifacts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "driver.py").write_text("Drive = object\n")
            (root / "artifacts").mkdir()
            first = tree_digest(root, source=True)
            (root / "artifacts" / "result.py").write_text("generated")
            self.assertEqual(first, tree_digest(root, source=True))
            (root / "driver.py").write_text("Drive = dict\n")
            self.assertNotEqual(first, tree_digest(root, source=True))


class DeadlineTests(unittest.IsolatedAsyncioTestCase):
    async def test_round_trip_counts_serialization_and_wrapper_overhead(self):
        class Worker:
            async def act(self, observation, timeout_s):
                return "action"
        times = iter([0.0, 0.051])
        worker = DeadlineWorker(Worker(), clock=lambda: next(times))
        with self.assertRaises(TimeoutError):
            await worker.act(None, 1)
        self.assertEqual(worker.timeouts, 1)
        self.assertEqual(worker.latencies, [])

    async def test_cancels_worker_that_ignores_its_timeout(self):
        class Worker:
            async def act(self, observation, timeout_s):
                await asyncio.sleep(10)
        worker = DeadlineWorker(Worker())
        with self.assertRaises(TimeoutError):
            await worker.act(None, 0.001)
        self.assertEqual(latency_summary([worker])["timeouts"], 1)

    async def test_measures_success_and_preserves_other_worker_methods(self):
        class Worker:
            marker = "forwarded"
            async def act(self, observation, timeout_s):
                return "action"
        times = iter([1.0, 1.012])
        worker = DeadlineWorker(Worker(), clock=lambda: next(times))
        self.assertEqual(await worker.act(None, 0.05), "action")
        self.assertEqual(worker.marker, "forwarded")
        report = latency_summary([worker])
        self.assertAlmostEqual(report["max_ms"], 12)
        self.assertEqual(report["completed_actions"], 1)
        self.assertTrue(report["includes_serialization_ipc"])


if __name__ == "__main__":
    unittest.main()
