from itertools import combinations
from types import SimpleNamespace
import unittest

from apex.strategy import PitStrategy


def observation(**updates):
    situation = dict(lap=8, total_laps=10, pit_window_open=True, pit_requested=False,
                     pit_status="none", mandatory_stop_served=False, tyre_compound="soft",
                     compounds_used=(), two_compound_satisfied=False)
    situation.update(updates)
    return SimpleNamespace(situation=situation, tyre_wear=0.1)


class RaceStrategyContractTests(unittest.TestCase):
    def test_empty_compound_history_cannot_repeat_current_compound(self):
        for current in ("soft", "medium", "hard"):
            strategy = PitStrategy()
            strategy.length = 220
            request, next_compound = strategy.decide(observation(tyre_compound=current))
            self.assertTrue(request)
            self.assertNotEqual(next_compound, current)

    def test_mandatory_stop_requested_before_custom_window_closes(self):
        for laps, start, end in ((10, 2, 3), (10, 2, 9), (5, 1, 3)):
            strategy = PitStrategy()
            current = strategy.choose_starting_tyre(dict(total_laps=laps,
                pit_window_start_lap=start, pit_window_end_lap=end))
            request_laps = [lap for lap in range(start, end + 1)
                            if strategy.decide(observation(lap=lap, total_laps=laps,
                                tyre_compound=current, compounds_used=(current,)))[0]]
            self.assertTrue(request_laps)
            self.assertLessEqual(min(request_laps), max(start, end - 1))

    def test_availability_is_respected_for_start_and_change(self):
        for available in combinations(("soft", "medium", "hard"), 2):
            strategy = PitStrategy()
            current = strategy.choose_starting_tyre(dict(available_compounds=available))
            self.assertIn(current, available)
            request, compound = strategy.decide(observation(tyre_compound=current))
            self.assertTrue(request)
            self.assertIn(compound, available)
            self.assertNotEqual(compound, current)

    def test_no_mandatory_rules_means_no_forced_stop(self):
        strategy = PitStrategy()
        strategy.choose_starting_tyre(dict(mandatory_pit=False, mandatory_two_compounds=False))
        self.assertEqual(strategy.decide(observation()), (False, None))

    def test_stop_is_retried_until_acknowledged_then_suppressed(self):
        strategy = PitStrategy()
        obs = observation()
        self.assertTrue(strategy.decide(obs)[0])
        self.assertTrue(strategy.decide(obs)[0])
        obs.situation["pit_requested"] = True
        self.assertEqual(strategy.decide(obs), (False, None))
        obs.situation.update(pit_requested=False, mandatory_stop_served=True,
                             two_compound_satisfied=True, compounds_used=("soft", "medium"))
        self.assertEqual(strategy.decide(obs), (False, None))


if __name__ == "__main__":
    unittest.main()
