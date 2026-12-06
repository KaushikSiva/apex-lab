from types import SimpleNamespace
import unittest

from apex.routing import TrafficLatch


def observation(tick, present=False, phase="race"):
    return SimpleNamespace(tick=tick, phase=phase,
        opponents=[dict(valid=True, longitudinal_m=10., lateral_m=0.)] if present else [])


class RoutingTests(unittest.TestCase):
    def test_enters_immediately_and_requires_three_clear_frames_to_exit(self):
        latch = TrafficLatch()
        self.assertFalse(latch.update(observation(0)))
        self.assertTrue(latch.update(observation(1, True)))
        self.assertTrue(latch.update(observation(2)))
        self.assertTrue(latch.update(observation(3)))
        self.assertFalse(latch.update(observation(4)))

    def test_flicker_does_not_alternate_controllers(self):
        latch = TrafficLatch()
        self.assertTrue(all(latch.update(observation(tick, tick % 2 == 0)) for tick in range(20)))

    def test_new_stream_or_phase_does_not_inherit_traffic(self):
        for next_obs in (observation(0), observation(4), observation(2, phase="qualifying")):
            latch = TrafficLatch()
            latch.update(observation(1, True))
            self.assertFalse(latch.update(next_obs))

    def test_missing_tick_is_stateless(self):
        latch = TrafficLatch()
        self.assertTrue(latch.update(observation(None, True)))
        self.assertFalse(latch.update(observation(None)))


if __name__ == "__main__":
    unittest.main()
