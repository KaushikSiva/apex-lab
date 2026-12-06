"""Debounce loss of traffic detection without delaying hazard entry."""
from .features import get


class TrafficLatch:
    def __init__(self, clear_ticks=3):
        self.clear_ticks = clear_ticks
        self.reset()

    def reset(self):
        self.last_tick = None
        self.phase = None
        self.remaining = 0

    def update(self, observation):
        detected = any(get(r, "valid", False) and .2 < get(r, "longitudinal_m", 0) <= 25
                       and abs(get(r, "lateral_m", 0)) <= 3.5
                       for r in (get(observation, "opponents", ()) or ()))
        tick, phase = get(observation, "tick"), get(observation, "phase")
        if not isinstance(tick, int) or tick < 0:
            self.reset()
            return detected
        if self.last_tick is None or tick != self.last_tick + 1 or phase != self.phase:
            self.remaining = 0
        self.last_tick, self.phase = tick, phase
        if detected:
            self.remaining = self.clear_ticks
            return True
        if self.remaining:
            self.remaining -= 1
            return self.remaining > 0
        return False
