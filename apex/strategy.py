"""Observable-state pit scheduling; evaluate in official practice before racing."""
from .features import get
from participants.tyre_strategy import (COMPOUNDS, DEFAULT_COMPOUND_SPECS,
                                        _stint_score, choose_pit_compound)


class PitStrategy:
    def __init__(self):
        self.length = 400.0
        self.pit_lap = None
        self.pit_end = None
        self.mandatory = True
        self.require_two = True
        self.available = COMPOUNDS
        self.stop_served = False
        self.two_satisfied = False
        self.used_compounds = set()

    def choose_starting_tyre(self, info):
        self.stop_served = False
        self.two_satisfied = False
        self.used_compounds = set()
        self.length = float(info.get("track_length_m", 400))
        laps = int(info.get("total_laps", 10))
        self.mandatory = bool(info.get("mandatory_pit", True))
        self.require_two = bool(info.get("mandatory_two_compounds", True))
        self.available = tuple(info.get("available_compounds") or COMPOUNDS)
        specs = info.get("compounds") or DEFAULT_COMPOUND_SPECS
        start = max(1, int(info.get("pit_window_start_lap", 2)))
        self.pit_end = min(laps - 1, int(info.get("pit_window_end_lap", laps - 1)))
        deg = float(info.get("track_degradation", 1))
        candidates = []
        for first in self.available:
            for second in self.available:
                if self.require_two and first == second:
                    continue
                for lap in range(start, self.pit_end + 1):
                    score = (_stint_score(first, lap, self.length, deg, laps, specs)
                             + _stint_score(second, laps - lap, self.length, deg, laps, specs))
                    candidates.append((score, first, lap))
        if not candidates:
            self.pit_lap = None
            return "medium" if "medium" in self.available else self.available[0]
        _, compound, self.pit_lap = max(candidates, key=lambda row: row[0])
        return compound

    def decide(self, observation):
        s = get(observation, "situation")
        if s is None:
            return False, None
        current = get(s, "tyre_compound", "medium")
        self.used_compounds.update(get(s, "compounds_used", ()) or ())
        self.used_compounds.add(current)
        self.stop_served |= bool(get(s, "mandatory_stop_served", False))
        self.two_satisfied |= (bool(get(s, "two_compound_satisfied", False))
                               or len(self.used_compounds) >= 2)
        if not get(s, "pit_window_open", False) or get(s, "pit_requested", False):
            return False, None
        if get(s, "pit_status", "none") in ("approach", "entry", "service", "exit", "in_pit"):
            return False, None
        lap, laps = get(s, "lap", 0), get(s, "total_laps", 10)
        # The fitted compound is observed even when optional history is empty.
        used = tuple(sorted(self.used_compounds))
        two_done = self.two_satisfied
        owed = ((self.mandatory and not self.stop_served)
                or (self.require_two and not two_done))
        wear = get(observation, "tyre_wear")
        if wear is None:
            wear = get(get(observation, "car_state"), "tyre_wear", 0) or 0
        cliff = DEFAULT_COMPOUND_SPECS[current]["cliff_wear"]
        planned = self.pit_lap if self.pit_lap is not None else max(2, laps // 2)
        last = self.pit_end if self.pit_end is not None else max(2, laps - 1)
        # Request before the last approach, and repeat until the runner acknowledges.
        due = owed and (lap >= min(planned, max(1, last - 1)) or wear >= cliff - 0.08)
        if not due:
            return False, None
        compound = choose_pit_compound(current_compound=current, compounds_used=used,
                                       remaining_laps=max(1, laps - lap),
                                       track_degradation=get(s, "track_degradation", 1),
                                       total_laps=laps, track_length_m=self.length,
                                       two_compound_satisfied=two_done or not self.require_two)
        if compound not in self.available:
            choices = [c for c in self.available if not self.require_two or two_done or c not in used]
            if not choices:
                return False, None
            compound = choices[0]
        return True, compound
