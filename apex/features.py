"""Shared training/inference transforms; no simulator or ML framework imports."""
from collections.abc import Mapping

import numpy as np

HEIGHT, WIDTH = 60, 80
RADAR = (("range_m", 30), ("longitudinal_m", 30), ("lateral_m", 30),
         ("side", 1), ("track_gap_m", 30), ("closing_speed_mps", 8),
         ("track_closing_speed_mps", 8), ("relative_heading_rad", np.pi),
         ("length_m", 1), ("width_m", 1))
CONTEXT_SIZE = 17 + 4 * 11
_RADAR_SCALES = np.asarray([scale for _, scale in RADAR], dtype=np.float32)
MIRROR_INDICES = [17 + slot * 11 + field for slot in range(4) for field in (3, 4, 8)]


def get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def resize(frame):
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected an H×W×3 uint8 RGB camera frame")
    h, w, _ = frame.shape
    if not h or not w:
        raise ValueError("Empty camera frame")
    if (h, w) == (HEIGHT, WIDTH):
        return frame
    if h % HEIGHT == 0 and w % WIDTH == 0:
        return frame.reshape(HEIGHT, h // HEIGHT, WIDTH, w // WIDTH, 3).mean((1, 3)).astype(np.uint8)
    # Legacy/preflight shapes: deterministic nearest-neighbour resize.
    return frame[(np.arange(HEIGHT) * h // HEIGHT)[:, None], np.arange(WIDTH) * w // WIDTH]


def context(speed, *, wear=None, situation=None, car_state=None, opponents=(), history=False):
    def gap(name):
        value = get(situation, name)
        return 1.0 if value is None else np.clip(value / 20, -1, 1)
    wear = get(car_state, "tyre_wear", 0) if wear is None else wear
    base = [speed / 8, situation is not None, wear or 0,
            get(situation, "grip_fraction", 1),
            get(situation, "lap", 0) / max(1, get(situation, "total_laps", 1)),
            get(situation, "position", 0) / 12, gap("gap_ahead_m"), gap("gap_behind_m"),
            get(situation, "pit_window_open", False), get(situation, "pit_requested", False),
            get(situation, "mandatory_stop_served", False), get(situation, "pit_status") == "approach",
            history, car_state is not None, get(car_state, "damage_fraction", 0),
            get(car_state, "tyre_wear", wear or 0), min(get(car_state, "track_limit_strikes", 0) / 10, 1)]
    radar = np.zeros((4, 11), dtype=np.float32)
    for row, reading in zip(radar, opponents or ()):
        if get(reading, "valid", False):
            row[0] = 1
            np.divide(np.asarray([get(reading, key, 0) for key, _ in RADAR], dtype=np.float32),
                      _RADAR_SCALES, out=row[1:])
            np.clip(row[1:], -1, 1, out=row[1:])
    result = np.concatenate((np.asarray(base, dtype=np.float32), radar.ravel()))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite observation context")
    return result


def image_pair(frame, previous, temporal=True):
    current = resize(frame)
    prior = resize(previous) if temporal and previous is not None else current
    return np.concatenate((current, prior), axis=2)
