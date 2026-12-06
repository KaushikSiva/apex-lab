"""Camera geometry and speed planning for the official solo time trial."""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simulation.grand_prix.policy import Action, Observation


_DISTANCES = np.arange(1.0, 10.25, 0.25)
_LATERAL = np.linspace(-7.0, 7.0, 561)
_HALF_WIDTH = 1.1
_MAX_SPEED = 6.8
_LATERAL_ACCEL = 4.2
_BRAKING = 3.4
_REACTION_S = 0.25


@lru_cache(maxsize=4)
def _ground_pixels(height: int, width: int, hfov_deg=100, pitch_deg=8, camera_height=0.20,
                   camera_forward=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    focal = width / (2 * math.tan(math.radians(hfov_deg / 2)))
    pitch = math.radians(pitch_deg)
    distance = _DISTANCES - camera_forward
    depth = distance * math.cos(pitch) + camera_height * math.sin(pitch)
    rows = height / 2 + focal * (camera_height * math.cos(pitch) - distance * math.sin(pitch)) / depth
    cols = width / 2 - focal * _LATERAL[None, :] / depth[:, None]
    visible = (cols >= 0) & (cols < width) & (rows[:, None] >= 0) & (rows[:, None] < height)
    return np.clip(rows.astype(int), 0, height - 1), np.clip(cols.astype(int), 0, width - 1), visible


def _centerline(frame: np.ndarray, calibration=()) -> tuple[np.ndarray, np.ndarray]:
    rows, cols, visible = _ground_pixels(*frame.shape[:2], *calibration)
    samples = frame[rows[:, None], cols].astype(np.int16)
    red, green, blue = samples.transpose(2, 0, 1)
    road = visible & (np.abs(red - green) <= 23) & (np.abs(blue - green) <= 26)
    road &= (green >= 14) & (green <= 245)

    # Find all segment boundaries at once. Per-row NumPy calls dominated
    # the planner's CPU time despite these arrays containing only 561 values.
    row_ids, edge_ids = np.nonzero(np.diff(road, axis=1, prepend=False, append=False))
    edges_by_row = [[] for _ in _DISTANCES]
    for row, edge in zip(row_ids.tolist(), edge_ids.tolist()):
        edges_by_row[row].append(edge)
    firsts = _LATERAL[np.argmax(visible, axis=1)].tolist()
    lasts = _LATERAL[len(_LATERAL) - 1 - np.argmax(visible[:, ::-1], axis=1)].tolist()
    lateral = _LATERAL.tolist()
    centers = []
    previous = 0.0
    previous_width = 2 * _HALF_WIDTH
    for edges, first, last in zip(edges_by_row, firsts, lasts):
        intervals = []
        for start, end in zip(edges[::2], edges[1::2]):
            if intervals and start - intervals[-1][1] <= 5:
                intervals[-1][1] = end
            else:
                intervals.append([start, end])
        candidates = []
        for start, end in intervals:
            low, high = lateral[start], lateral[end - 1]
            width = high - low
            if width < 0.35:
                continue
            gap = max(low - previous, previous - high)
            if gap <= 0.4:
                candidates.append((gap + 0.15 * abs((low + high) / 2 - previous), low, high, width))
        if not candidates:
            break
        full_width = [c for c in candidates if c[3] >= 0.7 * previous_width]
        _, low, high, width = min(full_width or candidates, key=lambda c: c[0])
        if low == first and high == last:
            minimum_center = high - _HALF_WIDTH
            maximum_center = low + _HALF_WIDTH
            center = (min(max(previous, minimum_center), maximum_center)
                      if minimum_center <= maximum_center else previous)
        elif low == first:
            center = high - _HALF_WIDTH
        elif high == last:
            center = low + _HALF_WIDTH
        elif width > 1.35 * previous_width:
            center = min(max(previous, low + previous_width / 2), high - previous_width / 2)
        else:
            center = (low + high) / 2
            previous_width = 0.8 * previous_width + 0.2 * width
        if centers and abs(center - previous) > 0.65:
            break
        centers.append(center)
        previous = center
    return _DISTANCES[:len(centers)], np.asarray(centers)


def _target_speed(x: np.ndarray, y: np.ndarray, current_speed: float, *,
                  max_speed=_MAX_SPEED, lateral_accel=_LATERAL_ACCEL, braking=_BRAKING,
                  reaction_s=_REACTION_S, brake_margin=.6) -> float:
    # Curvature from triples of projected centers spaced one metre apart.
    dx = np.diff(x[::4])
    dy = np.diff(y[::4])
    lengths = np.hypot(dx, dy)
    headings = np.arctan2(dy, dx)
    curvature = np.abs(np.diff(headings)) / ((lengths[:-1] + lengths[1:]) / 2)
    limits = np.sqrt(lateral_accel / np.maximum(curvature, 1e-4))
    distance = np.r_[x[::4][1:-1], x[-1]]
    limits = np.r_[limits, 1.6 if x[-1] < _DISTANCES[-1] else max_speed]
    available = np.maximum(0.0, distance - max(0.0, current_speed) * reaction_s - brake_margin)
    return float(min(max_speed, np.min(np.sqrt(limits**2 + 2 * braking * available))))


def plan(frame, current_speed, calibration=(), *, min_distance=2.5,
         max_speed=_MAX_SPEED, lateral_accel=_LATERAL_ACCEL, braking=_BRAKING,
         reaction_s=_REACTION_S, brake_margin=.6,
         lookahead_base=.9, lookahead_gain=.16, lookahead_max=1.75):
    """Pure NumPy controls and visibility gate, without simulator imports."""
    x, y = _centerline(frame, calibration)
    if not len(x):
        return 0.0, 0.0, False
    lookahead = np.clip(lookahead_base + lookahead_gain * current_speed, 1.0, lookahead_max)
    forward = min(lookahead, x[-1])
    lateral = float(np.interp(forward, x, y))
    curvature = 2 * lateral / (forward**2 + lateral**2)
    steer = float(np.clip(math.atan(0.33 * curvature), -0.4, 0.4))
    local_limit = math.sqrt(lateral_accel / max(abs(curvature), 1e-4))
    speed = min(local_limit, _target_speed(x, y, current_speed, max_speed=max_speed,
        lateral_accel=lateral_accel, braking=braking, reaction_s=reaction_s, brake_margin=brake_margin))
    return steer, speed, bool(x[-1] >= min_distance)


class Driver:
    camera_calibration = ()

    def drive(self, observation: Observation) -> Action:
        from simulation.grand_prix.policy import Action
        steer, speed, _ = plan(observation.frame, observation.speed_mps, self.camera_calibration)
        return Action(steer, speed)


drive = Driver().drive
