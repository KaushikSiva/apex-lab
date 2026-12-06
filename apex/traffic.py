"""Conservative radar limits applied after either driving policy.

This limits speed using clearance to a potential stationary obstacle, avoiding
dependence on closing-speed sign conventions or an unobserved lead-car brake.
It cannot guarantee avoidance when another car appears inside stopping range.
"""
import math
from numbers import Real

from .features import get


def _number(obj, name, default):
    value = get(obj, name, default)
    return float(value) if isinstance(value, Real) and math.isfinite(value) else default


def protect_traffic(observation, steering, target_speed):
    readings = get(observation, "opponents", ()) or ()
    current = max(0., _number(observation, "speed_mps", 0.))
    grip = min(1., max(.35, _number(get(observation, "situation"), "grip_fraction", 1.)))
    braking = 4.5 * grip
    # Same chassis scale as the public F1Tenth practice car. Opponent dimensions
    # are supplied by radar; zero-filled optional dimensions use this fallback.
    own_half_length, own_half_width = .29, .155
    for reading in readings:
        if not get(reading, "valid", False):
            continue
        x = _number(reading, "longitudinal_m", float("nan"))
        y = _number(reading, "lateral_m", float("nan"))
        if not math.isfinite(x) or not math.isfinite(y):
            continue
        length = max(.58, _number(reading, "length_m", .58))
        width = max(.31, _number(reading, "width_m", .31))
        heading = _number(reading, "relative_heading_rad", 0.)
        c, s = abs(math.cos(heading)), abs(math.sin(heading))
        half_length = (length * c + width * s) / 2
        half_width = (width * c + length * s) / 2
        overlap_length = own_half_length + half_length
        overlap_width = own_half_width + half_width
        if x < -overlap_length - .15:
            continue
        # Yield without steering blindly toward the opposite track edge.
        if abs(x) <= overlap_length + .5 and abs(y) <= overlap_width + .35:
            if steering * y > 0:
                steering = 0.
                target_speed = min(target_speed, .8 * current)
            if abs(y) < overlap_width + .1:
                target_speed = min(target_speed, .75 * current)
        if x < 0:
            continue
        forward = min(x, 4.)
        path_y = max(-1.5, min(1.5, .5 * math.tan(steering) / .33 * forward**2))
        corridor = overlap_width + .2
        if not min(0., path_y) - corridor <= y <= max(0., path_y) + corridor:
            continue
        # Reserve standstill clearance plus 200 ms of current-speed travel.
        available = max(0., x - overlap_length - .45 - .2 * current)
        limit = min(math.sqrt(2 * braking * available), available / .6)
        target_speed = min(target_speed, limit)
    return float(steering), max(0., float(target_speed))
