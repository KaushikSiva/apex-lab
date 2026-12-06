"""Bounded camera-controller settings shared by export and offline inference."""

import math

PARAMETERS = {
    "max_speed": (6.8, 1, 8),
    "lateral_accel": (4.2, 1, 10.25),
    "braking": (3.4, 1, 9.5),
    "reaction_s": (.25, .05, .5),
    "brake_margin": (.6, 0, 1.2),
    "lookahead_base": (.9, .5, 1.5),
    "lookahead_gain": (.16, .05, .4),
    "lookahead_max": (1.75, 1.25, 3),
}


def validate(values):
    if set(values) - set(PARAMETERS):
        raise ValueError("Unknown geometry parameter")
    result = {}
    for key, (default, low, high) in PARAMETERS.items():
        value = float(values.get(key, default))
        # NPZ metadata is float32; exact decimal boundaries can round slightly
        # outside their Python-float bounds when the checkpoint is reloaded.
        if math.isclose(value, low, rel_tol=1e-7, abs_tol=1e-9):
            value = low
        if math.isclose(value, high, rel_tol=1e-7, abs_tol=1e-9):
            value = high
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Geometry {key} must be in [{low}, {high}]")
        result[key] = value
    return result
