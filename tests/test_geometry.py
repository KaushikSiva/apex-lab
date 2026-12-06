"""Controller configuration and physical speed-planning invariants."""

import unittest
import numpy as np

from apex.geometry_config import PARAMETERS, validate
from participants.cv_planner import _target_speed


class GeometryTests(unittest.TestCase):
    def test_legacy_defaults_and_invalid_parameters(self):
        values = validate({"max_speed": 8, "lateral_accel": 8, "braking": 8})
        self.assertEqual(values["reaction_s"], .25)
        self.assertEqual(values["brake_margin"], .6)
        self.assertEqual(values["lookahead_max"], 1.75)
        for bad in ({"reaction_s": np.nan}, {"reaction_s": -.1}, {"lookahead_max": np.inf},
                    {"max_speed": 9}, {"braking": 10}, {"lateral_accel": 11}, {"unrecognized": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(bad)

    def test_less_braking_margin_never_reduces_target_and_respects_cap(self):
        x = np.arange(1., 10.25, .25)
        y = .025 * x ** 2
        for current_speed in (0, 3, 6, 8):
            conservative = _target_speed(x, y, current_speed, max_speed=8, lateral_accel=8,
                                         braking=8, reaction_s=.25, brake_margin=.6)
            later = _target_speed(x, y, current_speed, max_speed=8, lateral_accel=8,
                                  braking=8, reaction_s=.1, brake_margin=.3)
            self.assertGreaterEqual(later, conservative)
            self.assertTrue(0 < later <= 8)

    def test_parameter_boundaries_survive_float32_export(self):
        for name, (_, low, high) in PARAMETERS.items():
            for boundary in (low, high):
                with self.subTest(name=name, boundary=boundary):
                    self.assertAlmostEqual(validate({name: np.float32(boundary)})[name], boundary)


if __name__ == "__main__":
    unittest.main()
