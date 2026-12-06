"""Controller configuration and physical speed-planning invariants."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from apex.geometry_config import PARAMETERS, validate
from participants.cv_planner import _target_speed, _centerline, _DISTANCES, _LATERAL
from apex.policy import Drive


class GeometryTests(unittest.TestCase):
    def projected_road(self, strips):
        frame = np.zeros((len(_DISTANCES), len(_LATERAL), 3), dtype=np.uint8)
        for row, intervals in enumerate(strips):
            for low, high in intervals:
                frame[row, (_LATERAL >= low) & (_LATERAL <= high)] = 100
        rows = np.arange(len(_DISTANCES))
        cols = np.broadcast_to(np.arange(len(_LATERAL)), frame.shape[:2])
        with patch('participants.cv_planner._ground_pixels',
                   return_value=(rows, cols, np.ones(frame.shape[:2], dtype=bool))):
            return _centerline(frame)

    def test_joining_side_lane_does_not_pull_center_off_main_corridor(self):
        for direction in (-1, 1):
            joined = (-1.1, 3.1) if direction == 1 else (-3.1, 1.1)
            x, y = self.projected_road([[(-1.1, 1.1)]] * 8 + [[joined]] * (len(_DISTANCES)-8))
            self.assertEqual(len(x), len(_DISTANCES))
            self.assertLess(np.max(np.abs(y)), .1)

    def test_narrow_fork_does_not_win_over_reachable_full_width_branch(self):
        strips = [[(-1.1, 1.1)]] * 8 + [[(-.65, .05), (.25, 2.45)]] * (len(_DISTANCES)-8)
        x, y = self.projected_road(strips)
        # The main road needs more turning than can be projected continuously:
        # shorten visibility for braking instead of following the narrow lane.
        self.assertLess(len(x), len(_DISTANCES))
        self.assertLess(np.max(np.abs(y)), .1)

    def test_strikes_reduce_speed_on_both_control_paths(self):
        driver = Drive()
        driver.model = SimpleNamespace(geometry_steer_fraction=1, geometry_speed_fraction=1,
                                       speed_cap=8, temporal=False, predict=lambda *_: np.array([0., .75]))
        driver.geometry_plan = lambda *_: (0., 6., True)
        driver.image_pair = lambda *_: None
        obs = SimpleNamespace(frame=np.zeros((2,2,3), np.uint8), speed_mps=5,
                              car_state=SimpleNamespace(track_limit_strikes=4))
        self.assertAlmostEqual(driver.controls(obs)[1], 3.6)
        driver.model.geometry_steer_fraction = driver.model.geometry_speed_fraction = 0
        self.assertAlmostEqual(driver.controls(obs)[1], 3.6)

    def test_learned_corner_speed_is_limited_with_traffic_or_missing_road(self):
        driver = Drive()
        driver.model = SimpleNamespace(geometry_steer_fraction=1, geometry_speed_fraction=1,
            speed_cap=8, temporal=False, geometry_parameters=dict(lateral_accel=10.),
            predict=lambda *_: np.array([.5, 1.]))
        driver.geometry_plan = lambda *_: (0., 8., False)
        driver.image_pair = lambda *_: None
        for opponents in ([], [dict(valid=True, longitudinal_m=20., lateral_m=0.)]):
            for grip in (1., .6):
                obs = SimpleNamespace(frame=np.zeros((2,2,3), np.uint8), speed_mps=5.,
                    opponents=opponents, situation=dict(grip_fraction=grip))
                steer, speed, _, _ = driver.controls(obs)
                self.assertAlmostEqual(steer, .2)
                # A .2-radian steering angle has a turning radius near 1.63 m.
                # Sending 8 m/s would require about 39 m/s² lateral acceleration.
                self.assertLessEqual(speed * speed / 1.62794, 5.5001 * grip)
                self.assertGreater(speed, 2.)

    def test_checkpoint_pace_survives_loading_without_relaxing_learned_limit(self):
        parameters = validate(dict(max_speed=8., lateral_accel=10., braking=9.5,
                                   reaction_s=.05, brake_margin=0., lookahead_max=2.6))
        model = SimpleNamespace(geometry_parameters=parameters, temporal=False,
                                geometry_steer_fraction=1, geometry_speed_fraction=1,
                                predict=lambda *_: np.array([0., 1.]))
        driver = Drive()
        with patch('apex.policy.load_runtime', return_value=(model, lambda *_: None, 'test.npz')), \
             patch.object(driver, 'geometry_plan', return_value=(0., 8., True)):
            driver.load('staged')
        self.assertEqual(driver.model.geometry_parameters, parameters)
        for grip in (1., .6):
            obs = SimpleNamespace(situation=dict(grip_fraction=grip))
            speed = driver.corner_speed_limit(obs, .2)
            self.assertLessEqual(speed * speed / 1.62794, 5.5001 * grip)

    def test_learned_straight_speed_is_retained(self):
        driver = Drive()
        driver.model = SimpleNamespace(speed_cap=8, temporal=False,
            predict=lambda *_: np.array([0., 1.]))
        driver.image_pair = lambda *_: None
        obs = SimpleNamespace(frame=np.zeros((2,2,3), np.uint8), speed_mps=5.,
                              situation=dict(grip_fraction=.6))
        self.assertEqual(driver.controls(obs)[1], 8.)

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
