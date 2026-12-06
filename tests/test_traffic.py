from types import SimpleNamespace
import unittest

import numpy as np

from apex.policy import Drive
from apex.traffic import protect_traffic


def obs(x=None, y=0., speed=8., grip=1., **radar):
    readings = [] if x is None else [dict(valid=True, longitudinal_m=x, lateral_m=y, **radar)]
    return SimpleNamespace(speed_mps=speed, situation=dict(grip_fraction=grip), opponents=readings)


class TrafficTests(unittest.TestCase):
    def test_clear_road_and_cars_behind_keep_straight_speed(self):
        for observation in (obs(), obs(-2), obs(8, 2), obs(20)):
            self.assertEqual(protect_traffic(observation, 0., 8.), (0., 8.))

    def test_front_clearance_and_grip_reduce_speed(self):
        speeds = [protect_traffic(obs(d), 0, 8)[1] for d in (1, 3, 5, 8, 15)]
        self.assertEqual(speeds, sorted(speeds))
        self.assertEqual(speeds[0], 0.)
        self.assertLess(protect_traffic(obs(7, grip=.5), 0, 8)[1],
                        protect_traffic(obs(7), 0, 8)[1])

    def test_numpy_scalars_and_invalid_slots(self):
        self.assertEqual(protect_traffic(obs(np.float32(1), speed=np.float32(8)), 0, 8)[1], 0)
        self.assertEqual(protect_traffic(obs(float('nan')), 0, 8), (0., 8.))
        ignored = obs(1)
        ignored.opponents[0]['valid'] = False
        self.assertEqual(protect_traffic(ignored, 0, 8), (0., 8.))

    def test_side_by_side_brakes_without_cancelling_road_following_turn(self):
        for side in (-1, 1):
            steer, speed = protect_traffic(obs(0, .5*side), .2*side, 8)
            self.assertEqual(steer, .2*side)
            self.assertEqual(speed, 0)
            self.assertEqual(protect_traffic(obs(0, .5*side), -.1*side, 8)[0], -.1*side)

    def test_side_yield_remains_in_curved_lane_in_bicycle_model(self):
        import math
        for side in (-1, 1):
            steer = .15 * side
            radius = .33 / math.tan(steer)
            x = y = yaw = 0.
            speed = 4.
            for _ in range(200):
                commanded_steer, target = protect_traffic(obs(0, .5*side, speed=speed), steer, 4.)
                speed = max(target, speed - 4.5 * .01)
                x += speed * math.cos(yaw) * .01
                y += speed * math.sin(yaw) * .01
                yaw += speed / .33 * math.tan(commanded_steer) * .01
                self.assertLess(abs(math.hypot(x, y-radius) - abs(radius)), .1)
            self.assertEqual(speed, 0.)

    def test_turn_path_detects_offset_car(self):
        self.assertEqual(protect_traffic(obs(3, 1.2), 0, 8)[1], 8)
        self.assertLess(protect_traffic(obs(3, 1.2), .15, 8)[1], 8)

    def test_reported_dimensions_and_heading_expand_clearance(self):
        normal = protect_traffic(obs(5), 0, 8)[1]
        large = protect_traffic(obs(5, length_m=2), 0, 8)[1]
        crosswise = protect_traffic(obs(3, 1, length_m=2, relative_heading_rad=np.pi/2), 0, 8)[1]
        self.assertLess(large, normal)
        self.assertLess(crosswise, 8)

    def test_stationary_lead_car_keeps_positive_bumper_clearance(self):
        for grip in (1., .6):
            gap, speed = 16., 8.
            for _ in range(400):
                target = protect_traffic(obs(gap, speed=speed, grip=grip), 0, 8)[1]
                speed += max(-4.5*grip*.05, min(4.5*.05, target-speed))
                gap -= speed*.05
                self.assertGreater(gap-.58, .2)
            self.assertLess(speed, .01)

    def test_both_policy_paths_apply_guard(self):
        driver = Drive()
        driver.model = SimpleNamespace(geometry_steer_fraction=1, geometry_speed_fraction=1,
            speed_cap=8, temporal=False, predict=lambda *_: np.array([0., 1.]))
        driver.geometry_plan = lambda *_: (0., 8., True)
        driver.image_pair = lambda *_: None
        observation = obs(.1)
        observation.frame = np.zeros((2,2,3), np.uint8)
        self.assertEqual(driver.controls(observation)[1], 0.)
        observation.opponents[0]['longitudinal_m'] = 3.
        self.assertLess(driver.controls(observation)[1], 8.)


if __name__ == '__main__':
    unittest.main()
