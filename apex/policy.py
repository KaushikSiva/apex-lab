"""Official ABI adapter. All model files are loaded locally, once."""
from pathlib import Path
import math
import numpy as np

from .features import context, get
from .runtime import load_runtime
from .strategy import PitStrategy
from .traffic import protect_traffic
from .routing import TrafficLatch


class Drive:
    def __init__(self):
        self.model = None
        self.strategy = PitStrategy()
        self.traffic_latch = TrafficLatch()

    def load(self, weights_dir):
        if weights_dir is None:
            raise FileNotFoundError("Stage one Apex checkpoint in the supplied weights directory")
        self.model, self.image_pair, self.checkpoint = load_runtime(Path(weights_dir))
        # Keep straight-line pace while adding margin after GP4's invalid laps.
        parameters = dict(getattr(self.model, "geometry_parameters", {}))
        parameters["lateral_accel"] = min(parameters.get("lateral_accel", 4.2), 5.5)
        parameters["braking"] = min(parameters.get("braking", 3.4), 6.0)
        parameters["reaction_s"] = max(parameters.get("reaction_s", .25), .25)
        parameters["brake_margin"] = max(parameters.get("brake_margin", .6), .5)
        self.model.geometry_parameters = parameters
        self.strategy = PitStrategy()
        self.traffic_latch.reset()
        # Warm the inference path before control begins.
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.model.predict(self.image_pair(frame, None, self.model.temporal), context(0))
        if getattr(self.model, "geometry_steer_fraction", 0) or getattr(self.model, "geometry_speed_fraction", 0):
            # Cover both competition and public-practice resolutions before the
            # first timed control call, including geometry imports and lookup grids.
            for height, width in ((240, 320), (120, 160)):
                self.geometry_plan(np.full((height, width, 3), 128, dtype=np.uint8), 4)

    def geometry_plan(self, frame, speed):
        from participants.cv_planner import plan
        return plan(frame, speed, min_distance=getattr(self.model, "geometry_min_distance", 2.5),
                    **getattr(self.model, "geometry_parameters", {}))

    def choose_starting_tyre(self, race_info):
        self.traffic_latch.reset()
        return self.strategy.choose_starting_tyre(race_info)

    @staticmethod
    def strike_speed_factor(observation):
        strikes = get(get(observation, "car_state"), "track_limit_strikes", 0) or 0
        return max(0.6, 1.0 - 0.1 * max(0, strikes))

    def corner_speed_limit(self, observation, steering):
        # The learned head predicts speed independently of steering. Apply the
        # same lateral-acceleration budget as the geometric planner, including
        # observed grip, before sending those controls to the vehicle.
        grip = float(get(get(observation, "situation"), "grip_fraction", 1))
        if not math.isfinite(grip):
            raise ValueError("Nonfinite grip fraction")
        grip = min(1., max(.35, grip))
        lateral_accel = min(5.5, getattr(self.model, "geometry_parameters", {}).get("lateral_accel", 5.5))
        curvature = abs(math.tan(steering)) / .33
        return math.sqrt(lateral_accel * grip / max(curvature, 1e-4))

    def controls(self, observation):
        if self.model is None:
            raise RuntimeError("Drive.load(weights_dir) must run before drive")
        fraction = getattr(self.model, "geometry_steer_fraction", 0)
        speed_fraction = getattr(self.model, "geometry_speed_fraction", 0)
        strike_factor = self.strike_speed_factor(observation)
        ahead = self.traffic_latch.update(observation)
        geometric = None
        if (fraction or speed_fraction) and not ahead:
            steer, planned_speed, confident = self.geometry_plan(get(observation, "frame"),
                                                                 get(observation, "speed_mps"))
            if confident:
                grip = float(np.clip(get(get(observation, "situation"), "grip_fraction", 1), .35, 1))
                geometric = (steer, planned_speed * float(np.sqrt(grip)))
                if fraction == 1 and speed_fraction == 1:
                    pit, compound = self.strategy.decide(observation)
                    steer, speed = protect_traffic(observation, steer,
                        min(getattr(self.model, "speed_cap", 8), geometric[1]) * strike_factor)
                    return steer, speed, pit, compound
        previous = get(observation, "previous_frame") if self.model.temporal else None
        image = (get(observation, "frame") if getattr(self.model, "accepts_single_frame", False)
                 else self.image_pair(get(observation, "frame"), previous, self.model.temporal))
        features = context(get(observation, "speed_mps"), wear=get(observation, "tyre_wear"),
                           situation=get(observation, "situation"), car_state=get(observation, "car_state"),
                           opponents=get(observation, "opponents", ()), history=previous is not None)
        prediction = self.model.predict(image, features)
        if not np.isfinite(prediction).all():
            raise ValueError("Nonfinite policy prediction")
        steering = float(np.clip(prediction[0], -1, 1) * 0.4)
        speed = float(np.clip(prediction[1] * 8, 0, getattr(self.model, "speed_cap", 8)))
        if geometric is not None:
            steering = (1 - fraction) * steering + fraction * geometric[0]
            speed = min(getattr(self.model, "speed_cap", 8),
                        (1 - speed_fraction) * speed + speed_fraction * geometric[1])
        speed = min(speed, self.corner_speed_limit(observation, steering))
        pit, compound = self.strategy.decide(observation)
        steering, speed = protect_traffic(observation, steering, speed * strike_factor)
        return steering, speed, pit, compound

    def drive(self, observation):
        from simulation.grand_prix.policy import Action
        steering, speed, pit, compound = self.controls(observation)
        return Action(steering, speed, pit_request=pit, pit_compound=compound)
