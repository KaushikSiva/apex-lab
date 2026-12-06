"""Official ABI adapter. All model files are loaded locally, once."""
from pathlib import Path
import numpy as np

from .features import context, get
from .runtime import load_runtime
from .strategy import PitStrategy


class Drive:
    def __init__(self):
        self.model = None
        self.strategy = PitStrategy()

    def load(self, weights_dir):
        if weights_dir is None:
            raise FileNotFoundError("Stage one Apex checkpoint in the supplied weights directory")
        self.model, self.image_pair, self.checkpoint = load_runtime(Path(weights_dir))
        self.strategy = PitStrategy()
        # Warm the inference path before control begins.
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.model.predict(self.image_pair(frame, None, self.model.temporal), context(0))

    def choose_starting_tyre(self, race_info):
        return self.strategy.choose_starting_tyre(race_info)

    def controls(self, observation):
        if self.model is None:
            raise RuntimeError("Drive.load(weights_dir) must run before drive")
        previous = get(observation, "previous_frame") if self.model.temporal else None
        image = self.image_pair(get(observation, "frame"), previous, self.model.temporal)
        features = context(get(observation, "speed_mps"), wear=get(observation, "tyre_wear"),
                           situation=get(observation, "situation"), car_state=get(observation, "car_state"),
                           opponents=get(observation, "opponents", ()), history=previous is not None)
        prediction = self.model.predict(image, features)
        if not np.isfinite(prediction).all():
            raise ValueError("Nonfinite policy prediction")
        steering = float(np.clip(prediction[0], -1, 1) * 0.4)
        speed = float(np.clip(prediction[1] * 8, 0, getattr(self.model, "speed_cap", 8)))
        pit, compound = self.strategy.decide(observation)
        return steering, speed, pit, compound

    def drive(self, observation):
        from simulation.grand_prix.policy import Action
        steering, speed, pit, compound = self.controls(observation)
        return Action(steering, speed, pit_request=pit, pit_compound=compound)
