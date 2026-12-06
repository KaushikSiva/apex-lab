"""Offline temporal ResNet-18 inference. Only NumPy is required by the worker."""

from pathlib import Path

import numpy as np

from participants.pretrained_policy import (
    HEIGHT, WIDTH, _Inference, _limit_blas_threads, resize_frames,
    weight_shapes as starter_shapes,
)
from .features import CONTEXT_SIZE

CHECKPOINT = "apex-resnet.weights.npz"
FORMAT = "apex-resnet18-layer2-temporal-v1"
VISION_FEATURES = 4 * 6 * 128
HEAD_FEATURES = 2 * VISION_FEATURES + CONTEXT_SIZE
HIDDEN = 64


def weight_shapes():
    shapes = {key: value for key, value in starter_shapes().items() if not key.startswith("head.")}
    shapes.update({"head.0.weight": (HEAD_FEATURES, HIDDEN), "head.0.bias": (HIDDEN,),
                   "head.2.weight": (HIDDEN, 2), "head.2.bias": (2,)})
    return shapes


def resize(frame):
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8 or min(frame.shape[:2]) < 1:
        raise ValueError("Expected a nonempty H×W×3 uint8 RGB camera frame")
    return resize_frames(frame)


def image_pair(frame, previous, temporal=True):
    current = resize(frame)
    prior = resize(previous) if temporal and previous is not None else current
    return np.concatenate((current, prior), axis=2)


class NumpyPolicy:
    def __init__(self, directory):
        with np.load(Path(directory) / CHECKPOINT, allow_pickle=False) as data:
            if data["format"].shape != () or data["format"].item() != FORMAT:
                raise ValueError("Unsupported Apex ResNet checkpoint format")
            if data["temporal"].shape != () or data["temporal"].dtype != np.bool_:
                raise ValueError("Invalid temporal flag")
            self.temporal = bool(data["temporal"].item())
            self.speed_cap = float(data["speed_cap"].item())
            if not 0 < self.speed_cap <= 8:
                raise ValueError("Invalid speed cap")
            self.geometry_steer_fraction = float(data["geometry_steer_fraction"].item()) if "geometry_steer_fraction" in data else 0.0
            if not 0 <= self.geometry_steer_fraction <= 1:
                raise ValueError("Invalid camera geometry steering fraction")
            self.geometry_speed_fraction = float(data["geometry_speed_fraction"].item()) if "geometry_speed_fraction" in data else 0.0
            if not 0 <= self.geometry_speed_fraction <= 1:
                raise ValueError("Invalid camera geometry speed fraction")
            self.geometry_min_distance = float(data["geometry_min_distance"].item()) if "geometry_min_distance" in data else 2.5
            if not 1 <= self.geometry_min_distance <= 10:
                raise ValueError("Invalid camera geometry visibility distance")
            self.geometry_parameters = {}
            for key, default, low, high in (("max_speed", 6.8, 1, 8),
                                            ("lateral_accel", 4.2, 1, 8), ("braking", 3.4, 1, 8)):
                field = "geometry_" + key
                value = float(data[field].item()) if field in data else default
                if not low <= value <= high:
                    raise ValueError(f"Invalid geometry {key}")
                self.geometry_parameters[key] = value
            self.weights = {}
            for name, shape in weight_shapes().items():
                value = data[name]
                if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                    raise ValueError(f"Invalid ResNet checkpoint tensor: {name}")
                self.weights[name] = np.ascontiguousarray(value)
        _limit_blas_threads()
        self.encoder = _Inference()
        self.head_features = np.empty(HEAD_FEATURES, dtype=np.float32)
        self.hidden = np.empty(HIDDEN, dtype=np.float32)
        self.last_frame = None
        self.last_features = None

    def predict(self, image, features):
        if image.shape != (HEIGHT, WIDTH, 6) or image.dtype != np.uint8:
            raise ValueError("Expected a 64×96×6 uint8 camera pair")
        if features.shape != (CONTEXT_SIZE,) or not np.isfinite(features).all():
            raise ValueError("Invalid ResNet observation context")
        current, previous = image[..., :3], image[..., 3:]
        # encode() reuses its output memory; retain current features before a
        # possible second encoding of a noncontiguous previous observation.
        visual = self.encoder.encode(current, self.weights).copy()
        self.head_features[:VISION_FEATURES] = visual
        delta = self.head_features[VISION_FEATURES:2 * VISION_FEATURES]
        if not self.temporal or not features[12] or np.array_equal(current, previous):
            delta.fill(0)
        elif self.last_frame is not None and np.array_equal(previous, self.last_frame):
            np.subtract(visual, self.last_features, out=delta)
        else:
            np.subtract(visual, self.encoder.encode(previous, self.weights), out=delta)
        self.head_features[-CONTEXT_SIZE:] = features
        np.matmul(self.head_features, self.weights["head.0.weight"], out=self.hidden)
        self.hidden += self.weights["head.0.bias"]
        np.maximum(self.hidden, 0, out=self.hidden)
        result = self.hidden @ self.weights["head.2.weight"] + self.weights["head.2.bias"]
        self.last_frame, self.last_features = current.copy(), visual
        return result
