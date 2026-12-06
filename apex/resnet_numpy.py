"""Offline temporal ResNet-18 inference. Only NumPy is required by the worker."""

from pathlib import Path

import numpy as np

from participants.pretrained_policy import (
    HEIGHT, WIDTH, _Inference, _limit_blas_threads, resize_frames,
    weight_shapes as starter_shapes,
)
from .features import CONTEXT_SIZE
from .geometry_config import PARAMETERS, validate as validate_geometry

CHECKPOINT = "apex-resnet.weights.npz"
FORMAT = "apex-resnet18-layer2-temporal-v1"
VISION_FEATURES = 4 * 6 * 128
HEAD_FEATURES = 2 * VISION_FEATURES + CONTEXT_SIZE
HIDDEN = 64


class _CheckpointView:
    def __init__(self, archive, prefix):
        self.archive, self.prefix = archive, prefix

    def __contains__(self, name):
        return self.prefix + name in self.archive

    def __getitem__(self, name):
        return self.archive[self.prefix + name]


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
    @property
    def accepts_single_frame(self):
        return not self.temporal

    def __init__(self, directory, *, _prefix=""):
        with np.load(Path(directory) / CHECKPOINT, allow_pickle=False) as archive:
            data = _CheckpointView(archive, _prefix)
            if data["format"].shape != () or data["format"].item() != FORMAT:
                raise ValueError("Unsupported Apex ResNet checkpoint format")
            if data["temporal"].shape != () or data["temporal"].dtype != np.bool_:
                raise ValueError("Invalid temporal flag")
            self.temporal = bool(data["temporal"].item())
            self.member_temporal = self.temporal
            self.ensemble_fraction = None
            if "ensemble_fraction" in data:
                if _prefix:
                    raise ValueError("Nested policy ensembles are not supported")
                fraction = data["ensemble_fraction"]
                if fraction.shape != () or not np.isfinite(fraction).all() or not 0 < float(fraction) < 1:
                    raise ValueError("Ensemble fraction must be finite and strictly between zero and one")
                if "ensemble.format" not in data:
                    raise ValueError("Missing ensemble member checkpoint")
                self.ensemble_fraction = float(fraction)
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
            self.geometry_parameters = validate_geometry({key: data["geometry_" + key].item()
                for key in PARAMETERS if "geometry_" + key in data})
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
        self.ensemble = NumpyPolicy(directory, _prefix="ensemble.") if self.ensemble_fraction is not None else None
        if self.ensemble is not None:
            if self.speed_cap != self.ensemble.speed_cap:
                raise ValueError("Ensemble members must use the same speed cap")
            self.temporal = self.member_temporal or self.ensemble.temporal

    def predict(self, image, features):
        if self.ensemble is None:
            return self._predict_single(image, features)
        if features.shape != (CONTEXT_SIZE,) or not np.isfinite(features).all():
            raise ValueError("Invalid ResNet observation context")
        # Each member must see the same history flag used during its training.
        # In particular, a single-frame model's unused history coefficient must
        # not become active merely because its partner consumes frame history.
        own_features = features.copy()
        if not self.member_temporal:
            own_features[12] = 0
        other_features = features.copy()
        if not self.ensemble.temporal:
            other_features[12] = 0
        own = self._predict_single(image, own_features)
        other = self.ensemble.predict(image, other_features)
        fraction = self.ensemble_fraction
        return (1 - fraction) * own + fraction * other

    def _predict_single(self, image, features):
        direct = (not self.member_temporal and image.ndim == 3 and image.shape[-1] == 3
                  and min(image.shape[:2]) > 0 and image.dtype == np.uint8)
        if not direct and (image.shape != (HEIGHT, WIDTH, 6) or image.dtype != np.uint8):
            raise ValueError("Expected a 64×96×6 uint8 camera pair")
        if features.shape != (CONTEXT_SIZE,) or not np.isfinite(features).all():
            raise ValueError("Invalid ResNet observation context")
        current, previous = (image, None) if direct else (image[..., :3], image[..., 3:])
        # encode() reuses its output memory; retain current features before a
        # possible second encoding of a noncontiguous previous observation.
        visual = self.encoder.encode(current, self.weights)
        if self.member_temporal:
            visual = visual.copy()
        self.head_features[:VISION_FEATURES] = visual
        delta = self.head_features[VISION_FEATURES:2 * VISION_FEATURES]
        if not self.member_temporal or not features[12] or np.array_equal(current, previous):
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
        if self.member_temporal:
            self.last_frame, self.last_features = current.copy(), visual
        return result
