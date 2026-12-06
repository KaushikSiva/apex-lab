"""Select an explicit checkpoint format without importing training dependencies."""

from pathlib import Path

CHECKPOINTS = ("apex.weights.npz", "apex-resnet.weights.npz")


def load_runtime(directory):
    directory = Path(directory)
    present = [name for name in CHECKPOINTS if (directory / name).is_file()]
    if len(present) != 1:
        raise ValueError(f"Stage exactly one Apex checkpoint from {CHECKPOINTS}; found {present}")
    name = present[0]
    if name == CHECKPOINTS[0]:
        from .features import image_pair
        from .model import NumpyPolicy
    else:
        from .resnet_numpy import NumpyPolicy, image_pair
    return NumpyPolicy(directory), image_pair, name
