"""Compact temporal CNN. PyTorch for training, NumPy only in the race worker."""
from pathlib import Path

import numpy as np

from .features import CONTEXT_SIZE

CHECKPOINT = "apex.weights.npz"
CONVS = ((16, 6, 5, 2), (24, 16, 3, 2), (32, 24, 3, 2))
SHAPES = {f"conv{i}.{p}": shape for i, (out, inc, k, _) in enumerate(CONVS)
          for p, shape in (("weight", (out, inc, k, k)), ("bias", (out,)))}
SHAPES.update({"fc.weight": (64, 32 * 6 * 8 + CONTEXT_SIZE), "fc.bias": (64,),
               "output.weight": (2, 64), "output.bias": (2,)})


def make_model():
    import torch
    from torch import nn

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            for i, (out, inc, k, stride) in enumerate(CONVS):
                setattr(self, f"conv{i}", nn.Conv2d(inc, out, k, stride))
            self.fc = nn.Linear(SHAPES["fc.weight"][1], 64)
            self.output = nn.Linear(64, 2)

        def forward(self, images, features):
            for i in range(len(CONVS)):
                images = getattr(self, f"conv{i}")(images).relu()
            return self.output(self.fc(torch.cat((images.flatten(1), features), 1)).relu())

    return Policy()


def save(model, directory, *, temporal=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / CHECKPOINT, version=np.int64(1), temporal=np.bool_(temporal),
                        **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


class NumpyPolicy:
    def __init__(self, directory):
        path = Path(directory) / CHECKPOINT
        with np.load(path, allow_pickle=False) as data:
            if data["version"].item() != 1:
                raise ValueError("Unsupported Apex checkpoint version")
            self.temporal = bool(data["temporal"].item())
            self.weights = {name: data[name] for name in SHAPES}
        for name, value in self.weights.items():
            if value.shape != SHAPES[name] or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid checkpoint tensor: {name}")

    def predict(self, image, features):
        from numpy.lib.stride_tricks import sliding_window_view
        x = image.transpose(2, 0, 1).astype(np.float32) / 255
        for i, (out, inc, k, stride) in enumerate(CONVS):
            windows = sliding_window_view(x, (k, k), axis=(1, 2))[:, ::stride, ::stride]
            h, w = windows.shape[1:3]
            patches = windows.transpose(1, 2, 0, 3, 4).reshape(h * w, inc * k * k)
            y = np.einsum("ij,kj->ik", patches, self.weights[f"conv{i}.weight"].reshape(out, -1))
            y += self.weights[f"conv{i}.bias"]
            x = np.maximum(y, 0).T.reshape(out, h, w)
        hidden = np.maximum(self.weights["fc.weight"] @ np.concatenate((x.ravel(), features))
                            + self.weights["fc.bias"], 0)
        return self.weights["output.weight"] @ hidden + self.weights["output.bias"]
