"""Training/export for an ImageNet ResNet-18 encoder plus temporal and radar head."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from participants.pretrained_policy import BLOCKS, MEAN, STD
from .resnet_numpy import CHECKPOINT, FORMAT, HEAD_FEATURES, HIDDEN


class DrivingNet(nn.Module):
    def __init__(self, *, pretrained=True):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1, self.bn1, self.maxpool = base.conv1, base.bn1, base.maxpool
        self.layer1, self.layer2 = base.layer1, base.layer2
        self.head = nn.Sequential(nn.Linear(HEAD_FEATURES, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 2))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        self.initialization = ("ResNet18_Weights.IMAGENET1K_V1" if pretrained else "random_for_testing")
        self.temporal = True

    def encode(self, images):
        x = (images - self.mean) / self.std
        x = self.maxpool(self.bn1(self.conv1(x)).relu())
        x = self.layer2(self.layer1(x))
        return nn.functional.avg_pool2d(x, 2).permute(0, 2, 3, 1).flatten(1)

    def forward(self, images, features):
        if self.temporal:
            encoded = self.encode(torch.cat((images[:, :3], images[:, 3:]), dim=0))
            current, previous = encoded.chunk(2, dim=0)
            motion = (current - previous) * features[:, 12:13]
        else:
            current = self.encode(images[:, :3])
            motion = torch.zeros_like(current)
        return self.head(torch.cat((current, motion, features), dim=1))


def training_stage(model, *, finetune=False, warmup_lr=1e-3, head_lr=3e-4, backbone_lr=5e-5):
    """Keep batch-normalization statistics fixed in both stages."""
    model.requires_grad_(False).eval()
    model.head.requires_grad_(True).train()
    groups = [{"params": model.head.parameters(), "lr": head_lr if finetune else warmup_lr}]
    if finetune:
        model.layer2.requires_grad_(True)
        groups.append({"params": model.layer2.parameters(), "lr": backbone_lr})
    return groups


def save(model, directory, *, temporal=True, speed_cap=8.0):
    if not 0 < speed_cap <= 8:
        raise ValueError("Speed cap must be in (0, 8]")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.eval()
    arrays = {"format": np.array(FORMAT), "temporal": np.bool_(temporal), "speed_cap": np.float32(speed_cap)}

    def fold(name, conv, bn):
        fused = nn.utils.fusion.fuse_conv_bn_eval(conv, bn)
        kernel = fused.weight.detach().permute(2, 3, 1, 0)
        arrays[f"{name}.weight"] = kernel.reshape(-1, conv.out_channels).contiguous().cpu().numpy()
        arrays[f"{name}.bias"] = fused.bias.detach().cpu().numpy()

    fold("conv1", model.conv1, model.bn1)
    for name, _, _, stride in BLOCKS:
        block = model.get_submodule(name)
        fold(f"{name}.conv1", block.conv1, block.bn1)
        fold(f"{name}.conv2", block.conv2, block.bn2)
        if stride == 2:
            fold(f"{name}.downsample.0", *block.downsample)
    for index in (0, 2):
        arrays[f"head.{index}.weight"] = model.head[index].weight.detach().T.contiguous().cpu().numpy()
        arrays[f"head.{index}.bias"] = model.head[index].bias.detach().cpu().numpy()
    path = directory / CHECKPOINT
    # Write a complete checkpoint before replacing the previous best epoch.
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    if temporary.stat().st_size > 25 * 1024**2:
        temporary.unlink()
        raise ValueError("Export exceeds the official 25 MiB per-file limit")
    temporary.replace(path)
    return path
