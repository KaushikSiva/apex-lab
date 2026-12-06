"""Warm a pretrained driving head, fine-tune layer2, and export the best validation epoch."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
from time import perf_counter
from urllib.parse import urlparse

import numpy as np

from .data import MemoryDataset, batches, dataset_split, digest
from .resnet_numpy import CHECKPOINT, HEIGHT, WIDTH, resize
from .train import evaluate, tensors


@dataclass(frozen=True)
class Config:
    seed: int = 2026
    warmup_epochs: int = 3
    finetune_epochs: int = 12
    batch_size: int = 64
    temporal: bool = True
    augment: bool = True
    recovery_weight: float = 2.0
    speed_cap: float = 8.0
    pretrained: bool = True
    warmup_lr: float = 1e-3
    head_lr: float = 3e-4
    backbone_lr: float = 5e-5
    global_shuffle: bool = False

    def validate(self):
        if any(type(value) is not int for value in (self.seed, self.warmup_epochs, self.finetune_epochs, self.batch_size)):
            raise ValueError("Seed, epochs and batch size must be integers")
        if self.seed < 0 or not 1 <= self.warmup_epochs <= 100 or not 0 <= self.finetune_epochs <= 100:
            raise ValueError("Invalid seed or epoch count")
        if not 1 <= self.batch_size <= 1024 or not 1 <= self.recovery_weight <= 10 or not 0 < self.speed_cap <= 8:
            raise ValueError("Invalid batch size, recovery weight or speed cap")
        if any(type(value) is not bool for value in (self.temporal, self.augment, self.pretrained, self.global_shuffle)):
            raise ValueError("Temporal, augment and pretrained must be booleans")
        if any(not 1e-6 <= value <= 0.01 for value in (self.warmup_lr, self.head_lr, self.backbone_lr)):
            raise ValueError("Learning rates must be in [0.000001, 0.01]")


def run(dataset, output, *, validation_track="Spa", device="cuda", config=None, smoke=False):
    import torch
    from torchvision.models import ResNet18_Weights
    from .resnet_model import DrivingNet, save, training_stage

    config = config or Config()
    config.validate()
    dataset, output = Path(dataset), Path(output)
    if output.exists():
        raise FileExistsError(f"Use a fresh experiment directory: {output}")
    manifest = json.loads((dataset / "manifest.json").read_text())
    preprocessing = manifest.get("preprocessing")
    if preprocessing and (preprocessing.get("architecture") != "resnet"
                          or preprocessing.get("image_shape") != [HEIGHT, WIDTH, 3]):
        raise ValueError("Use raw data or a --architecture resnet cache; the tiny CNN cache loses image detail")
    groups, provenance = dataset_split(dataset, validation_track, smoke=smoke)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this Python environment")
    torch.manual_seed(config.seed)
    torch.set_num_threads(2)
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(config.seed)
    started = perf_counter()
    model = DrivingNet(pretrained=config.pretrained).to(device)
    model.temporal = config.temporal
    initialization = {"kind": model.initialization}
    if config.pretrained:
        url = ResNet18_Weights.IMAGENET1K_V1.url
        cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(url).path).name
        initialization.update(url=url, sha256=digest(cached))
    output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[1]
    source_files = list((root / "apex").glob("*.py")) + [root / "driver.py",
        root / "participants/tyre_strategy.py", root / "participants/pretrained_policy.py"]
    source_hashes = {str(p.relative_to(root)): digest(p) for p in sorted(source_files)}
    report = {"schema": 1, "architecture": "resnet18-layer2-temporal-context",
              "kind": "synthetic_pipeline_smoke" if smoke else "offline_imitation_validation",
              "config": asdict(config), "device": device, "hardware": platform.platform(),
              "torch": torch.__version__, "numpy": np.__version__, "initialization": initialization,
              "data": provenance, "preprocessing": preprocessing, "image_shape": [HEIGHT, WIDTH, 3],
              "source_sha256": source_hashes, "parameter_count": sum(p.numel() for p in model.parameters()),
              "epochs": [], "official_test_evaluated": False, "race_validated": False}
    best = float("inf")
    prepared = ({group: MemoryDataset(groups[group], temporal=config.temporal, resize_fn=resize)
                 for group in ("train", "validation")} if config.global_shuffle else {})
    report["ram_cache_bytes"] = sum(data.nbytes for data in prepared.values())
    for finetune, epochs in ((False, config.warmup_epochs), (True, config.finetune_epochs)):
        if not epochs:
            continue
        optimizer = torch.optim.AdamW(training_stage(model, finetune=finetune,
            warmup_lr=config.warmup_lr, head_lr=config.head_lr, backbone_lr=config.backbone_lr), weight_decay=1e-4)
        for epoch in range(epochs):
            # Frozen running statistics preserve ImageNet normalization at small batches.
            model.eval()
            model.head.train()
            total_loss, count = 0.0, 0
            source = (prepared["train"].batches(config.batch_size, rng=rng) if prepared else
                      batches(groups["train"], config.batch_size, temporal=config.temporal, rng=rng, resize_fn=resize))
            for batch in source:
                images, features, targets, recovery = tensors(batch, device, rng=rng, augment=config.augment)
                prediction = model(images, features)
                weight = 1 + recovery * (config.recovery_weight - 1)
                per_sample = torch.nn.functional.smooth_l1_loss(prediction, targets, reduction="none", beta=0.1).mean(1)
                loss = (per_sample * weight).sum() / weight.sum()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite ResNet training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                total_loss += float(loss.detach()) * len(images)
                count += len(images)
            if not count:
                raise ValueError("No training examples")
            metrics = evaluate(model, groups["validation"], config, device, resize_fn=resize,
                               prepared=prepared.get("validation"))
            row = {"stage": "finetune-layer2" if finetune else "head-warmup", "epoch": epoch + 1,
                   "training_loss": total_loss / count, "validation": metrics}
            report["epochs"].append(row)
            if metrics["selection_score"] < best:
                best = metrics["selection_score"]
                checkpoint = save(model, output / "weights", temporal=config.temporal, speed_cap=config.speed_cap)
                report.update(best_epoch={"stage": row["stage"], "epoch": epoch + 1},
                              weights_sha256=digest(checkpoint), weights_bytes=checkpoint.stat().st_size)
            report.update(selection_score=best, training_seconds=perf_counter() - started)
            temporary = output / "report.json.tmp"
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            temporary.replace(output / "report.json")
            print(json.dumps(row), flush=True)
    if any(digest(root / path) != expected for path, expected in source_hashes.items()):
        raise RuntimeError("Training source changed during the run; recorded provenance no longer matches")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-track", default="Spa")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cuda")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--speed-cap", type=float, default=8)
    parser.add_argument("--single-frame", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--global-shuffle", action="store_true", help="mix all training shards within each batch")
    parser.add_argument("--random-init", action="store_true", help="ablation only; default uses ImageNet weights")
    args = parser.parse_args()
    config = Config(seed=args.seed, warmup_epochs=args.warmup_epochs, finetune_epochs=args.finetune_epochs,
                    batch_size=args.batch_size, speed_cap=args.speed_cap, temporal=not args.single_frame,
                    augment=not args.no_augmentation, pretrained=not args.random_init,
                    global_shuffle=args.global_shuffle)
    try:
        report = run(args.data, args.output, validation_track=args.validation_track, device=args.device, config=config)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"ResNet training failed: {error}\n")
    print(json.dumps({"weights": str(args.output / "weights" / CHECKPOINT),
                      "selection_score": report["selection_score"], "race_validated": False}, indent=2))


if __name__ == "__main__":
    main()
