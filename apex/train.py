"""Train with whole-circuit validation; export the best epoch as NumPy weights."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import time

import numpy as np

from .data import batches, dataset_split, digest
from .features import MIRROR_INDICES, resize as default_resize
from .model import CHECKPOINT, make_model, save


@dataclass(frozen=True)
class Config:
    seed: int = 2026
    epochs: int = 20
    batch_size: int = 128
    learning_rate: float = 0.001
    temporal: bool = True
    augment: bool = True
    recovery_weight: float = 2.0

    def validate(self):
        if any(type(value) is not int for value in (self.seed, self.epochs, self.batch_size)):
            raise ValueError("Seed, epochs and batch size must be integers")
        if not 1 <= self.epochs <= 100 or not 1 <= self.batch_size <= 1024 or self.seed < 0:
            raise ValueError("Invalid epoch/batch/seed bounds")
        if not 1e-6 <= self.learning_rate <= 0.01 or not 1 <= self.recovery_weight <= 10:
            raise ValueError("Invalid learning rate or recovery weight")
        if type(self.temporal) is not bool or type(self.augment) is not bool:
            raise ValueError("Temporal and augment must be booleans")


def tensors(batch, device, *, rng=None, augment=False):
    import torch
    images, features, targets, recovery = batch
    images = images.astype(np.float32) / 255
    if augment:
        images = images.copy()
        features, targets = features.copy(), targets.copy()
        mirror = rng.random(len(images)) < 0.5
        images[mirror] = images[mirror, :, ::-1, :]
        features[np.ix_(mirror, MIRROR_INDICES)] *= -1
        targets[mirror, 0] *= -1
        # Same lighting transform on both frames, preserving temporal differences.
        brightness = rng.uniform(0.8, 1.2, (len(images), 1, 1, 1)).astype(np.float32)
        images = np.clip(images * brightness, 0, 1)
    return (torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).to(device),
            torch.from_numpy(features).to(device), torch.from_numpy(targets).to(device),
            torch.from_numpy(recovery.astype(np.float32)).to(device))


def evaluate(model, paths, config, device, *, resize_fn=default_resize, prepared=None):
    import torch
    errors = []
    recovery_errors = []
    model.eval()
    with torch.inference_mode():
        source = (prepared.batches(config.batch_size) if prepared is not None else
                  batches(paths, config.batch_size, temporal=config.temporal, resize_fn=resize_fn))
        for batch in source:
            images, features, targets, recovery = tensors(batch, device)
            prediction = model(images, features).cpu().numpy()
            error = np.abs(prediction - targets.cpu().numpy())
            errors.append(error)
            recovery_errors.extend(error[recovery.cpu().numpy().astype(bool)].tolist())
    error = np.concatenate(errors)
    return {"examples": len(error), "steering_mae_rad": float(error[:, 0].mean() * 0.4),
            "speed_mae_mps": float(error[:, 1].mean() * 8),
            "steering_p95_rad": float(np.percentile(error[:, 0], 95) * 0.4),
            "selection_score": float(error.mean()),
            "recovery_selection_score": float(np.mean(recovery_errors)) if recovery_errors else None}


def run(dataset, output, *, validation_track="Spa", device="cpu", config=None, smoke=False):
    import torch
    config = config or Config()
    config.validate()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new experiment directory: {output}")
    groups, provenance = dataset_split(dataset, validation_track, smoke=smoke)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select cpu or mps for local testing")
    torch.manual_seed(config.seed)
    torch.set_num_threads(2)
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(config.seed)
    model = make_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    output.mkdir(parents=True)
    started = time.perf_counter()
    best = float("inf")
    history = []
    for epoch in range(config.epochs):
        model.train()
        loss_sum, count = 0.0, 0
        for batch in batches(groups["train"], config.batch_size, temporal=config.temporal, rng=rng):
            images, features, targets, recovery = tensors(batch, device, rng=rng, augment=config.augment)
            prediction = model(images, features)
            weight = 1 + recovery * (config.recovery_weight - 1)
            loss = (torch.nn.functional.smooth_l1_loss(prediction, targets, reduction="none").mean(1)
                    * weight).sum() / weight.sum()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(images)
            count += len(images)
        metrics = evaluate(model, groups["validation"], config, device)
        row = {"epoch": epoch + 1, "training_loss": loss_sum / count, "validation": metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        if metrics["selection_score"] < best:
            best = metrics["selection_score"]
            save(model, output / "weights", temporal=config.temporal)
    root = Path(__file__).resolve().parents[1]
    source_files = sorted(Path(__file__).parent.glob("*.py"))
    source_files += [root / "participants" / "tyre_strategy.py"]
    if (root / "driver.py").is_file():
        source_files.append(root / "driver.py")
    source = {str(p.relative_to(root)): digest(p) for p in source_files}
    report = {"schema": 1, "kind": "synthetic_pipeline_smoke" if smoke else "offline_imitation_validation",
              "config": asdict(config), "device": device, "hardware": platform.platform(),
              "torch": torch.__version__, "numpy": np.__version__, "data": provenance,
              "source_sha256": source, "epochs": history, "selection_score": best,
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "training_seconds": time.perf_counter() - started,
              "weights_sha256": digest(output / "weights" / CHECKPOINT),
              "official_test_evaluated": False, "race_validated": False}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validation-track", default="Spa")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = Config(**json.loads(args.config.read_text())) if args.config else Config(epochs=args.epochs)
    run(args.data, args.output, validation_track=args.validation_track, device=args.device, config=config)


if __name__ == "__main__":
    main()
