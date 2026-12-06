"""Bounded refinement of an exported single-frame ResNet, without downloads."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import MemoryDataset, dataset_split, digest
from .features import CONTEXT_SIZE
from .resnet_numpy import CHECKPOINT, VISION_FEATURES, NumpyPolicy, image_pair, resize
from .train import tensors


def restore(directory):
    import torch
    from .resnet_model import DrivingNet
    from participants.pretrained_policy import BLOCKS
    runtime = NumpyPolicy(directory)
    if runtime.temporal or runtime.ensemble is not None:
        raise ValueError("Refinement currently supports one single-frame model")
    model = DrivingNet(pretrained=False)
    model.temporal = False
    with np.load(Path(directory) / CHECKPOINT, allow_pickle=False) as archive:
        metadata = {k: archive[k].copy() for k in archive.files if not k.endswith((".weight", ".bias"))}

        def conv_bn(name, conv, bn):
            h, w = conv.kernel_size
            weight = archive[name + ".weight"].reshape(h, w, conv.in_channels, conv.out_channels)
            conv.weight.copy_(torch.from_numpy(weight.transpose(3, 2, 0, 1).copy()))
            bn.weight.fill_(1)
            bn.bias.copy_(torch.from_numpy(archive[name + ".bias"]))
            bn.running_mean.zero_()
            bn.running_var.fill_(1 - bn.eps)

        with torch.no_grad():
            conv_bn("conv1", model.conv1, model.bn1)
            for name, _, _, stride in BLOCKS:
                block = model.get_submodule(name)
                conv_bn(name + ".conv1", block.conv1, block.bn1)
                conv_bn(name + ".conv2", block.conv2, block.bn2)
                if stride == 2:
                    conv_bn(name + ".downsample.0", *block.downsample)
            for i in (0, 2):
                model.head[i].weight.copy_(torch.from_numpy(archive[f"head.{i}.weight"].T.copy()))
                model.head[i].bias.copy_(torch.from_numpy(archive[f"head.{i}.bias"]))
    return model.eval(), metadata


def export(model, metadata, directory):
    from .resnet_model import save
    path = save(model, directory, temporal=False, speed_cap=float(metadata["speed_cap"]))
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k].copy() for k in f.files}
    arrays.update(metadata)
    np.savez_compressed(path, **arrays)
    NumpyPolicy(directory)
    return path


def evaluate(model, data, traffic, device):
    import torch
    model.eval()
    predictions = []
    with torch.inference_mode():
        for batch in data.batches(128):
            images, features, _, _ = tensors(batch, device)
            predictions.append(model(images, features).cpu().numpy())
    error = np.abs(np.concatenate(predictions) - data.labels)
    def metrics(mask):
        e = error[mask]
        return dict(examples=len(e), score=float(e.mean()),
                    steering_mae_rad=float(e[:, 0].mean() * .4),
                    speed_mae_mps=float(e[:, 1].mean() * 8))
    return {"all": metrics(np.ones(len(error), bool)), "traffic": metrics(traffic),
            "recovery": metrics(data.recovery)}


def run(data_root, initial, output, *, epochs=8, max_seconds=600, device="mps",
        head_lr=5e-5, backbone_lr=1e-5, recovery_weight=3., traffic_weight=2., steering_weight=2.):
    import torch
    from .resnet_model import training_stage
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(61001)
    torch.set_num_threads(2)
    rng = np.random.default_rng(61001)
    groups, provenance = dataset_split(data_root, "Spa")
    data = {k: MemoryDataset(groups[k], temporal=False, resize_fn=resize) for k in ("train", "validation")}
    traffic = {}
    for split in data:
        flags = []
        for path in groups[split]:
            with np.load(path, allow_pickle=False) as f:
                flags.append(f["has_traffic"].astype(bool) if "has_traffic" in f else np.zeros(len(f["speeds"]), bool))
        traffic[split] = np.concatenate(flags)
    model, metadata = restore(initial)
    model = model.to(device)
    baseline = evaluate(model, data["validation"], traffic["validation"], device)
    # Confirm reconstruction before optimizing any weights.
    runtime = NumpyPolicy(initial)
    batch = next(data["validation"].batches(8))
    with torch.inference_mode():
        images, features, _, _ = tensors(batch, device)
        expected = model(images, features).cpu().numpy()
    actual = np.stack([runtime.predict(img, f) for img, f in zip(batch[0], batch[1])])
    np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-4)
    optimizer = torch.optim.AdamW(training_stage(model, finetune=True, head_lr=head_lr, backbone_lr=backbone_lr), weight_decay=1e-4)
    # Keep unobserved radar/race-context coefficients at their folded zero values.
    fixed = [i for i in range(CONTEXT_SIZE) if i not in (0, 2, 12, 15)]
    columns = [2 * VISION_FEATURES + i for i in fixed]
    assert torch.count_nonzero(model.head[0].weight[:, columns]).item() == 0
    def mask_gradient(gradient):
        gradient[:, columns] = 0
        return gradient
    model.head[0].weight.register_hook(mask_gradient)
    report = {"kind": "single_frame_resnet_refinement", "train_circuits": ["Spielberg", "Silverstone"],
              "validation_circuit": "Spa", "Zandvoort_used_for_training": False,
              "source_weights_sha256": digest(Path(initial) / CHECKPOINT),
              "dataset_manifest_sha256": provenance["manifest_sha256"],
              "baseline": baseline, "epochs": [], "promoted": False,
              "reconstruction_parity_passed": True, "budget_seconds": max_seconds}
    report['config'] = dict(epochs=epochs, head_lr=head_lr, backbone_lr=backbone_lr,
        recovery_weight=recovery_weight, traffic_weight=traffic_weight, steering_weight=steering_weight)
    report['training_source_sha256'] = digest(Path(__file__))
    best = float("inf")
    for epoch in range(epochs):
        if perf_counter() - started >= max_seconds:
            break
        model.eval()
        model.head.train()
        order = rng.permutation(len(data["train"].labels))
        for offset in range(0, len(order), 128):
            if perf_counter() - started >= max_seconds:
                break
            selected = order[offset:offset + 128]
            d = data["train"]
            image = d.images[selected]
            batch = (np.concatenate((image, image), axis=3), d.features[selected], d.labels[selected], d.recovery[selected])
            images, features, target, recovery = tensors(batch, device, rng=rng, augment=True)
            weight = 1 + (recovery_weight-1) * recovery + (traffic_weight-1) * torch.tensor(
                traffic["train"][selected], device=device, dtype=torch.float32)
            prediction = model(images, features)
            error = torch.nn.functional.smooth_l1_loss(prediction, target, beta=.1, reduction="none")
            error = (steering_weight * error[:, 0] + error[:, 1]) / (steering_weight+1)
            loss = (error * weight).sum() / weight.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        metrics = evaluate(model, data["validation"], traffic["validation"], device)
        score = .5 * metrics["all"]["score"] + .25 * metrics["traffic"]["score"] + .25 * metrics["recovery"]["score"]
        eligible = all(metrics[group]["score"] <= baseline[group]["score"] * 1.01
                       and metrics[group]["steering_mae_rad"] <= baseline[group]["steering_mae_rad"] * 1.01
                       for group in ("all", "traffic", "recovery"))
        row = {"epoch": epoch + 1, "metrics": metrics, "weighted_score": score, "eligible_offline": eligible}
        report["epochs"].append(row)
        if eligible and score < best:
            path = export(model, metadata, output / "weights")
            best = score
            report.update(best_epoch=epoch + 1, best_score=score, weights_sha256=digest(path))
        report["elapsed_seconds"] = perf_counter() - started
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "initial", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--max-seconds", type=int, default=600)
    p.add_argument("--head-lr", type=float, default=5e-5)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--recovery-weight", type=float, default=3.)
    p.add_argument("--traffic-weight", type=float, default=2.)
    p.add_argument("--steering-weight", type=float, default=2.)
    args = p.parse_args()
    if not 1 <= args.epochs <= 30 or not 60 <= args.max_seconds <= 1800:
        p.error("Use 1–30 epochs and a 60–1800 second budget")
    if not (1e-6 <= args.head_lr <= .001 and 1e-6 <= args.backbone_lr <= .001
            and 1 <= args.recovery_weight <= 5 and 1 <= args.traffic_weight <= 5
            and 1 <= args.steering_weight <= 3):
        p.error("Invalid refinement learning rate or sample weight")
    print(json.dumps(run(args.data, args.initial, args.output, epochs=args.epochs, max_seconds=args.max_seconds,
        head_lr=args.head_lr, backbone_lr=args.backbone_lr, recovery_weight=args.recovery_weight,
        traffic_weight=args.traffic_weight, steering_weight=args.steering_weight), indent=2))


if __name__ == "__main__":
    main()
