"""Verify released data, prepare inputs, train a first checkpoint, and measure inference."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from apex.train import Config
from .benchmark import write_json


def plan(args):
    config = Config(epochs=args.epochs, batch_size=args.batch_size)
    config.validate()
    if args.archive and not args.sha256:
        raise ValueError("--archive requires the current garage ZIP --sha256")
    if args.dataset and args.sha256:
        raise ValueError("--sha256 applies to --archive; an extracted dataset uses its manifest hashes")
    return {"kind": "first_checkpoint_pipeline", "output": str(args.output.expanduser().resolve()),
            "input": str((args.archive or args.dataset).expanduser().resolve()),
            "input_kind": "archive" if args.archive else "extracted_dataset", "archive_sha256": args.sha256,
            "device": args.device, "validation_track": args.validation_track, "config": asdict(config),
            "cache": not args.no_cache,
            "steps": ["check training device", "verify released dataset",
                      *(["cache exact camera preprocessing"] if not args.no_cache else []),
                      "train and export best validation checkpoint", "measure local inference latency"],
            "will_submit": False, "will_start_cloud_resources": False,
            "real_circuit_evaluation_required": True}


def check_device(device):
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment. Run on your own/cloud NVIDIA GPU "
                           "with its CUDA-compatible PyTorch, or explicitly select --device mps/--device cpu.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple GPU/MPS is unavailable in this Python environment")
    return {"torch": torch.__version__, "device": device,
            "device_name": torch.cuda.get_device_name(0) if device == "cuda" else device}


def execute(args):
    from apex.benchmark import benchmark
    from apex.train import run
    from .cache_dataset import prepare
    from .verify_dataset import extract_verified, verify

    description = plan(args)
    hardware = check_device(args.device)  # Fail before creating or extracting anything.
    output = Path(description["output"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", description)
    started = perf_counter()
    status = {"status": "running", "phase": "verify_dataset", "hardware": hardware,
              "race_validated": False, "submitted": False}

    def record(**values):
        status.update(values)
        status["elapsed_seconds"] = perf_counter() - started
        write_json(output / "status.json", status)

    record()
    try:
        if args.archive:
            raw = output / "raw-dataset"
            verification = extract_verified(args.archive.expanduser(), args.sha256, raw)
        else:
            raw = args.dataset.expanduser().resolve()
            verification = verify(raw)
        write_json(output / "dataset-verification.json", verification)
        data = raw
        if not args.no_cache:
            record(phase="cache_dataset")
            data = output / "training-cache"
            prepare(raw, data)
        record(phase="train", training_data=str(data))
        training = output / "baseline"
        report = run(data, training, validation_track=args.validation_track, device=args.device,
                     config=Config(**description["config"]))
        record(phase="measure_inference", weights=str(training / "weights"))
        latency = benchmark(training / "weights")
        write_json(output / "latency.json", latency)
        record(status="completed", phase="awaiting_real_circuit_evaluation",
               selection_score=report["selection_score"], weights_sha256=report["weights_sha256"],
               latency=latency)
    except BaseException as error:
        record(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
               error=f"{type(error).__name__}: {error}",
               checkpoint_exists=(output / "baseline/weights/apex.weights.npz").is_file())
        raise
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--dataset", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--output", type=Path, required=True, help="new workspace directory")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=5, help="short first fit; increase after initial evaluation")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--validation-track", default="Spa")
    parser.add_argument("--no-cache", action="store_true", help="train directly on verified raw shards")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    try:
        result = plan(args) if args.plan_only else execute(args)
    except KeyboardInterrupt:
        parser.exit(130, "Stopped. Check status.json and any already exported checkpoint.\n")
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        parser.exit(1, f"Launch failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
