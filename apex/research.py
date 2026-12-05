"""Bounded ablation search; validation selects candidates, never proves race pace."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from .benchmark import benchmark
from .train import Config, run


def experiments(epochs=20):
    baseline = Config(epochs=epochs, temporal=False, augment=False, recovery_weight=1)
    temporal = replace(baseline, temporal=True)
    recovery = replace(temporal, recovery_weight=2)
    return [("single-frame", baseline), ("temporal", temporal),
            ("recovery", recovery), ("lighting-and-mirror", replace(recovery, augment=True))]


def summarize(results):
    eligible = [r for r in results if r.get("status") == "completed"
                and r["latency"]["p99_ms"] < 25 and r["latency"]["over_50ms"] == 0]
    best = min(eligible, key=lambda r: r["selection_score"]) if eligible else None
    return {"kind": "offline_ablation_search", "results": results,
            "candidate": best["name"] if best else None,
            "selection_rule": "lowest validation normalized MAE, local p99 <25ms and zero measured >50ms",
            "requires_real_circuit_evaluation": True, "official_test_evaluated": False,
            "automatically_submitted": False}


def trial(data, output, name, config, *, validation_track="Spa", device="cpu", smoke=False):
    report = run(data, output, config=config, validation_track=validation_track, device=device, smoke=smoke)
    timing = benchmark(Path(output) / "weights")
    (Path(output) / "latency.json").write_text(json.dumps(timing, indent=2) + "\n")
    return {"name": name, "status": "completed", "config": asdict(config),
            "selection_score": report["selection_score"], "training_seconds": report["training_seconds"],
            "weights_sha256": report["weights_sha256"], "latency": timing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-track", default="Spa")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--trials", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for name, config in experiments(args.epochs)[:args.trials]:
        try:
            results.append(trial(args.data, args.output / name, name, config,
                                 validation_track=args.validation_track, device=args.device))
        except Exception as error:
            results.append({"name": name, "status": "failed", "error": str(error)})
        (args.output / "research.json").write_text(json.dumps(summarize(results), indent=2) + "\n")
    print(json.dumps(summarize(results), indent=2))
    return 0 if any(r["status"] == "completed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
