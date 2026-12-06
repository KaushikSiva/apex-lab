"""Evidence-driven experiment proposals. Proposals contain data, never commands."""

from dataclasses import asdict
import hashlib
import json
import math

from .train import Config as TinyConfig
from .resnet_train import Config as ResNetConfig

CONFIGS = {"tiny": TinyConfig, "resnet": ResNetConfig}


def validate_experiment(value, epoch_limit=40):
    if not isinstance(value, dict) or set(value) != {"architecture", "config", "hypothesis"}:
        raise ValueError("An experiment needs exactly architecture, config and hypothesis")
    architecture = value["architecture"]
    if not isinstance(architecture, str) or architecture not in CONFIGS or not isinstance(value["config"], dict):
        raise ValueError("Choose a tiny or resnet configuration")
    hypothesis = value["hypothesis"]
    if not isinstance(hypothesis, str) or not 1 <= len(hypothesis) <= 1000:
        raise ValueError("Provide a short falsifiable hypothesis")
    try:
        config = CONFIGS[architecture](**value["config"])
        config.validate()
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {architecture} configuration: {error}") from error
    params = asdict(config)
    for name, item in params.items():
        if type(item) is float and not math.isfinite(item):
            raise ValueError(f"Nonfinite configuration field: {name}")
        if name.endswith("lr") or name in ("learning_rate", "recovery_weight", "speed_cap"):
            if type(item) not in (int, float):
                raise ValueError(f"Expected a numeric value for {name}")
    epochs = params.get("epochs", params.get("warmup_epochs", 0) + params.get("finetune_epochs", 0))
    if epochs > epoch_limit or not 0 <= config.seed < 2**32:
        raise ValueError("Experiment exceeds the epoch or seed bounds")
    return {"architecture": architecture, "config": params, "hypothesis": hypothesis}


def key(experiment):
    payload = {name: experiment[name] for name in ("architecture", "config")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def baseline(architecture, settings):
    epochs = settings["initial_epochs"]
    if architecture == "tiny":
        config = asdict(TinyConfig(epochs=epochs, batch_size=64))
    else:
        warmup = min(3, epochs)
        config = asdict(ResNetConfig(warmup_epochs=warmup, finetune_epochs=epochs - warmup,
                                    global_shuffle=True, temporal=False))
    return validate_experiment({"architecture": architecture, "config": config,
        "hypothesis": f"Establish a measured {architecture} baseline on the fixed evaluation split."},
        settings["max_epochs"])


def parent_trial(state):
    parent_id = state.get("champion") or state.get("best_offline")
    if parent_id:
        return next(row for row in state["trials"] if row["id"] == parent_id)
    completed = [row for row in state["trials"] if row.get("training")]
    if completed:
        # With no clean driver yet, prefer completing more evaluation cases.
        return min(completed, key=lambda row: (-row.get("track_pass_fraction", 0),
                                               row["training"]["selection_score"]))
    return state["trials"][-1] if state["trials"] else None


def propose(state, settings):
    """Adapt one setting around the incumbent; deduplicate against every attempt."""
    seen = {key(row["experiment"]) for row in state["trials"]}
    for architecture in settings["architectures"]:
        candidate = baseline(architecture, settings)
        if key(candidate) not in seen:
            return candidate, None
    parent = parent_trial(state)
    if parent is None:
        return None, None
    experiment = parent["experiment"]
    architecture, config = experiment["architecture"], experiment["config"]
    # The latest failure matters even when the retained incumbent is healthy.
    latest = state["trials"][-1]
    failures = " ".join(latest.get("rejection_reasons", [])) + " " + latest.get("error", "")
    options = []

    def option(field, value, hypothesis):
        options.append(({field: value}, hypothesis))

    if "memory" in failures.lower():
        option("batch_size", max(8, config["batch_size"] // 2), "Reduce training memory pressure after a failed job.")
    if any(word in failures.lower() for word in ("deadline", "latency")):
        option("temporal", False, "Remove the second image encoding to recover action-deadline margin.")
    if "train exceeded" in failures.lower():
        if architecture == "tiny":
            option("epochs", max(1, config["epochs"] // 2), "Shorten fitting after the training job exceeded its time allocation.")
        else:
            options.append(({"warmup_epochs": min(2, config["warmup_epochs"]),
                             "finetune_epochs": config["finetune_epochs"] // 2},
                            "Shorten fitting after the training job exceeded its time allocation."))
    if any(word in failures for word in ("not_classified", "two_clean_laps", "collision")):
        if architecture == "resnet":
            option("speed_cap", max(3.0, config["speed_cap"] - 0.5),
                   "Reduce target speed to improve valid-lap completion after a track failure.")
        option("recovery_weight", min(10, config["recovery_weight"] * 2),
               "Weight recovery examples more heavily after off-track or incomplete runs.")
    validation = parent.get("training", {}).get("best_validation", {})
    recovery = validation.get("recovery_selection_score")
    if recovery is not None and recovery > validation.get("selection_score", math.inf) * 1.15:
        option("recovery_weight", min(10, config["recovery_weight"] * 2),
               "Recovery error exceeds overall error; emphasize recovery demonstrations.")
    if architecture == "tiny":
        option("epochs", min(settings["max_epochs"], config["epochs"] * 2),
               "Test whether more optimization reduces held-out prediction error and improves laps.")
        option("learning_rate", max(1e-6, config["learning_rate"] / 2),
               "A smaller learning rate may improve the incumbent's final fit.")
    else:
        if not config.get("global_shuffle", False):
            option("global_shuffle", True,
                   "Mix circuits and segments within batches to reduce forgetting between sequential shards.")
        option("finetune_epochs", min(settings["max_epochs"] - config["warmup_epochs"],
                                      max(1, config["finetune_epochs"] * 2)),
               "Allow the pretrained visual encoder more driving-specific fine-tuning.")
        option("head_lr", max(1e-6, config["head_lr"] / 2),
               "Reduce the driving-head learning rate to test a more stable fit.")
        option("backbone_lr", max(1e-6, config["backbone_lr"] / 2),
               "Preserve more pretrained visual structure with a lower encoder learning rate.")
    option("augment", not config["augment"], "Measure the effect of synchronized lighting and mirror augmentation.")
    option("temporal", not config["temporal"], "Measure whether motion history improves generalization and latency.")
    option("recovery_weight", 1 if config["recovery_weight"] != 1 else 2,
           "Ablate recovery weighting to measure its effect on clean-lap completion.")
    if architecture == "resnet" and settings["mode"] == "track":
        option("speed_cap", min(8.0, config["speed_cap"] + 0.25),
               "Test a higher pace cap while requiring every paired run to remain valid.")
    option("seed", (config["seed"] + len(state["trials"]) + 1) % 2**32,
           "Measure whether the incumbent recipe is robust to a different training seed.")
    for changes, hypothesis in options:
        candidate = validate_experiment({"architecture": architecture, "config": {**config, **changes},
                                         "hypothesis": hypothesis}, settings["max_epochs"])
        if key(candidate) not in seen:
            return candidate, parent["id"]
    return None, parent["id"]


def latency_rejections(training):
    reasons = []
    score = training.get("selection_score")
    if type(score) not in (int, float) or not math.isfinite(score) or score < 0:
        reasons.append("invalid_validation_score")
    for mode in ("contiguous", "gapped"):
        timing = training.get("latency", {}).get(mode, {})
        p99, maximum = timing.get("p99_ms"), timing.get("max_ms")
        if (type(p99) not in (int, float) or not math.isfinite(p99) or not 0 <= p99 < 25
                or type(maximum) not in (int, float) or not math.isfinite(maximum) or not 0 <= maximum < 50
                or timing.get("over_50ms") != 0 or timing.get("steps", 0) < 10):
            reasons.append(f"{mode}_latency_gate")
    return reasons


def track_decision(report, challenger, incumbent, *, min_improvement, max_regression):
    """Recompute eligibility from raw runs, then require a meaningful paired gain."""
    from race_tools.benchmark import assess, summarize
    plan = report["plan"]
    names = [row["name"] for row in plan["candidates"]]
    if set(names) != {name for name in (challenger, incumbent) if name}:
        raise ValueError("Comparison candidate IDs do not match this trial")
    cases = [(track, seed) for track in plan["tracks"] for seed in plan["seeds"]]
    summary = summarize(report["runs"], names, cases)
    candidate = summary["candidates"][challenger]
    reasons = sorted({reason for row in report["runs"] if row["candidate"] == challenger for reason in assess(row)})
    if not candidate["eligible"]:
        return False, reasons or ["incomplete_track_matrix"], candidate["pass_fraction"], None
    if incumbent is None or not summary["candidates"][incumbent]["eligible"]:
        return True, [], 1.0, None
    times = {(row["candidate"], row["track"], row["seed"]): row["result"]["best_lap_s"]
             for row in report["runs"]}
    ratios = [times[(challenger, *case)] / times[(incumbent, *case)] for case in cases]
    mean = sum(ratios) / len(ratios)
    if mean >= 1 - min_improvement:
        reasons.append("no_mean_lap_improvement")
    if max(ratios) > 1 + max_regression:
        reasons.append("per_case_lap_regression")
    return not reasons, reasons, 1.0, {"mean_ratio": mean, "worst_ratio": max(ratios)}
