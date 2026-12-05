"""Synthetic pipeline and toy-lap checks. These are NOT Grand Prix results."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from participants.sim_adapter import PracticeSim
from .benchmark import benchmark
from .data import digest
from .policy import Drive
from .train import Config, run


def make_dataset(root, samples=256):
    root = Path(root)
    (root / "shards").mkdir(parents=True)
    rows = []
    for index, name in enumerate(("ToyTrain", "ToyValidation", "ToyTest")):
        sim = PracticeSim()
        rng = np.random.default_rng(100 + index)
        frames, speeds, actions = [], [], []
        for _ in range(samples):
            observation = sim.reset(offset=rng.uniform(-1.8, 1.8), yaw_error=rng.uniform(-0.22, 0.22),
                                    speed_mps=rng.uniform(0, 7), start_angle=rng.uniform(0, 6.28))
            frames.append(observation.frame)
            speeds.append(observation.speed_mps)
            actions.append((sim.teacher_steering() * sim.max_steer_rad, 7.0))
        path = root / "shards" / f"{name}.npz"
        np.savez_compressed(path, frames=np.asarray(frames), speeds=np.asarray(speeds, np.float32),
                            actions=np.asarray(actions, np.float32), episode_ids=np.full(samples, -1),
                            ticks=np.arange(samples), is_recovery=np.ones(samples, dtype=bool))
        rows.append({"path": path.name, "map": name, "sha256": digest(path), "frames": samples})
    manifest = {"renderer": "synthetic", "shards": rows,
                "split": {"train": {"shards": [r["path"] for r in rows[:2]]},
                          "test": {"shards": [rows[2]["path"]]}}}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))


def toy_lap(weights):
    policy = Drive()
    policy.load(weights)
    sim = PracticeSim()
    observation = sim.reset()
    previous = None
    for tick in range(400):
        obs = SimpleNamespace(frame=observation.frame, previous_frame=previous, speed_mps=observation.speed_mps)
        steering, _, _, _ = policy.controls(obs)
        step = sim.step(steering / sim.max_steer_rad)
        if step.completed or not step.on_track:
            return {"kind": "toy_circle_only", "valid": step.completed, "steps": tick + 1,
                    "progress": step.progress, "target_speed_ignored_by_toy_simulator": True}
        previous, observation = observation.frame, sim.observe()
    return {"kind": "toy_circle_only", "valid": False, "steps": 400, "progress": step.progress}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    make_dataset(args.output / "data")
    run(args.output / "data", args.output / "training", validation_track="ToyValidation",
        config=Config(epochs=args.epochs, augment=False), smoke=True)
    weights = args.output / "training" / "weights"
    result = {"toy_lap": toy_lap(weights), "latency": benchmark(weights)}
    (args.output / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
