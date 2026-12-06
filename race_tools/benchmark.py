"""Compare candidate policies on identical real-circuit seeds with a 50 ms deadline."""

import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import sys
from time import perf_counter

PUBLIC_TRACKS = ("Spielberg", "Spa", "Silverstone", "Zandvoort")
DEADLINE_S = 0.050


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def tree_digest(root, *, source=False):
    root = Path(root).resolve()
    hashes = {}
    excluded = {".git", ".venv", "venv", "__pycache__", "node_modules", "artifacts", "data", "runs", "weights"}
    for parent, directories, files in os.walk(root):
        if source:
            directories[:] = sorted(d for d in directories if d not in excluded and not d.startswith("."))
        for name in sorted(files):
            path = Path(parent) / name
            if source and not (path.suffix == ".py" or name in (
                    "requirements.txt", "requirements-train.txt", "requirements-practice.txt", "pyproject.toml")):
                continue
            if path.is_symlink():
                raise ValueError(f"Use regular staged files, not symlinks: {path}")
            with path.open("rb") as stream:
                hashes[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not hashes:
        raise ValueError(f"No {'Python source' if source else 'weight'} files found: {root}")
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "files": hashes,
            "scope": "Python files, requirements*.txt manifests, pyproject.toml" if source else "all weight files"}


def percentile(values, percent):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * percent / 100
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


class DeadlineWorker:
    def __init__(self, worker, *, clock=perf_counter):
        self.worker = worker
        self.clock = clock
        self.latencies = []
        self.timeouts = 0
        self.errors = 0

    def __getattr__(self, name):
        return getattr(self.worker, name)

    async def act(self, observation, timeout_s):
        deadline = min(float(timeout_s), DEADLINE_S)
        started = self.clock()
        try:
            action = await asyncio.wait_for(self.worker.act(observation, timeout_s=deadline), timeout=deadline)
            elapsed = self.clock() - started
            if elapsed > deadline:
                raise TimeoutError("Action round trip exceeded its deadline")
        except TimeoutError:
            self.timeouts += 1
            raise
        except Exception:
            self.errors += 1
            raise
        self.latencies.append(elapsed * 1000)
        return action


def latency_summary(workers):
    values = [value for worker in workers for value in worker.latencies]
    return {"completed_actions": len(values), "timeouts": sum(w.timeouts for w in workers),
            "worker_errors": sum(w.errors for w in workers),
            "p50_ms": percentile(values, 50), "p95_ms": percentile(values, 95),
            "p99_ms": percentile(values, 99), "max_ms": max(values) if values else None,
            "includes_serialization_ipc": True, "includes_camera_rendering": False}


def assess(row):
    result, latency = row.get("result") or {}, row.get("latency") or {}
    reasons = []
    if row.get("error"):
        reasons.append("runner_error")
    if result.get("status") != "classified":
        reasons.append("not_classified")
    if result.get("termination_reason") != "completed_two_laps" or result.get("valid_laps", 0) < 2:
        reasons.append("two_clean_laps_required")
    lap = result.get("best_lap_s")
    if not isinstance(lap, (int, float)) or not math.isfinite(lap) or lap <= 0:
        reasons.append("missing_valid_lap_time")
    if result.get("collision") is True:
        reasons.append("collision")
    maximum = latency.get("max_ms")
    if (not latency.get("completed_actions") or not isinstance(maximum, (int, float))
            or not math.isfinite(maximum)):
        reasons.append("missing_action_latency")
    elif maximum > DEADLINE_S * 1000:
        reasons.append("action_deadline")
    if latency.get("timeouts", 0):
        reasons.append("action_timeout")
    if latency.get("worker_errors", 0):
        reasons.append("worker_error")
    return reasons


def summarize(rows, names, cases):
    """Incomplete/failed candidates cannot win by reporting only their fastest laps."""
    expected = set(cases)
    if not names or not expected or len(set(names)) != len(names) or len(expected) != len(cases):
        raise ValueError("Provide distinct candidates and nonempty, distinct evaluation cases")
    indexed = {name: {} for name in names}
    for row in rows:
        name, case = row["candidate"], (row["track"], row["seed"])
        if name not in indexed or case not in expected or case in indexed[name]:
            raise ValueError("Duplicate or unexpected benchmark case")
        indexed[name][case] = row
    report = {}
    eligible = []
    for name in names:
        measured = indexed[name]
        passed = sum(not assess(row) for row in measured.values())
        complete = len(measured) == len(expected)
        qualifies = complete and passed == len(expected)
        if qualifies:
            eligible.append(name)
        report[name] = {"scheduled_runs": len(expected), "completed_runs": len(measured),
                        "passed_runs": passed, "pass_fraction": passed / len(expected),
                        "eligible": qualifies,
                        "failures": [{"track": row["track"], "seed": row["seed"], "reasons": assess(row)}
                                     for row in measured.values() if assess(row)],
                        "missing": [{"track": track, "seed": seed} for track, seed in sorted(expected - measured.keys())]}
    for name in eligible:
        ratios = [indexed[name][case]["result"]["best_lap_s"] /
                  min(indexed[other][case]["result"]["best_lap_s"] for other in eligible)
                  for case in sorted(expected)]
        report[name]["mean_paired_lap_ratio"] = statistics.fmean(ratios)
    winner = min(eligible, key=lambda name: report[name]["mean_paired_lap_ratio"]) if eligible else None
    return {"candidate": winner, "candidates": report,
            "selection_rule": "All scheduled two-lap runs must pass; then minimize mean same-case lap ratio",
            "race_traffic_validated": False, "pit_stops_validated": False,
            "official_submission_validated": False}


def parse_candidates(values):
    candidates = []
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not path:
            raise ValueError("Use --candidate NAME=/path/to/weights with a simple unique NAME")
        candidates.append({"name": name, "weights": str(Path(path).expanduser().resolve())})
    if len({row["name"] for row in candidates}) != len(candidates):
        raise ValueError("Candidate names must be distinct")
    return candidates


async def run(plan, output):
    scoring = Path(plan["scoring"])
    if not (scoring / "simulation/grand_prix/time_trial.py").is_file():
        raise FileNotFoundError("Full organizer scoring checkout is missing; use --plan-only until access is granted")
    # Import only when executing a real run. Planning/summarizing needs no simulator.
    sys.path.insert(0, str(scoring))
    # The worker is a separate process; sys.path changes alone do not reach it.
    previous_pythonpath = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(scoring) + (os.pathsep + previous_pythonpath if previous_pythonpath else "")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from simulation.grand_prix.client import local_worker
    from simulation.grand_prix.time_trial import TimeTrialConfig, run_phase_with_factory

    source = Path(plan["source"])
    source_state = tree_digest(source, source=True)
    weight_state = {row["name"]: tree_digest(row["weights"]) for row in plan["candidates"]}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    write_json(output / "provenance.json", {"source": source_state, "weights": weight_state,
                                           "python": sys.version, "platform": platform.platform()})
    rows = []
    names = [row["name"] for row in plan["candidates"]]
    cases = [(track, seed) for track in plan["tracks"] for seed in plan["seeds"]]
    for case_index, (track, seed) in enumerate(cases):
        # Rotate evaluation order to avoid always running one candidate cold/first.
        candidates = plan["candidates"]
        offset = case_index % len(candidates)
        for candidate in candidates[offset:] + candidates[:offset]:
            name, weights = candidate["name"], Path(candidate["weights"])
            if tree_digest(source, source=True) != source_state or tree_digest(weights) != weight_state[name]:
                raise RuntimeError("Source or weights changed during evaluation; rerun with frozen inputs")
            workers = []

            def factory():
                worker = DeadlineWorker(local_worker(plan["entry_point"], weights, cwd=source, source_only=True))
                workers.append(worker)
                return worker

            row = {"candidate": name, "track": track, "seed": seed}
            try:
                config = TimeTrialConfig.grand_prix(map_name=track, seed=seed)
                result = await run_phase_with_factory(factory, config, "official", name)
                row["result"] = result.to_dict()
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            row["latency"] = latency_summary(workers)
            if tree_digest(source, source=True) != source_state or tree_digest(weights) != weight_state[name]:
                row["error"] = "Inputs changed during this run; result invalid"
            row["rejection_reasons"] = assess(row)
            rows.append(row)
            write_json(output / f"{name}-{track}-{seed}.json", row)
            report = {"kind": "real_circuit_comparison", "plan": plan, "runs": rows,
                      **summarize(rows, names, cases)}
            write_json(output / "comparison.json", report)
            print(json.dumps({"candidate": name, "track": track, "seed": seed,
                              "rejection_reasons": row["rejection_reasons"], "latency": row["latency"]}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--scoring", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True, metavar="NAME=WEIGHTS")
    parser.add_argument("--entry-point", default="driver:Drive")
    parser.add_argument("--track", choices=PUBLIC_TRACKS, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-only", action="store_true", help="print the run matrix without importing the simulator")
    args = parser.parse_args()
    try:
        candidates = parse_candidates(args.candidate)
        tracks, seeds = args.track or ["Spielberg"], args.seed or [7001, 7002, 7003]
        if min(seeds) < 0 or len(set(seeds)) != len(seeds) or len(set(tracks)) != len(tracks):
            raise ValueError("Use distinct tracks and distinct nonnegative seeds")
        plan = {"source": str(args.source.expanduser().resolve()), "scoring": str(args.scoring.expanduser().resolve()),
                "entry_point": args.entry_point, "candidates": candidates, "tracks": tracks, "seeds": seeds,
                "deadline_ms": DEADLINE_S * 1000, "scheduled_runs": len(candidates) * len(tracks) * len(seeds),
                "seed_note": "Choose evaluation seeds absent from data generation; this plan does not verify that."}
        if args.plan_only:
            print(json.dumps(plan, indent=2))
            return 0
        if args.output is None:
            parser.error("--output is required for an actual benchmark")
        report = asyncio.run(run(plan, args.output.resolve()))
        print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))
        return 0 if report["candidate"] else 2
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.exit(1, f"Benchmark could not complete: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
