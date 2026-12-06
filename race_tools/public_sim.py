"""Reproducible practice comparisons for the public CPU-camera simulator."""

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
from time import perf_counter, perf_counter_ns

from .benchmark import PUBLIC_TRACKS, parse_candidates, percentile, tree_digest, write_json


def simulator_info():
    from simulation.grand_prix import time_trial
    import f1tenth_gym
    distribution = importlib.metadata.distribution("cognition-grand-prix-sim")
    direct = json.loads(distribution.read_text("direct_url.json") or "{}")
    files = {}
    for root in (Path(time_trial.__file__).parent.parent, Path(f1tenth_gym.__file__).parent):
        for path in sorted(root.rglob("*.py")):
            files[f"{root.name}/{path.relative_to(root)}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"package": distribution.metadata["Name"], "version": distribution.version,
        "commit": direct.get("vcs_info", {}).get("commit_id"),
        "python_source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "camera_shape": [120, 160, 3], "camera_backend": "public_cpu",
        "godot_camera": False, "opponents": False, "pit_stops": False, "tyre_strategy": False}


def run_lap(request):
    """One fresh driver/process per case; policy timing excludes rendering and IPC."""
    from simulation.grand_prix.cli import load_driver
    from simulation.grand_prix.circuits import TRACKS_ROOT
    from simulation.grand_prix.time_trial import TimeTrialConfig, run_lap as simulate
    from PIL import Image

    output = Path(request["output"])
    output.mkdir(parents=True, exist_ok=False)
    source, weights = Path(request["source"]), Path(request["weights"])
    driver = load_driver(source, request["entry_point"], weights)
    times, frame_shapes = [], set()
    last_frame = None
    errors = 0

    def measured(observation):
        nonlocal last_frame, errors
        frame_shapes.add(tuple(observation.frame.shape))
        last_frame = observation.frame.copy()
        if not times:
            Image.fromarray(last_frame).save(output / "first-frame.png")
        start = perf_counter_ns()
        try:
            return driver(observation)
        except Exception:
            errors += 1
            raise
        finally:
            times.append((perf_counter_ns() - start) / 1e6)

    row = {"candidate": request["candidate"], "track": request["track"], "seed": request["seed"],
           "simulator": simulator_info()}
    started = perf_counter()
    try:
        row["result"] = simulate(measured, TimeTrialConfig(map_name=request["track"],
            seed=request["seed"], camera_seed=request["seed"]), cutoff_s=request["cutoff_s"])
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    finally:
        if last_frame is not None:
            Image.fromarray(last_frame).save(output / "last-frame.png")
    asset_hash = hashlib.sha256()
    for path in sorted((TRACKS_ROOT / request["track"]).iterdir()):
        if path.is_file():
            asset_hash.update(path.name.encode())
            asset_hash.update(path.read_bytes())
    row.update(wall_seconds=perf_counter() - started, map_sha256=asset_hash.hexdigest(),
        frame_shapes=[list(shape) for shape in sorted(frame_shapes)],
        latency={"completed_actions": len(times) - errors, "errors": errors,
            "p50_ms": percentile(times, 50), "p99_ms": percentile(times, 99),
            "max_ms": max(times) if times else None, "over_50ms": sum(value >= 50 for value in times),
            "includes_serialization_ipc": False, "includes_camera_rendering": False,
            "deadline_enforced_by_simulator": False},
        scope="public_cpu_camera_practice_only", official_submission_validated=False)
    write_json(output / "lap.json", row)
    return row


def assess(row):
    result, latency = row.get("result") or {}, row.get("latency") or {}
    reasons = []
    if row.get("error"):
        reasons.append("practice_runner_error")
    if result.get("valid") is not True or result.get("reason") != "completed" or result.get("laps") != 1:
        reasons.append("practice_" + str(result.get("reason", "incomplete_lap")))
    if result.get("track_limit_excursions") != 0:
        reasons.append("practice_track_limits")
    if result.get("track") != row.get("track"):
        reasons.append("practice_track_mismatch")
    lap = result.get("lap_time_s")
    if type(lap) not in (int, float) or not math.isfinite(lap) or lap <= 0:
        reasons.append("practice_missing_lap_time")
    maximum = latency.get("max_ms")
    if (not latency.get("completed_actions") or type(maximum) not in (int, float)
            or not math.isfinite(maximum) or not 0 <= maximum < 50
            or latency.get("over_50ms") != 0 or latency.get("errors") != 0):
        reasons.append("practice_policy_latency")
    if row.get("frame_shapes") != [[120, 160, 3]]:
        reasons.append("unexpected_practice_camera")
    return reasons


def summarize(rows, plan):
    validate_plan(plan)
    names = [row["name"] for row in plan["candidates"]]
    cases = {(track, seed) for track in plan["tracks"] for seed in plan["seeds"]}
    indexed = {name: {} for name in names}
    for row in rows:
        name, case = row["candidate"], (row["track"], row["seed"])
        if name not in indexed or case not in cases or case in indexed[name]:
            raise ValueError("Unexpected or duplicate public practice result")
        indexed[name][case] = row
    reports = {}
    for name, measured in indexed.items():
        passed = sum(not assess(row) for row in measured.values())
        reports[name] = {"scheduled_runs": len(cases), "completed_runs": len(measured), "passed_runs": passed,
            "eligible": passed == len(cases) and len(measured) == len(cases),
            "failures": [{"track": row["track"], "seed": row["seed"], "reasons": assess(row)}
                         for row in measured.values() if assess(row)]}
    eligible = [name for name in names if reports[name]["eligible"]]
    for name in eligible:
        ratios = [indexed[name][case]["result"]["lap_time_s"] /
                  min(indexed[other][case]["result"]["lap_time_s"] for other in eligible) for case in sorted(cases)]
        reports[name]["mean_paired_lap_ratio"] = sum(ratios) / len(ratios)
    return {"candidate": min(eligible, key=lambda name: reports[name]["mean_paired_lap_ratio"]) if eligible else None,
        "candidates": reports, "selection_rule": "Every public practice lap must pass; then minimize paired lap ratio",
        "scope": "public_cpu_camera_practice_only", "competition_camera_validated": False,
        "race_traffic_validated": False, "pit_stops_validated": False, "official_submission_validated": False}


def validate_plan(plan):
    names = [row["name"] for row in plan["candidates"]]
    if not names or len(names) != len(set(names)):
        raise ValueError("Provide distinct nonempty practice candidates")
    for row in plan["candidates"]:
        parse_candidates([f"{row['name']}={row['weights']}"])
    for name, allowed in (("tracks", PUBLIC_TRACKS),):
        if not plan[name] or len(set(plan[name])) != len(plan[name]) or any(value not in allowed for value in plan[name]):
            raise ValueError("Choose distinct public tracks")
    if (not plan["seeds"] or len(set(plan["seeds"])) != len(plan["seeds"])
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in plan["seeds"])):
        raise ValueError("Use distinct nonnegative seeds")
    for name, maximum in (("cutoff_s", 600), ("wall_timeout_s", 3600)):
        if type(plan[name]) not in (int, float) or not math.isfinite(plan[name]) or not 0 < plan[name] <= maximum:
            raise ValueError(f"Invalid {name}")
    return plan


def compare(plan, output):
    from apex.rsi_jobs import Stopped, run_job
    validate_plan(plan)
    output, source = Path(output).resolve(), Path(plan["source"]).resolve()
    source_hash = tree_digest(source, source=True)
    weights_hash = {row["name"]: tree_digest(row["weights"]) for row in plan["candidates"]}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    write_json(output / "provenance.json", {"source": source_hash, "weights": weights_hash})
    rows = []
    cases = [(track, seed) for track in plan["tracks"] for seed in plan["seeds"]]
    for index, (track, seed) in enumerate(cases):
        candidates = plan["candidates"]
        offset = index % len(candidates)
        for candidate in candidates[offset:] + candidates[:offset]:
            name = candidate["name"]
            if tree_digest(source, source=True) != source_hash or tree_digest(candidate["weights"]) != weights_hash[name]:
                raise RuntimeError("Inputs changed during public practice; rerun with frozen files")
            case_dir = output / f"{name}-{track}-{seed}"
            request = {"action": "practice_lap", "source": str(source), "weights": candidate["weights"],
                "entry_point": plan["entry_point"], "candidate": name, "track": track, "seed": seed,
                "cutoff_s": plan["cutoff_s"], "output": str(case_dir / "lap")}
            try:
                row = run_job(request, case_dir, source=source, timeout=plan["wall_timeout_s"],
                    stop_file=output / "STOP", python_executable=plan["python"])
            except Stopped:
                raise
            except (OSError, ValueError, RuntimeError, TimeoutError) as error:
                row = {"candidate": name, "track": track, "seed": seed, "error": f"{type(error).__name__}: {error}"}
            if tree_digest(source, source=True) != source_hash or tree_digest(candidate["weights"]) != weights_hash[name]:
                row["error"] = "Inputs changed during this public practice lap"
            row["rejection_reasons"] = assess(row)
            rows.append(row)
            report = {"kind": "public_practice_comparison", "plan": plan, "runs": rows, **summarize(rows, plan)}
            write_json(output / "comparison.json", report)
            print(json.dumps({"candidate": name, "track": track, "seed": seed,
                "result": row.get("result"), "rejection_reasons": row["rejection_reasons"]}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--candidate", action="append", required=True, metavar="NAME=WEIGHTS")
    parser.add_argument("--entry-point", default="driver:Drive")
    parser.add_argument("--track", type=str.title, choices=PUBLIC_TRACKS, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--sim-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--cutoff", type=float, default=240)
    parser.add_argument("--wall-timeout", type=float, default=180)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    try:
        plan = validate_plan({"source": str(args.source.expanduser().resolve()), "candidates": parse_candidates(args.candidate),
            "entry_point": args.entry_point, "tracks": args.track or ["Spielberg"], "seeds": args.seed or [7001, 7002, 7003],
            "python": str(args.sim_python.expanduser().absolute()), "cutoff_s": args.cutoff, "wall_timeout_s": args.wall_timeout})
        if args.plan_only:
            print(json.dumps(plan, indent=2))
            return 0
        if args.output is None:
            parser.error("--output is required to run practice")
        report = compare(plan, args.output)
        print(json.dumps({key: value for key, value in report.items() if key != "runs"}, indent=2))
        return 0 if report["candidate"] else 2
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.exit(1, f"Public practice could not complete: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
