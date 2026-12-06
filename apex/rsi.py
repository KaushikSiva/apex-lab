"""Resumable train → evaluate → propose loop for tiny CNN and pretrained ResNet."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import time

from .data import digest
from .rsi_jobs import Stopped, run_job
from .rsi_search import (baseline, key, latency_rejections, parent_trial, propose,
                         track_decision, validate_experiment)
from race_tools.benchmark import PUBLIC_TRACKS, tree_digest, write_json

ROOT = Path(__file__).resolve().parents[1]


class IntegrityError(RuntimeError):
    pass


def validate_settings(settings):
    s = settings
    integer_bounds = {"max_trials": (1, 100), "initial_epochs": (1, 100), "max_epochs": (1, 100),
                      "patience": (1, 100), "latency_steps": (10, 10000)}
    for name, (low, high) in integer_bounds.items():
        if type(s[name]) is not int or not low <= s[name] <= high:
            raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    for name, low, high in (("max_minutes", 0.01, 2160), ("trial_minutes", 0.01, 120),
                           ("min_improvement", 0, 0.5), ("max_regression", 0, 0.5)):
        if type(s[name]) not in (int, float) or not math.isfinite(s[name]) or not low <= s[name] <= high:
            raise ValueError(f"Invalid {name}")
    if s["initial_epochs"] > s["max_epochs"]:
        raise ValueError("Initial epochs cannot exceed max epochs")
    if (not s["architectures"] or len(set(s["architectures"])) != len(s["architectures"])
            or any(name not in ("resnet", "tiny") for name in s["architectures"])):
        raise ValueError("Select distinct resnet/tiny architectures")
    if s["mode"] not in ("offline", "track") or s["device"] not in ("cuda", "mps", "cpu"):
        raise ValueError("Invalid mode or device")
    if not isinstance(s["validation_track"], str) or not s["validation_track"]:
        raise ValueError("Specify a whole validation circuit")
    if type(s["smoke"]) is not bool or type(s["cache"]) is not bool:
        raise ValueError("Smoke/cache settings must be booleans")
    if s["smoke"] and s["mode"] != "offline":
        raise ValueError("Synthetic smoke runs must use offline mode")
    if s["mode"] == "track" and not s["scoring"]:
        raise ValueError("Track mode requires --scoring; use --mode offline explicitly without a simulator")
    if s.get("practice_python"):
        cutoff = s.get("practice_cutoff", 240)
        if type(cutoff) not in (int, float) or not math.isfinite(cutoff) or not 0 < cutoff <= 600:
            raise ValueError("Practice cutoff must be finite and in (0, 600]")
    if (not s["tracks"] or len(set(s["tracks"])) != len(s["tracks"])
            or any(track not in PUBLIC_TRACKS for track in s["tracks"])):
        raise ValueError("Select distinct supported evaluation tracks")
    if (not s["seeds"] or len(set(s["seeds"])) != len(s["seeds"])
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in s["seeds"])):
        raise ValueError("Select distinct nonnegative evaluation seeds")
    if s["proposer"] not in ("adaptive", "modal"):
        raise ValueError("Choose adaptive or modal proposer")
    if s["proposer"] == "modal":
        from urllib.parse import urlparse
        endpoint = urlparse(s["model_url"] or "")
        if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username or endpoint.password
                or not s["model_name"]):
            raise ValueError("Modal needs --model-url HTTPS_URL and --model-name NAME, without URL credentials")
    for name in s["architectures"]:
        baseline(name, s)
    return s


def description(settings):
    return {"kind": "bounded_adaptive_research", "settings": settings,
        "steps": ["snapshot source and verify data/device", "prepare architecture-specific caches",
                  "train and export candidate", "check contiguous and gapped latency",
                  *(["record public-camera practice diagnostics"] if settings.get("practice_python") else []),
                  "evaluate paired real tracks" if settings["mode"] == "track" else "rank held-out validation",
                  "retain best verified artifact", "propose a new configuration from measured evidence", "repeat within budget"],
        "will_start_cloud_resources": False, "will_submit": False, "will_edit_source": False,
        "uses_model_api": settings["proposer"] == "modal", "official_test_evaluated": False,
        "traffic_and_pit_validation_required": True}


def snapshot(source, destination):
    state = tree_digest(source, source=True)
    destination.mkdir()
    for name in state["files"]:
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, path)
    if tree_digest(destination, source=True) != state or tree_digest(source, source=True) != state:
        raise RuntimeError("Source changed during snapshot creation")
    return state


class Loop:
    def __init__(self, output, settings=None, *, resume=False, max_trials=None, max_minutes=None):
        self.output = Path(output).expanduser().resolve()
        self.settings = settings
        self.resume = resume
        self.extensions = {"max_trials": max_trials, "max_minutes": max_minutes}
        self.state = None
        self.last_heartbeat = 0

    def record(self, **changes):
        self.state.update(changes)
        self.state["used_seconds"] = self.previous_used + time.monotonic() - self.started
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        write_json(self.output / "state.json", self.state)

    def heartbeat(self):
        if time.monotonic() - self.last_heartbeat > 1:
            self.record()
            self.last_heartbeat = time.monotonic()

    def remaining(self):
        return self.settings["max_minutes"] * 60 - self.previous_used - (time.monotonic() - self.started)

    def job(self, request, *, seconds=None):
        if (self.output / "STOP").exists():
            raise Stopped("Remove STOP before resuming")
        self.state["jobs"] += 1
        self.record(phase=request["action"])
        directory = self.output / "jobs" / f"{self.state['jobs']:05d}-{request['action']}"
        print(json.dumps({"phase": request["action"], "job": str(directory),
                          "remaining_seconds": round(self.remaining(), 1)}), flush=True)
        return run_job(request, directory, source=self.output / "source",
            timeout=min(self.remaining(), self.settings["trial_minutes"] * 60 if seconds is None else seconds),
            stop_file=self.output / "STOP", lock_fd=self.lock.fileno(), heartbeat=self.heartbeat,
            python_executable=self.settings.get("practice_python")
                if request["action"] in ("practice_probe", "public_practice") else None)

    def verify_artifacts(self):
        if tree_digest(self.output / "source", source=True) != self.state["source"]:
            raise IntegrityError("Frozen source changed; start a new research run")
        if tree_digest(ROOT, source=True) != self.state["source"]:
            raise IntegrityError("Controller source changed; start a new run instead of mixing implementations")
        for row in self.state["trials"]:
            training = row.get("training")
            if training and digest(Path(training["weights"]) / training["checkpoint"]) != training["weights_sha256"]:
                raise IntegrityError(f"Saved weights changed for {row['id']}")

    def preflight(self):
        s = self.settings
        manifest = json.loads((Path(s["data"]) / "manifest.json").read_text())
        if manifest.get("preprocessing"):
            raise ValueError("RSI expects the verified raw dataset and builds separate caches for each architecture")
        if s["smoke"] and manifest.get("renderer") != "synthetic":
            raise ValueError("--smoke is reserved for explicitly synthetic data")
        if s["mode"] == "track" or s.get("practice_python"):
            test_names = set(manifest["split"]["test"]["shards"])
            test_tracks = {row["map"] for row in manifest["shards"] if row["path"] in test_names}
            if test_tracks.intersection(s["tracks"]):
                raise ValueError("RSI cannot tune on official test circuits; choose training/validation tracks")
        if s["mode"] == "track":
            if not (Path(s["scoring"]) / "simulation/grand_prix/time_trial.py").is_file():
                raise FileNotFoundError("Organizer scoring checkout is unavailable; track mode cannot promote a champion")
        if s.get("practice_python"):
            info = self.job({"action": "practice_probe"})
            if self.state.get("practice_simulator") and self.state["practice_simulator"] != info:
                raise IntegrityError("Public simulator changed; start a new research run")
            self.record(practice_simulator=info)
        result = self.job({"action": "preflight", "data": s["data"], "validation_track": s["validation_track"],
                           "device": s["device"], "smoke": s["smoke"]})
        if self.state.get("data") and self.state["data"] != result["data"]:
            raise RuntimeError("Dataset provenance changed; use a new research run")
        self.record(data=result["data"], hardware=result["hardware"])
        for architecture in s["architectures"]:
            if architecture in self.state["caches"]:
                cache = self.state["caches"][architecture]
                if digest(Path(cache["path"]) / "manifest.json") != cache["manifest_sha256"]:
                    raise RuntimeError("Training cache manifest changed")
                continue
            data = Path(s["data"])
            if s["cache"] and not s["smoke"]:
                # A crashed cache job may leave a staging directory; never treat it as verified.
                data = self.output / "caches" / f"{architecture}-{self.state['jobs'] + 1:05d}"
                self.job({"action": "cache", "data": s["data"], "output": str(data), "architecture": architecture})
            self.state["caches"][architecture] = {"path": str(data), "manifest_sha256": digest(data / "manifest.json")}
            self.record()

    def pointers(self):
        for field, filename in (("best_offline", "best-offline.json"), ("champion", "champion.json")):
            if not self.state[field]:
                continue
            row = next(row for row in self.state["trials"] if row["id"] == self.state[field])
            write_json(self.output / filename, {"trial": row["id"], "experiment": row["experiment"],
                "weights": row["training"]["weights"], "weights_sha256": row["training"]["weights_sha256"],
                "checkpoint": row["training"]["checkpoint"], "source": str(self.output / "source"),
                "source_sha256": self.state["source"]["sha256"],
                "evidence": "paired_solo_track_validation" if field == "champion" else "offline_validation_only",
                "synthetic": self.settings["smoke"], "race_traffic_validated": False,
                "pit_stops_validated": False, "official_submission_validated": False})

    def proposal(self):
        candidate, parent = propose(self.state, self.settings)
        metadata = {"provider": "adaptive", "parent": parent}
        # Establish both baselines before involving the optional external proposer.
        if self.settings["proposer"] == "modal" and len(self.state["trials"]) >= len(self.settings["architectures"]):
            evidence = {"mode": self.settings["mode"], "champion": self.state["champion"],
                "best_offline": self.state["best_offline"], "parent": parent,
                "trials": [{k: v for k, v in row.items() if k in ("id", "experiment", "status", "rejection_reasons",
                    "paired_ratios", "track_pass_fraction", "error")}
                    | {"validation": row.get("training", {}).get("best_validation"),
                       "latency": row.get("training", {}).get("latency")} for row in self.state["trials"][-20:]]}
            try:
                response = self.job({"action": "propose", "settings": self.settings, "evidence": evidence}, seconds=50)
                proposed = validate_experiment(response["experiment"], self.settings["max_epochs"])
                if proposed["architecture"] not in self.settings["architectures"]:
                    raise ValueError("Model proposed a disabled architecture")
                if key(proposed) in {key(row["experiment"]) for row in self.state["trials"]}:
                    raise ValueError("Model repeated an already attempted configuration")
                candidate = proposed
                metadata.update({k: response[k] for k in ("provider", "model", "usage")})
            except (ValueError, RuntimeError, TimeoutError) as error:
                if isinstance(error, Stopped):
                    raise
                metadata["fallback_reason"] = str(error)
        return candidate, metadata

    def trial(self, row):
        s = self.settings
        started = time.monotonic()
        def time_left():
            return s["trial_minutes"] * 60 - (time.monotonic() - started)
        row["attempts"] = row.get("attempts", 0) + 1
        row.update(status="running", rejection_reasons=[])
        self.record(active_trial=row["id"])
        previous_best = self.state["champion"] if s["mode"] == "track" else self.state["best_offline"]
        try:
            attempt = self.output / "trials" / row["id"] / f"attempt-{row['attempts']}"
            if not row.get("training"):
                row["training"] = self.job({"action": "train", "experiment": row["experiment"],
                    "max_epochs": s["max_epochs"], "data": self.state["caches"][row["experiment"]["architecture"]]["path"],
                    "output": str(attempt / "training"), "validation_track": s["validation_track"],
                    "device": s["device"], "smoke": s["smoke"], "latency_steps": s["latency_steps"]}, seconds=time_left())
                self.record()
            self.verify_artifacts()
            row["rejection_reasons"] = latency_rejections(row["training"])
            if row["rejection_reasons"]:
                row["status"] = "rejected"
            else:
                if s.get("practice_python"):
                    plan = {"source": str(self.output / "source"), "entry_point": "driver:Drive",
                        "candidates": [{"name": row["id"], "weights": row["training"]["weights"]}],
                        "tracks": s["tracks"], "seeds": s["seeds"], "python": s["practice_python"],
                        "cutoff_s": s.get("practice_cutoff", 240), "wall_timeout_s": min(180, max(1, time_left()))}
                    try:
                        practice = self.job({"action": "public_practice", "plan": plan,
                            "output": str(attempt / "public-practice")}, seconds=time_left())
                        if practice.get("plan") != plan or practice.get("scope") != "public_cpu_camera_practice_only":
                            raise ValueError("Unexpected public practice evidence")
                        row["public_practice"] = {"report": str(attempt / "public-practice/comparison.json"),
                            "results": practice["candidates"], "scope": practice["scope"],
                            "used_for_promotion": False, "competition_camera_validated": False}
                    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
                        if isinstance(error, Stopped):
                            raise
                        row["public_practice"] = {"error": str(error), "used_for_promotion": False}
                    self.verify_artifacts()
                    self.record()
                best_id = self.state["best_offline"]
                best = next((item for item in self.state["trials"] if item["id"] == best_id), None)
                if best is None or row["training"]["selection_score"] < best["training"]["selection_score"] * (1 - s["min_improvement"]):
                    self.state["best_offline"] = row["id"]
                if s["mode"] == "track":
                    incumbent = self.state["champion"]
                    if incumbent == row["id"]:
                        incumbent = None  # Recover an interrupt immediately after promotion.
                    names = [name for name in (incumbent, row["id"]) if name]
                    candidates = [{"name": name, "weights": next(item for item in self.state["trials"]
                        if item["id"] == name)["training"]["weights"]} for name in names]
                    plan = {"source": str(self.output / "source"), "scoring": s["scoring"],
                        "entry_point": "driver:Drive", "candidates": candidates, "tracks": s["tracks"],
                        "seeds": s["seeds"], "deadline_ms": 50}
                    report = self.job({"action": "evaluate", "plan": plan, "output": str(attempt / "evaluation")},
                                      seconds=time_left())
                    if report.get("plan") != plan:
                        raise ValueError("Evaluator changed the fixed comparison plan")
                    promote, reasons, passed, ratios = track_decision(report, row["id"], incumbent,
                        min_improvement=s["min_improvement"], max_regression=s["max_regression"])
                    row.update(rejection_reasons=reasons, track_pass_fraction=passed, paired_ratios=ratios,
                               comparison=str(attempt / "evaluation/comparison.json"))
                    self.verify_artifacts()
                    if promote:
                        self.state["champion"] = row["id"]
                row["status"] = "rejected" if row["rejection_reasons"] else "completed"
        except (KeyboardInterrupt, Stopped):
            row["status"] = "interrupted"
            self.record(status="stopped", phase="interrupted")
            raise
        except IntegrityError as error:
            row.update(status="failed", error=str(error))
            raise
        except Exception as error:
            row.update(status="failed", error=f"{type(error).__name__}: {error}")
        selected = self.state["champion"] if s["mode"] == "track" else self.state["best_offline"]
        row["attempt_seconds"] = time.monotonic() - started
        improved = selected != previous_best
        self.state["stale_trials"] = 0 if improved else self.state["stale_trials"] + 1
        if improved:
            self.state["promotions"].append({"from": previous_best, "to": selected, "mode": s["mode"]})
        self.record(active_trial=None)
        self.pointers()
        print(json.dumps({"trial": row["id"], "status": row["status"], "improved": improved,
            "best_offline": self.state["best_offline"], "champion": self.state["champion"],
            "rejection_reasons": row["rejection_reasons"], "public_practice": row.get("public_practice"),
            "error": row.get("error")}), flush=True)

    def run(self):
        if self.resume:
            if not (self.output / "state.json").is_file():
                raise FileNotFoundError("No resumable state.json at that path")
        else:
            validate_settings(self.settings)
            data = Path(self.settings["data"])
            if self.output.is_relative_to(data) or data.is_relative_to(self.output):
                raise ValueError("Keep the research output and raw dataset in separate directories")
            if self.output.is_relative_to(ROOT) and not any(self.output.is_relative_to(ROOT / name) for name in ("artifacts", "runs")):
                raise ValueError("Store local research under artifacts/ or runs/, or outside the source checkout")
            self.output.mkdir(parents=True, exist_ok=False)
        with (self.output / ".lock").open("a+") as self.lock:
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another controller or worker is using this research directory") from None
            self.started = time.monotonic()
            if self.resume:
                self.state = json.loads((self.output / "state.json").read_text())
                self.settings = dict(self.state["settings"])
                for name, value in self.extensions.items():
                    if value is not None:
                        self.settings[name] = value
                validate_settings(self.settings)
                self.previous_used = self.state["used_seconds"]
                self.verify_artifacts()
                for row in self.state["trials"]:
                    if row["status"] in ("running", "queued"):
                        row["status"] = "interrupted"
            else:
                self.previous_used = 0
                source = snapshot(ROOT, self.output / "source")
                self.state = {"schema": 1, "source": source, "trials": [], "caches": {}, "jobs": 0,
                    "best_offline": None, "champion": None, "promotions": [], "stale_trials": 0,
                    "created_at": datetime.now(timezone.utc).isoformat(), "used_seconds": 0,
                    "race_traffic_validated": False, "pit_stops_validated": False, "submitted": False}
            self.record(settings=self.settings, status="running", phase="preflight", error=None)
            try:
                if (self.output / "STOP").exists():
                    raise Stopped("Remove STOP before resuming")
                if self.remaining() <= 0:
                    self.record(status="budget_exhausted", phase="finished")
                    return self.state
                self.preflight()
                self.pointers()
                while self.remaining() > 0:
                    if len(self.state["trials"]) > self.settings["max_trials"]:
                        self.record(status="trial_limit", phase="finished")
                        break
                    pending = next((row for row in self.state["trials"] if row["status"] == "interrupted"), None)
                    if pending is None:
                        if len(self.state["trials"]) >= self.settings["max_trials"]:
                            self.record(status="trial_limit", phase="finished")
                            break
                        if self.state["stale_trials"] >= self.settings["patience"]:
                            self.record(status="plateau", phase="finished")
                            break
                        experiment, metadata = self.proposal()
                        if experiment is None:
                            self.record(status="search_exhausted", phase="finished")
                            break
                        pending = {"id": f"r{len(self.state['trials']) + 1:04d}-{experiment['architecture']}",
                            "experiment": experiment, "proposal": metadata, "parent": metadata["parent"],
                            "status": "queued", "attempts": 0}
                        self.state["trials"].append(pending)
                        self.record()
                    self.trial(pending)
                    recent = self.state["trials"][-3:]
                    if len(recent) == 3 and all(row["status"] == "failed" for row in recent):
                        self.record(status="repeated_failures", phase="finished")
                        break
                else:
                    self.record(status="budget_exhausted", phase="finished")
            except (KeyboardInterrupt, Stopped) as error:
                self.record(status="stopped", phase="interrupted", error=str(error))
            except Exception as error:
                self.record(status="budget_exhausted" if self.remaining() <= 0 else "failed",
                            error=f"{type(error).__name__}: {error}")
                raise
            finally:
                self.pointers()
                self.record()
            return self.state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="new research workspace")
    action.add_argument("--resume", type=Path, help="resume saved settings and completed trials")
    action.add_argument("--status", type=Path, help="show saved progress without running jobs")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--mode", choices=("track", "offline"))
    parser.add_argument("--scoring", type=Path)
    parser.add_argument("--practice-python", type=Path, help="optional public simulator Python; diagnostics only")
    parser.add_argument("--practice-cutoff", type=float, help="public practice simulated seconds per lap")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--validation-track")
    parser.add_argument("--architectures", nargs="+", choices=("resnet", "tiny"))
    parser.add_argument("--track", choices=PUBLIC_TRACKS, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--initial-epochs", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--max-trials", type=int)
    parser.add_argument("--max-minutes", type=float)
    parser.add_argument("--trial-minutes", type=float)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--latency-steps", type=int)
    parser.add_argument("--min-improvement", type=float)
    parser.add_argument("--max-regression", type=float)
    parser.add_argument("--proposer", choices=("adaptive", "modal"))
    parser.add_argument("--model-url")
    parser.add_argument("--model-name")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="explicit synthetic pipeline test; offline only")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.status:
            result = json.loads((args.status / "state.json").read_text())
        elif args.resume:
            excluded = {"resume", "max_trials", "max_minutes", "plan_only"}
            if any(value for name, value in vars(args).items() if name not in excluded):
                raise ValueError("Resume uses saved settings; only max-trials/max-minutes may be changed")
            if args.plan_only:
                raise ValueError("Use --status to inspect a saved run")
            result = Loop(args.resume, resume=True, max_trials=args.max_trials, max_minutes=args.max_minutes).run()
        else:
            if args.data is None:
                raise ValueError("A new run requires --data")
            def default(name, value):
                selected = getattr(args, name)
                return value if selected is None else selected
            settings = {"data": str(args.data.expanduser().resolve()),
                "scoring": str(args.scoring.expanduser().resolve()) if args.scoring else None,
                "practice_python": str(args.practice_python.expanduser().absolute()) if args.practice_python else None,
                "practice_cutoff": default("practice_cutoff", 240),
                "mode": default("mode", "track"), "device": default("device", "cuda"),
                "validation_track": default("validation_track", "Spa"),
                "architectures": default("architectures", ["resnet", "tiny"]),
                "tracks": default("track", ["Spielberg"]), "seeds": default("seed", [7001, 7002, 7003]),
                "initial_epochs": default("initial_epochs", 12), "max_epochs": default("max_epochs", 40),
                "max_trials": default("max_trials", 8), "max_minutes": default("max_minutes", 120),
                "trial_minutes": default("trial_minutes", 30), "patience": default("patience", 6),
                "latency_steps": default("latency_steps", 300), "min_improvement": default("min_improvement", 0.005),
                "max_regression": default("max_regression", 0.02), "proposer": default("proposer", "adaptive"),
                "model_url": args.model_url, "model_name": args.model_name, "cache": not args.no_cache, "smoke": args.smoke}
            validate_settings(settings)
            if args.plan_only:
                print(json.dumps(description(settings), indent=2))
                return 0
            result = Loop(args.output, settings).run()
        summary = {name: result.get(name) for name in ("status", "phase", "active_trial", "used_seconds",
            "best_offline", "champion", "stale_trials", "error")}
        summary["trials"] = [{key: row.get(key) for key in ("id", "status", "parent", "rejection_reasons", "public_practice")}
                             for row in result["trials"]]
        print(json.dumps(summary, indent=2))
        selected = "champion" if result["settings"]["mode"] == "track" else "best_offline"
        return 0 if result.get(selected) else 2
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"RSI could not complete: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
