"""Extract pre-incident control evidence from downloaded JSON/JSONL replays."""
import argparse
from collections import deque
import gzip
import hashlib
import json
import math
from pathlib import Path


def read_rows(path):
    raw = Path(path).read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8")
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(document, list):
        return document
    if isinstance(document, dict) and isinstance(document.get("ticks"), list):
        return [{**{k:v for k,v in document.items() if k != "ticks"}, "type":"meta"}, *document["ticks"]]
    return [document]


def audit(path, *, expected_track=None, before_s=2.):
    rows = read_rows(path)
    metadata = next((r for r in rows if r.get("type") == "meta"), {})
    if expected_track is not None and metadata.get("track") != expected_track:
        raise ValueError("Replay track does not match the requested incident; refusing to mix rounds")
    ticks = [r for r in rows if r.get("type") == "tick" or "sim_time_s" in r and "requested" in r]
    if any(not isinstance(r.get("sim_time_s"), (int, float)) or not math.isfinite(r["sim_time_s"]) for r in ticks):
        raise ValueError("Replay has invalid simulation timestamps")
    ticks.sort(key=lambda r:(str(r.get("stage", "unknown")), r["sim_time_s"]))
    keys = ("stage", "tick", "sim_time_s", "speed_mps", "actual_steering_rad", "lateral_speed_mps",
            "yaw_rate_rad_s", "slip_angle_rad", "requested", "applied", "policy_latency_ms",
            "track_limit_strikes", "offtrack", "collision", "damage_fraction", "grip_fraction", "pit", "rivals")
    incidents = []
    previous = {}
    window = deque()
    stage = None
    for row in ticks:
        if row.get("stage", "unknown") != stage:
            stage = row.get("stage", "unknown")
            previous = {}
            window.clear()
        window.append(row)
        while window[0]['sim_time_s'] < row['sim_time_s']-before_s:
            window.popleft()
        kinds = []
        if row.get("collision") and not previous.get("collision"):
            kinds.append("collision")
        if row.get("offtrack") and not previous.get("offtrack"):
            kinds.append("offtrack_entry")
        if (row.get("track_limit_strikes") or 0) > (previous.get("track_limit_strikes") or 0):
            kinds.append("new_track_limit_strike")
        latency = row.get("policy_latency_ms")
        if isinstance(latency, (int,float)) and latency >= 50:
            kinds.append("measured_reply_at_or_above_50ms")
        if kinds:
            preceding = list(window)[:-1]
            incidents.append(dict(kinds=kinds, stage=stage, sim_time_s=row["sim_time_s"],
                preceding_late_samples=sum(isinstance(r.get("policy_latency_ms"),(int,float)) and r["policy_latency_ms"]>=50 for r in preceding),
                samples=[{key:r[key] for key in keys if key in r} for r in window]))
        previous = row
    return dict(schema=1, source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        metadata=metadata, tick_samples=len(ticks), incidents=incidents,
        sample_evidence_available=bool(ticks),
        missing_evidence_reason=None if ticks else "No per-tick telemetry in this file; zero extracted events does not mean a clean run",
        exact_code_revision_verified=False, causal_diagnosis_established=False,
        note="Temporal evidence only. Confirm receipt and stage before attributing any incident to a revision.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-track")
    p.add_argument("--before-seconds", type=float, default=2.)
    a = p.parse_args()
    if not 0 < a.before_seconds <= 30:
        p.error("Use a window of at most 30 seconds")
    report = audit(a.replay, expected_track=a.expected_track, before_s=a.before_seconds)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(track=report['metadata'].get('track'), ticks=report['tick_samples'], incidents=len(report['incidents']))))


if __name__ == "__main__":
    main()
