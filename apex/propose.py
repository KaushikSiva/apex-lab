"""Ask a Modal Model API for bounded experiment configs, never executable code."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .data import digest
from .train import Config


def validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) != {"experiments"}:
        raise ValueError("Expected only an experiments list")
    rows = plan["experiments"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 4:
        raise ValueError("A proposal must contain 1–4 experiments")
    names = set()
    for row in rows:
        if set(row) != {"name", "hypothesis", "config"}:
            raise ValueError("Each experiment needs name, hypothesis and config")
        if not isinstance(row["name"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,59}", row["name"]):
            raise ValueError("Use short lowercase names with hyphens")
        if row["name"] in names:
            raise ValueError("Experiment names must be unique")
        names.add(row["name"])
        if not isinstance(row["hypothesis"], str) or not 1 <= len(row["hypothesis"]) <= 1000:
            raise ValueError("A short falsifiable hypothesis is required")
        config = Config(**row["config"])
        config.validate()
        row["config"] = asdict(config)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-url", required=True, help="Model API URL from Modal dashboard, including /v1")
    parser.add_argument("--model", required=True, help="Exact model name from Modal dashboard")
    args = parser.parse_args()
    if urlparse(args.base_url).scheme != "https":
        parser.error("The Model API URL must use HTTPS")
    token_id, token_secret = os.getenv("MODAL_PROXY_TOKEN_ID"), os.getenv("MODAL_PROXY_TOKEN_SECRET")
    if not token_id or not token_secret:
        parser.error("Set MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET in your shell")
    results = json.loads(args.results.read_text())
    prompt = ("You propose experiments for a camera-only racing imitation policy. Return only JSON with one key "
              "experiments: a list of 1 to 4 objects containing name, hypothesis and config. "
              "Names: lowercase letters/digits/hyphens, <=60 characters. Hypothesis <=1000 characters. "
              f"Config fields and defaults: {json.dumps(asdict(Config()))}. "
              "Bounds: integer seed>=0, epochs 1..100, batch_size 1..1024, learning_rate 0.000001..0.01, "
              "recovery_weight 1..10, temporal/augment booleans. "
              "Use measured validation and latency evidence. Never claim lap improvements from offline loss. "
              "Keep the official test circuit untouched. Suggest falsifiable follow-up ablations. "
              "Do not emit code or change the dataset, rules, model architecture, or spend limits.")
    payload = {"model": args.model, "messages": [{"role": "system", "content": prompt},
               {"role": "user", "content": json.dumps(results)}], "max_tokens": 2500}
    request = Request(args.base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json",
                               "Authorization": f"Bearer {token_id}.{token_secret}"})
    with urlopen(request, timeout=60) as response:
        result = json.load(response)
    plan = validate_plan(json.loads(result["choices"][0]["message"]["content"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(plan, indent=2) + "\n")
    metadata = {"provider": "Modal Model APIs", "model": args.model, "usage": result.get("usage"),
                "evidence_sha256": digest(args.results), "proposal_sha256": digest(args.output)}
    args.output.with_suffix(".provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Validated {len(plan['experiments'])} proposed experiments: {args.output}")


if __name__ == "__main__":
    main()
