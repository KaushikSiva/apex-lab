"""Single isolated RSI job. The controller owns deadlines and experiment policy."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import threading
import time

from race_tools.benchmark import write_json


def modal_proposal(request):
    """Optional configuration proposer using the existing Modal Model API contract."""
    from dataclasses import asdict
    from urllib.parse import urlparse
    from urllib.request import HTTPRedirectHandler, Request, build_opener
    from .rsi_search import CONFIGS, validate_experiment

    settings = request["settings"]
    endpoint = urlparse(settings["model_url"])
    if endpoint.scheme != "https" or not endpoint.hostname or endpoint.username or endpoint.password:
        raise ValueError("Use an HTTPS Model API URL without embedded credentials")
    token_id, token_secret = os.getenv("MODAL_PROXY_TOKEN_ID"), os.getenv("MODAL_PROXY_TOKEN_SECRET")
    if not token_id or not token_secret:
        raise ValueError("Modal proposer needs MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET")
    defaults = {name: asdict(CONFIGS[name]()) for name in settings["architectures"]}
    prompt = ("Propose ONE driving-policy experiment, returning only a JSON object with exactly architecture, "
        "config, hypothesis. Use recorded experiments, failures and parent to choose a falsifiable next trial. "
        f"Architectures and configuration defaults: {json.dumps(defaults)}. "
        f"At most {settings['max_epochs']} total epochs, batch_size 1..1024, integer seed 0..4294967295, "
        "learning rates 0.000001..0.01, recovery_weight 1..10, speed_cap >0 and <=8, boolean flags. "
        "Never propose commands, code, paths, access changes, budget changes or new dependencies. "
        "Do not change train/test membership. Offline error is not race pace. "
        "Prioritize valid complete laps and deadline compliance, then paired lap time. "
        "Choose an untried configuration and explain the measured evidence in hypothesis (<=1000 characters).")
    payload = {"model": settings["model_name"], "messages": [{"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(request["evidence"], allow_nan=False)}], "max_tokens": 2500}
    http_request = Request(settings["model_url"].rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json",
        "Authorization": f"Bearer {token_id}.{token_secret}"})

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            raise ValueError("Model API redirects are not allowed")

    # Error bodies and authentication headers are never copied into experiment logs.
    try:
        with build_opener(NoRedirect()).open(http_request, timeout=45) as response:
            body = response.read(65537)
        if len(body) > 65536:
            raise ValueError("Model API response exceeds 64 KiB")
        result = json.loads(body)
        experiment = validate_experiment(json.loads(result["choices"][0]["message"]["content"]),
                                         settings["max_epochs"])
    except Exception as error:
        raise RuntimeError(f"Model API proposal failed ({type(error).__name__}); use the adaptive fallback") from None
    return {"experiment": experiment, "provider": "Modal Model APIs", "model": settings["model_name"],
            "usage": result.get("usage")}


def execute(request):
    action = request["action"]
    if action == "preflight":
        from .data import dataset_split
        from race_tools.launch import check_device
        from race_tools.verify_dataset import verify
        _, data = dataset_split(request["data"], request["validation_track"], smoke=request["smoke"])
        if not request["smoke"]:
            verify(request["data"])
        return {"hardware": check_device(request["device"]), "data": data}
    if action == "cache":
        from race_tools.cache_dataset import prepare
        return prepare(request["data"], request["output"], architecture=request["architecture"])
    if action == "train":
        from .benchmark import benchmark
        from .data import digest
        from .rsi_search import CONFIGS, validate_experiment
        from .runtime import load_runtime
        experiment = validate_experiment(request["experiment"], request["max_epochs"])
        if experiment["architecture"] == "resnet":
            from .resnet_train import run
        else:
            from .train import run
        output = Path(request["output"])
        report = run(request["data"], output, validation_track=request["validation_track"],
            device=request["device"], config=CONFIGS[experiment["architecture"]](**experiment["config"]),
            smoke=request["smoke"])
        weights = output / "weights"
        _, _, filename = load_runtime(weights)
        timing = {mode: benchmark(weights, request["latency_steps"], history_mode=mode)
                  for mode in ("contiguous", "gapped")}
        write_json(output / "latency.json", timing)
        best = min(report["epochs"], key=lambda row: row["validation"]["selection_score"])
        return {"selection_score": report["selection_score"], "best_validation": best["validation"],
            "training_seconds": report["training_seconds"], "weights": str(weights), "checkpoint": filename,
            "weights_sha256": digest(weights / filename), "latency": timing,
            "report": str(output / "report.json"), "official_test_evaluated": False}
    if action == "evaluate":
        from race_tools.benchmark import run
        return asyncio.run(run(request["plan"], Path(request["output"])))
    if action == "practice_probe":
        from race_tools.public_sim import simulator_info
        return simulator_info()
    if action == "practice_lap":
        from race_tools.public_sim import run_lap
        return run_lap(request)
    if action == "public_practice":
        from race_tools.public_sim import compare
        return compare(request["plan"], Path(request["output"]))
    if action == "propose":
        return modal_proposal(request)
    raise ValueError(f"Unknown RSI job: {action}")


def watch_parent(parent_pid):
    # A killed controller must not leave GPU training or simulator workers running.
    while True:
        if os.getppid() != parent_pid:
            os.killpg(os.getpgrp(), signal.SIGKILL)
            return
        time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    parent_pid = request.get("parent_pid")
    if parent_pid:
        if os.getpid() != os.getpgrp():
            raise RuntimeError("RSI workers must run in a dedicated process group")
        threading.Thread(target=watch_parent, args=(parent_pid,), daemon=True).start()
    try:
        result = execute(request)
        write_json(args.result, {"ok": True, "result": result})
    except Exception as error:
        write_json(args.result, {"ok": False, "error": f"{type(error).__name__}: {error}"})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
