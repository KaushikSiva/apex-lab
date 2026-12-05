"""Explicitly launched H100 ablations. Maximum two containers, 30 min per trial."""
from dataclasses import asdict
import json
from pathlib import Path
import re
import uuid

import modal

ROOT = Path(__file__).parent
app = modal.App("apex-lab")
data_volume = modal.Volume.from_name("apex-lab-data", create_if_missing=True, version=2)
results_volume = modal.Volume.from_name("apex-lab-results", create_if_missing=True, version=2)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.5", "torch==2.15.0")
         .env({"PYTHONPATH": "/opt/apex", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
         .add_local_dir(ROOT / "apex", "/opt/apex/apex", copy=True, ignore=["**/__pycache__/**"])
         .add_local_file(ROOT / "participants" / "__init__.py", "/opt/apex/participants/__init__.py", copy=True)
         .add_local_file(ROOT / "participants" / "tyre_strategy.py", "/opt/apex/participants/tyre_strategy.py", copy=True))


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1800, max_containers=2,
              volumes={"/data": data_volume, "/results": results_volume})
def train_trial(request):
    from apex.research import trial
    from apex.train import Config
    run_id, name = request["run_id"], request["name"]
    if not re.fullmatch(r"[a-zA-Z0-9-]+", run_id) or not re.fullmatch(r"[a-zA-Z0-9-]+", name):
        raise ValueError("Invalid experiment path")
    data_volume.reload()
    try:
        return trial(Path("/data/dataset"), Path("/results") / run_id / name, name,
                     Config(**request["config"]), validation_track=request["validation_track"], device="cuda")
    finally:
        results_volume.commit()


@app.local_entrypoint()
def main(epochs: int = 20, trials: int = 4, validation_track: str = "Spa", proposal: str = ""):
    from apex.propose import validate_plan
    from apex.research import experiments, summarize
    from apex.train import Config
    if not 1 <= trials <= 4:
        raise ValueError("Choose 1–4 trials")
    Config(epochs=epochs).validate()
    run_id = "run-" + uuid.uuid4().hex[:12]
    selected = (validate_plan(json.loads(Path(proposal).read_text()))["experiments"] if proposal else
                [{"name": name, "config": asdict(config), "hypothesis": name}
                 for name, config in experiments(epochs)])[:trials]
    requests = [{"run_id": run_id, **row, "validation_track": validation_track} for row in selected]
    rows = []
    for request, result in zip(requests, train_trial.map(requests, return_exceptions=True)):
        rows.append({"name": request["name"], "status": "failed", "error": str(result)}
                    if isinstance(result, BaseException) else result)
    report = {"run_id": run_id, "provider": "Modal", "gpu": "H100", "max_containers": 2,
              "per_trial_timeout_seconds": 1800, "proposed_experiments": selected, **summarize(rows)}
    destination = ROOT / "artifacts" / run_id
    destination.mkdir(parents=True)
    (destination / "research.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Download: modal volume get apex-lab-results /{run_id} {destination / 'models'}")
    if all(r["status"] == "failed" for r in rows):
        raise RuntimeError("All trials failed; inspect the recorded errors")
