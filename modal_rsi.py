"""One H100, bounded adaptive experiments; publishes artifacts, never submits entries."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

import modal

ROOT = Path(__file__).resolve().parent
GPU = os.environ.get("APEX_TRAIN_GPU", "H100")
if GPU not in ("H100", "L4", "A10G", "T4"):
    raise ValueError("Choose H100, L4, A10G or T4")
app = modal.App("apex-rsi")
data_volume = modal.Volume.from_name("apex-lab-data", create_if_missing=True, version=2)
results_volume = modal.Volume.from_name("apex-lab-results", create_if_missing=True, version=2)
image = (modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.5.5", "torch==2.15.0", "torchvision==0.29.2")
    .env({"PYTHONPATH": "/opt/apex", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    .run_commands("python -c 'from torchvision.models import resnet18, ResNet18_Weights; "
                  "resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)'"))
for directory in ("apex", "participants", "race_tools"):
    image = image.add_local_dir(ROOT / directory, f"/opt/apex/{directory}", copy=True,
                                ignore=["**/__pycache__/**"])
for name in ("driver.py", "requirements.txt", "requirements-train.txt", "requirements-practice.txt"):
    image = image.add_local_file(ROOT / name, f"/opt/apex/{name}", copy=True)


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=5400,
              max_containers=1, retries=0, scaledown_window=2,
              volumes={"/data": data_volume, "/results": results_volume})
def research(run_id: str, minutes: int, trials: int):
    if not re.fullmatch(r"[a-zA-Z0-9-]{1,80}", run_id):
        raise ValueError("Invalid run ID")
    if not 1 <= minutes <= 80 or not 1 <= trials <= 12:
        raise ValueError("Maximum 80 minutes / 12 experiments per explicit launch")
    data_volume.reload()
    output = Path("/results") / run_id
    if output.exists():
        raise FileExistsError("Use a new run ID; never overwrite an experiment")
    stopped = threading.Event()

    def publish():
        while not stopped.wait(30):
            results_volume.commit()

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    try:
        command = [sys.executable, "-m", "apex.rsi", "--data", "/data/expanded-v1",
            "--output", str(output), "--mode", "offline", "--device", "cuda",
            "--initial-epochs", "12", "--max-epochs", "36", "--max-trials", str(trials),
            "--max-minutes", str(minutes), "--trial-minutes", "20", "--patience", "6",
            "--latency-steps", "300"]
        completed = subprocess.run(command, cwd="/opt/apex", timeout=minutes * 60 + 120)
        state_file = output / "state.json"
        state = json.loads(state_file.read_text()) if state_file.exists() else {}
        summary = {k: state.get(k) for k in ("status", "phase", "best_offline", "champion", "used_seconds", "error")}
        summary.update(run_id=run_id, exit_code=completed.returncode,
                       trials=len(state.get("trials", [])), gpu=GPU, max_minutes=minutes)
        if completed.returncode not in (0, 2):
            raise RuntimeError(json.dumps(summary))
        return summary
    finally:
        stopped.set()
        thread.join(timeout=30)
        results_volume.commit()


@app.local_entrypoint()
def main(run_id: str, minutes: int = 75, trials: int = 8):
    if not 1 <= minutes <= 80 or not 1 <= trials <= 12:
        raise ValueError("Maximum 80 minutes / 12 experiments per explicit launch")
    result = research.remote(run_id, minutes, trials)
    destination = ROOT / "artifacts" / "cloud-rsi"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"{run_id}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Download completed trials: modal volume get apex-lab-results /{run_id}/trials artifacts/{run_id}-trials")
