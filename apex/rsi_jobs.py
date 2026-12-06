"""Process-group deadlines, cooperative stop and durable job logs for the RSI loop."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from race_tools.benchmark import write_json


class Stopped(RuntimeError):
    pass


def terminate_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    # Also kill descendants that survived the leader's exit.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_job(request, directory, *, source, timeout, stop_file, lock_fd=None, heartbeat=lambda: None,
            python_executable=None):
    if timeout <= 0:
        raise TimeoutError("RSI time budget exhausted")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    request = {**request, "parent_pid": os.getpid()}
    write_json(directory / "request.json", request)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(source), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    started = time.monotonic()
    command = [str(python_executable or sys.executable), "-m", "apex.rsi_worker",
               str(directory / "request.json"), str(directory / "result.json")]
    with (directory / "worker.log").open("w") as log:
        process = subprocess.Popen(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, pass_fds=() if lock_fd is None else (lock_fd,))
        try:
            while process.poll() is None:
                heartbeat()
                if Path(stop_file).exists():
                    raise Stopped("STOP file requested a halt")
                if time.monotonic() - started >= timeout:
                    raise TimeoutError(f"{request['action']} exceeded its allocated time budget")
                time.sleep(0.1)
        except BaseException:
            terminate_group(process)
            raise
        terminate_group(process)
    if time.monotonic() - started > timeout:
        raise TimeoutError(f"{request['action']} exceeded its allocated time budget")
    path = directory / "result.json"
    if not path.is_file():
        raise RuntimeError(f"{request['action']} worker exited {process.returncode}; see {directory / 'worker.log'}")
    result = json.loads(path.read_text())
    if process.returncode or not result["ok"]:
        raise RuntimeError(result.get("error", f"Worker exited {process.returncode}"))
    return result["result"]
