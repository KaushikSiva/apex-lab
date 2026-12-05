"""Export exact committed source and separate weights for local intake rehearsal."""
import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from .data import digest
from .model import CHECKPOINT, NumpyPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    def git(*command):
        return subprocess.check_output(["git", "-C", str(root), *command])
    if git("status", "--porcelain").strip():
        parser.error("Commit reviewed source changes before exporting an exact pin")
    sha = git("rev-parse", "HEAD").decode().strip()
    NumpyPolicy(args.weights)  # Validate the checkpoint before exporting anything.
    args.output.mkdir(parents=True, exist_ok=False)
    source, weights = args.output / "source", args.output / "weights"
    source.mkdir()
    weights.mkdir()
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", sha))) as archive:
        archive.extractall(source, filter="data")
    shutil.copyfile(args.weights / CHECKPOINT, weights / CHECKPOINT)
    manifest = {"source_commit": sha, "entry_point": "driver:Drive", "weights_file": CHECKPOINT,
                "weights_file_sha256": digest(weights / CHECKPOINT),
                "github_repo_url": None, "huggingface_repo_url": None, "huggingface_commit": None,
                "official_check_passed": False, "portal_submitted": False}
    (args.output / "submission.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
