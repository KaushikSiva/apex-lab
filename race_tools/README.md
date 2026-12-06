# Grand Prix preparation and evaluation

These tools complement `apex/` without changing the submitted driver. They work
locally, do not submit entries, and do not start paid cloud jobs.

## Training hardware and data access

The latest organizer update supersedes the earlier 6 PM GPU assumption:
**no team training GPU is provided**. Use this laptop's MPS device or your own
cloud/NVIDIA GPU. The training download is in the team garage. Confirm the first
submission cutoff with organizers and leave time for official portal practice.

Once data access arrives, run this from the project root in your own GPU's
Python environment (with NumPy and a compatible PyTorch already installed):

```sh
python -m race_tools.launch \
  --archive /path/to/grand-prix-driving-dataset-expanded.zip \
  --sha256 REPLACE_WITH_CURRENT_GARAGE_SHA256 \
  --output "$HOME/gp-release-run-001" --device cuda --epochs 5
```

For a dataset already extracted on the GPU machine, replace `--archive` and
`--sha256` with `--dataset /path/to/dataset`. Add `--plan-only` to inspect the
steps now without files or GPU access. A new output directory is required.

This runs data verification, preprocessing, a short first fit, checkpoint export,
and a local inference benchmark. Five epochs is an initial pipeline setting,
not a promise of competitive pace or completion before the cutoff. The existing
trainer exports each improved validation checkpoint during fitting. Use
`status.json` to identify the current stage or a failure; all outputs stay local.
The resulting `baseline/weights/` still needs real-circuit evaluation and the
official submission check. Increase training only after measuring actual time
and baseline behavior. `--device mps` selects the verified laptop fallback.

## While waiting for access

The public CPU-camera simulator is available now. Install the pinned package in
a separate environment using `requirements-practice.txt`, then use
`python -m race_tools.public_sim --sim-python /path/to/sim-env/bin/python
--candidate baseline=/path/to/weights --track spielberg --seed 7001
--output /path/to/new/comparison` as one command. The root README contains a full
recipe and measured Rookie results. Public practice uses 160×120 CPU frames and
one solo lap; it omits race traffic, pits and tyre strategy. It is a separate
adapter from the full scoring API described below. Preserve the official test
circuit for finalist checks rather than tuning against it.

Run the tool tests from the project root:

```sh
.venv/bin/python -m unittest discover -s race_tools/tests -v
```

Prepare a real-circuit evaluation matrix before the simulator is available:

```sh
.venv/bin/python -m race_tools.benchmark \
  --scoring "$HOME/gp-scoring" \
  --candidate baseline="$HOME/gp-models/baseline/weights" \
  --candidate recovery="$HOME/gp-models/recovery/weights" \
  --track Spielberg --track Spa --seed 7001 --seed 7002 --seed 7003 \
  --plan-only
```

This only prints a plan. The paths can be prepared before weights or simulator
access exist. Pick evaluation seeds absent from data generation; the tool does
not infer or verify that separation. Preserve a whole-circuit holdout for a final
generalization check rather than repeatedly tuning against it.

## As soon as the garage is accessible

Download the ZIP and copy its **current** SHA-256 from the garage. The organizer's
dataset card changed on December 5; do not assume an older hardcoded pin is still
the current release. Keep the archive outside the public source repository.

```sh
.venv/bin/python -m race_tools.verify_dataset \
  --archive "$HOME/Downloads/grand-prix-driving-dataset-expanded.zip" \
  --sha256 REPLACE_WITH_CURRENT_GARAGE_SHA256 \
  --output "$HOME/gp-dataset"
```

The command requires a new output directory and publishes it only after the ZIP,
all shard checksums, split separation, RGB dimensions, and action/speed arrays
pass. It rejects legacy camera data and inspects image headers without loading
entire RGB arrays into RAM. The supplied garage hash establishes release
provenance; pixel dimensions alone cannot prove current circuit geometry.

For an existing extraction:

```sh
.venv/bin/python -m race_tools.verify_dataset --dataset "$HOME/gp-dataset"
```

Then use the existing `apex.train`/`apex.research` commands in the root README.

For repeated experiments, prepare resized camera inputs once:

```sh
.venv/bin/python -m race_tools.cache_dataset \
  --dataset "$HOME/gp-dataset" --output "$HOME/gp-dataset-apex-cache"
```

Use `--data "$HOME/gp-dataset-apex-cache"` in the existing Apex trainer. The cache
applies the exact same resize as training and preserves labels, temporal indices,
context and train/test membership. It includes raw-dataset and transform hashes.
Uncompressed shards avoid repeated image decompression and resizing each epoch.
This is a derived training cache, so the raw-dataset verifier intentionally
rejects its smaller image dimensions. Retain the verified raw data. Build and
upload the cache outside the source/weights repositories; no GPU is needed for
this step. The parity test compares every training-loader output before/after.

For the pretrained challenger, add `--architecture resnet` and use a separate
output directory. This preserves ResNet's exact 64×96 resize and records both
transform source hashes. Pass that cache to `apex.resnet_train`; the tiny
trainer/launcher use the default 60×80 cache. See the root README for the
pretrained download, two-stage fit, and gapped-history latency check.

The Apple GPU training/export path has also been exercised locally on synthetic
data. After the real data is downloaded, a first local fit can start with:

```sh
.venv/bin/python -m apex.train \
  --data "$HOME/gp-dataset-apex-cache" \
  --output "$HOME/gp-models/baseline" \
  --validation-track Spa --device mps --epochs 20
```

Use a new output path for each fit. For an NVIDIA training machine use
`--device cuda`; the selected Python environment must have a compatible CUDA
PyTorch build. The local synthetic MPS check and NumPy inference measurements
are saved in `artifacts/race-tools-mps-smoke/local-check.json`. The artificial
loader microbenchmark is in `artifacts/race-tools-loader-benchmark.json`.
Neither artifact measures real-circuit pace, H100 latency or official validity.

## Package a prediction ensemble

Two exported ResNet models can share a single offline checkpoint. This combines
their predictions before action clipping; it does not average learned tensors.
The base supplies the geometry settings and both models must use the same speed
cap. Each model keeps its own temporal cache and history behavior.

```sh
python -m race_tools.ensemble_weights \
  --base path/to/static-weights --member path/to/temporal-weights \
  --fraction .25 --output path/to/new-ensemble
```

The output contains one `apex-resnet.weights.npz`; provenance is written beside
the output directory. Use a fresh output path, benchmark the combined inference
cost, and validate both continuous and missing frame history before promotion.

## Once the real scoring simulator is installed

Follow its `SETUP.md` and Godot setup first. Run with its Python environment from
this project root. Use frozen source and weight directories during a comparison.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 xvfb-run -a \
  "$HOME/gp-scoring/simulation/f1tenth_gym/.venv/bin/python" \
  -m race_tools.benchmark \
  --scoring "$HOME/gp-scoring" \
  --candidate baseline="$HOME/gp-models/baseline/weights" \
  --candidate recovery="$HOME/gp-models/recovery/weights" \
  --track Spielberg --track Spa --seed 7001 --seed 7002 --seed 7003 \
  --output "$HOME/gp-results/comparison-001"
```

The adapter follows the public starter's `participants/distill/benchmark.py`
interface. Integration against the private scoring checkout remains untested
until that checkout is available. Set `GODOT_BIN` as required by the scoring setup.

Each candidate runs the same two-lap trial on every track/seed pair. Action
timing includes preprocessing, inference, serialization and IPC, with a 50 ms
deadline. Rendering is outside that timer. Timeouts are counted separately from
successful-action latency percentiles. Evaluation order rotates between cases.

A candidate must complete **two valid laps on every scheduled case**, without
timeouts, worker failures or reported collisions, to be eligible. Among eligible
candidates, selection uses mean relative lap time on identical cases. Missing
results never count as successes. `comparison.json` is updated after each run,
and each raw result is retained. Source/weight hashes detect input changes;
source hashing covers Python files and dependency manifests, not arbitrary
external configuration. Prefer staged exports for reproducible comparisons.

This is a solo benchmark. It does not validate traffic, dirty air, mandatory pit
stops, two-compound compliance, official sandbox startup or portal acceptance.
Those remain required before calling a driver race-ready. In particular, use
the real race/portal telemetry to confirm an actual **completed** stop, not just
a pit request. Preserve the fastest reliable checkpoint as a fallback before
trying more aggressive pace.

## Sources

- [Policy contract and submission checks](https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/main/SUBMISSION.md)
- [Public benchmark adapter](https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/main/participants/distill/benchmark.py)
- [Dataset instructions](https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/main/driving-dataset-card.md)
