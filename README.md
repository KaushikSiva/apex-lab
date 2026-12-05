# Apex Lab

A camera-driven racer and an experiment loop for Cognition Grand Prix and the Modal autoresearch track.

**Current status:** local prototype, tested on synthetic observations and the starter toy circle. No real-circuit lap, official H100 deadline check, cloud training run, or portal submission has been completed. The organizer simulator is not available to this account and the garage dataset requires team access.

## What is built

- A 115,242-parameter temporal CNN predicting steering and target speed from RGB frames, speed, optional car state and four radar slots.
- NumPy-only race inference. PyTorch is used during training; the worker loads staged weights without downloads or credentials.
- A separate pit controller that plans a compound change, respects custom pit windows and repeats a pending request until acknowledged. Race behavior still needs simulator validation.
- Verified shard hashes, whole-circuit validation, recovery-weighted training, synchronized camera/radar mirroring and lighting augmentation. The official test split is excluded from experiment selection.
- Four reproducible ablations, a local latency gate, bounded H100 jobs on Modal, and a Modal Model API adapter that proposes validated follow-up configs.
- Exact-commit source export with a separate weights directory. Source/model hosting and submission remain outstanding.

The original template instructions are preserved in [STARTER.md](STARTER.md). Its toy baseline still runs as `python -m participants.selftest`. `driver:Drive` now points to Apex and requires `apex.weights.npz`.

## Run locally

```sh
cd /Users/kaushiksivakumar/workspace/apex-lab
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-train.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m apex.smoke --output artifacts/my-smoke
```

The environment is already installed. Use a fresh output directory for every experiment; existing runs are never overwritten. The smoke command creates explicitly synthetic data, trains, reloads NumPy weights, runs a toy lap and measures policy latency. Toy physics ignores the target-speed action. Do not submit these smoke weights for a real race.

Initial local measurement on this Mac: Apex completed a toy lap in 171 steps; over 300 synthetic 320×240 observations with four radar slots, p99 policy latency was **2.18 ms**, maximum **2.20 ms**. This includes preprocessing but excludes worker serialization/IPC and official `Action` construction. It is not an official deadline measurement. The original starter completed its toy lap in 170 steps (17.0 simulated seconds).

## Train on event data

Get the pinned race-one ZIP from the [team garage](https://cognition-grand-prix.vercel.app/garage), verify its archive hash using [the dataset card](driving-dataset-card.md), and extract it so `data/dataset/manifest.json` and `data/dataset/shards/` exist. The trainer verifies every shard hash. Data and weights stay out of Git.

```sh
.venv/bin/python -m apex.train --data data/dataset \
  --output artifacts/baseline --validation-track Spa --device mps --epochs 20
.venv/bin/python -m apex.research --data data/dataset \
  --output artifacts/ablations --validation-track Spa --device mps --epochs 20
```

Use `cpu` for a small wiring check or `cuda` on NVIDIA. Holding out Spa within the organizer training split leaves Zandvoort's official test split untouched. Manifest renderer checks reject legacy NumPy data. Correct race-one geometry depends on the pinned ZIP; a renderer name alone cannot establish geometry compatibility.

Each experiment saves weights, hashes, source-file fingerprints, data provenance, losses, validation errors and timing. Validation MAE selects candidates; it does not measure lap time. The search chooses lowest validation error among policies with measured p99 below 25 ms and no sampled actions at or above 50 ms. This gate does not establish official race eligibility.

## Run on Modal

The launcher allows at most two concurrent H100 containers and a 30-minute execution timeout per trial. These are execution bounds, not a dollar spending cap; image builds, storage and other charges are separate. No cloud jobs have been launched.

```sh
source .venv/bin/activate
modal token new
modal volume create apex-lab-data --version=2
modal volume put apex-lab-data data/dataset /dataset
modal run modal_app.py --epochs 20 --trials 4 --validation-track Spa
```

Reuse the data volume after the first upload. The launcher writes local `artifacts/run-…/research.json` and prints the exact weights download command. The ablations add history, recovery weighting, then augmentation. Failed jobs remain visible in the comparison.

For a Model API-guided follow-up, create a Model API in Modal and set `MODAL_PROXY_TOKEN_ID` and `MODAL_PROXY_TOKEN_SECRET` in your shell. Use the URL and exact model name from that dashboard:

```sh
python -m apex.propose --results artifacts/RUN/research.json \
  --output artifacts/next-proposal.json \
  --base-url 'https://YOUR-MODEL-API/v1' --model 'YOUR-MODEL-NAME'
modal run modal_app.py --proposal artifacts/next-proposal.json --trials 2
```

This sends the experiment summary to the Model API. The adapter accepts only bounded training settings and records model, token usage when returned, and evidence/proposal hashes. It cannot change code, read the test split or submit an entry. The adapter and cloud launcher have not been exercised against authenticated services. See [Modal Model APIs](https://modal.com/docs/guide/model-apis) and [Volumes](https://modal.com/docs/guide/volumes).

## Qualify and submit

1. Obtain the scoring checkout and follow its setup. Compare Apex with the supplied Rookie/Grand Prix baseline on identical geometry, seeds and camera. Measure valid laps, DNFs, penalties, damage and total race time.
2. Run wheel-to-wheel trials with pit stops and both compounds. Solo errors and toy laps cannot establish race behavior.
3. Check full worker round-trip latency on official H100 hardware. The local timer excludes IPC, startup and simulator behavior.
4. Commit reviewed source, then export an exact pin and separate trained weights:

```sh
python -m apex.package --weights artifacts/CHOSEN/weights --output artifacts/submission
```

5. Run `participants.check_submission` in an environment with the organizer scoring modules, against the exported `source` and `weights` directories. See [SUBMISSION.md](SUBMISSION.md) for the Linux offline smoke command. Packaging is **not** the organizer check.
6. Publish source and a separate Hugging Face model repo. Record both full 40-character commit SHAs, ensure organizer access and submit in the garage. Inspect the receipt and practice telemetry before lock.

The user overview requests public GitHub source. Current upstream instructions also describe private repositories with organizer access; use public source unless the event confirms otherwise. Current [practice instructions](PRACTICE.md) permit replacing pins during the window, unlike the pasted one-submission overview. Confirm the selected round's actual cutoff in the portal.

## Project map

| File | Purpose |
| --- | --- |
| `driver.py`, `apex/policy.py` | Official ABI adapter and inference |
| `apex/model.py`, `apex/features.py` | Architecture and transforms |
| `apex/strategy.py` | Pit planning |
| `apex/data.py`, `apex/train.py` | Data integrity, splitting and training |
| `apex/research.py`, `apex/propose.py`, `modal_app.py` | Ablations and follow-ups |
| `apex/benchmark.py`, `apex/package.py` | Latency and pinned artifacts |
| `tests/test_apex.py` | Parity, history, leakage, pit and research tests |
| [COMPETITION_PLAN.md](COMPETITION_PLAN.md) | Priorities and demo evidence |

Starting revision: `b03340c80fa4426d79a4a534d29c8717a916f951` from [the contestant template](https://github.com/Zakee47/cognition-grand-prix-contestant-template).
