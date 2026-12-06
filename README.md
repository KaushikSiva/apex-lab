# Apex Lab

A camera-driven racer and an experiment loop for Cognition Grand Prix and the Modal autoresearch track.

**Current status:** The GP5 candidate adds a corner-speed limit to learned controls after Millionaires reported an invalid lap, a wall collision and a GP4 DNF. It retains the ResNet weights after rejecting three weaker alternatives: camera geometry in traffic and two distilled small-model candidates. The learned controller now respects the planner's lateral-acceleration budget and reported grip; it retains the 8 m/s straight cap. On 1,200 recorded Godot traffic frames, this limited 30 dry-grip actions and 184 reduced-grip actions, with identical steering. This is a control-feasibility check, not proof of collision avoidance. See [GP5 selection evidence](benchmarks/gp5-selection-20261206.json).

The selected checkpoint uses the **single-frame ResNet-18 through layer2**, with camera geometry on clear roads, the learned model for traffic or missing road estimates, radar speed limits and persistent pit-service memory. Lateral acceleration and braking planning are capped at 5.5 m/s². All 106 tests pass. A separate Linux check measured traffic-path round-trip p95 at 10.25 ms and maximum at 11.10 ms over 75 actions, with another 75 solo actions below 50 ms. Local tests also recorded timing outliers under concurrent load; neither environment establishes official worker timing. The hidden GP5 circuit, physical traffic/pits, official timeout cause and reported wall incident remain unvalidated.

The GP5 candidate completed eight paired public laps with unchanged times and zero excursions, followed by eight clean starts near either track edge at 60% physical grip. The latter uses a stricter 99.9% distance gate because the public simulator's normal 90% gate counted one offset start prematurely. All 16 final lap checks had no measured policy calls at or above 50 ms. These are CPU-camera solo checks, not official Godot races; the edge checks did not activate the learned fallback, which is separately exercised by the recorded-frame checks.

The prior GP4 source `8d95710` was user-confirmed Classified in Q1 (57.890 s) and Q2 (11.980 s), then DNF in the race. Qualifying stage times are not treated as equivalent lap conditions. Car 63 is Millionaires; a separately supplied car 64 disqualification ticker is excluded from this team's results.

## What is built

- A 115,242-parameter temporal CNN predicting steering and target speed from RGB frames, speed, optional car state and four radar slots.
- A 1,080,386-parameter challenger using an ImageNet-pretrained ResNet-18 through layer2, shared current/previous-frame encoding, motion features and the same car-state/radar inputs. It warms up the driving head, then fine-tunes layer2.
- NumPy-only race inference. PyTorch is used during training; the worker loads staged weights without downloads or credentials.
- An optional two-model prediction ensemble in one NPZ. Each member retains its own history mask and temporal cache; camera-only actions skip both models.
- A separate pit controller that plans a compound change, respects custom pit windows and repeats a pending request until acknowledged. Race behavior still needs simulator validation.
- Verified shard hashes, whole-circuit validation, recovery-weighted training, synchronized camera/radar mirroring and lighting augmentation. Zandvoort data is excluded from model training; its public circuit is now used to select GP4 controller settings.
- Four reproducible ablations, a local latency gate, bounded H100 jobs on Modal, and a Modal Model API adapter that proposes validated follow-up configs.
- A resumable autonomous experiment loop for both architectures: measured feedback, bounded proposals, isolated training/evaluation jobs, retained incumbents and paired-track promotion gates.
- Optional camera-geometry steering/speed planning, with the learned model handling traffic ahead or an unavailable road estimate. Geometry lookup tables warm during loading; inference skips the neural network when the planner provides the complete action.
- Exact-commit source export with a separate weights directory. Source is [published on GitHub](https://github.com/KaushikSiva/apex-lab), and model revisions are [published on Hugging Face](https://huggingface.co/kaushiksiva/apex-grand-prix-driver). Use the exact prepared submission manifest; publishing is not portal submission.

The original template instructions are preserved in [STARTER.md](STARTER.md). Its toy baseline still runs as `python -m participants.selftest`. `driver:Drive` selects the architecture from the staged checkpoint: `apex.weights.npz` for the tiny CNN or `apex-resnet.weights.npz` for the ResNet challenger. Stage exactly one; ambiguous directories are rejected. Both use the same pit controller.

The original GP3 Spa candidate (superseded after an official timeout) averaged **76.000 s versus 76.300 s** for the GP2 release on six fresh paired camera seeds: **0.39% faster**. All six GP3 laps were clean with no policy calls at or above 50 ms. The learned fallback averages 75% single-frame and 25% temporal predictions. On 1,800 paired held-out Spa images, normalized action error improved **2.83% overall** and **5.10% on recovery examples**, with no sampled traffic regression. With all frame history removed, overall error still improved **2.16%**. These are offline label comparisons, not traffic race results. See [the measured GP3 comparison](benchmarks/gp3-spa-20261205.json). The controller retains the 8 m/s speed cap, 2.6 m lookahead cap and 9.5 m/s² braking allowance, with a 10.25 m/s² lateral planning allowance.

The GP2 Silverstone candidate averaged **64.710 s versus 68.642 s** for the GP1 release on six fresh paired camera seeds: **5.73% faster**. All six GP2 laps had zero track-limit excursions and no policy calls at or above 50 ms. A separate 320×240 public-camera probe completed cleanly in 65.31 s. Custom reduced-friction tests at 80% and 60% grip also completed cleanly; they do not implement official race tyre wear, traffic or pits. The checkpoint uses a 2.6 m lookahead cap, 10 m/s² lateral planning allowance and 9.5 m/s² braking allowance, with the improved learned fallback. Target speed remains capped at 8 m/s. See [the measured GP2 comparison](benchmarks/gp2-silverstone-20261205.json). One old-baseline call exceeded 50 ms; raw results preserve it. Public lap timing does not enforce action deadlines or validate official Godot/H100 execution.

The GP1 controller refinement averaged **49.045 s versus 58.685 s** for its preceding configuration on four paired Spielberg camera seeds: **16.43% faster**, all clean, with no policy calls at or above 50 ms. A separate 320×240 public-camera probe completed in 49.13 s. See [the measured GP1 comparison](benchmarks/gp1-refined-20261205.json). Its checkpoint retains the 2.2 m lookahead cap and 8 m/s² planning allowances. Controller settings are checkpoint metadata with bounded validation shared by export and inference; previous published revisions retain their behavior.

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

The expanded release includes four CPU-rendered `race_overtake` shards. Verification checks their own 120×160 shapes, while Godot training/caching excludes them and preserves the test-circuit boundary. This release has no full race-context arrays. `python -m race_tools.export_weights` fixes unobserved context channels to their training defaults algebraically; the pit controller still receives the full observation.

ResNet experiments can use `--global-shuffle` to mix circuits and segments inside each batch. The adaptive search uses this as its default ResNet baseline. `modal_rsi.py` runs one GPU with a hard per-launch bound of 80 minutes and 12 experiments, commits artifacts periodically, and never submits entries. Authentication alone does not enable Modal GPU billing.

```sh
.venv/bin/python -m apex.train --data data/dataset \
  --output artifacts/baseline --validation-track Spa --device mps --epochs 20
.venv/bin/python -m apex.research --data data/dataset \
  --output artifacts/ablations --validation-track Spa --device mps --epochs 20
```

Use `cpu` for a small wiring check or `cuda` on NVIDIA. Spa is held out for model validation, and Zandvoort data remains excluded from training. Zandvoort public-simulator laps now inform GP4 controller selection, so it is no longer an untouched development test circuit. Manifest renderer checks reject legacy NumPy data. Correct race-one geometry depends on the pinned ZIP; a renderer name alone cannot establish geometry compatibility.

Each experiment saves weights, hashes, source-file fingerprints, data provenance, losses, validation errors and timing. Validation MAE selects candidates; it does not measure lap time. The search chooses lowest validation error among policies with measured p99 below 25 ms and no sampled actions at or above 50 ms. This gate does not establish official race eligibility.

## Train the pretrained challenger

Use `apex.resnet_train` for ResNet; `apex.train`, `apex.research`, the release launcher and the Modal launcher continue to train the tiny baseline. Use `--device mps` on this laptop or a CUDA-compatible PyTorch/torchvision environment on your own NVIDIA GPU. The versions in `requirements-train.txt` record the local Python 3.12 environment. Race inference requires only NumPy.

Download the ImageNet initialization while training-machine networking is available:

```sh
python -c 'from torchvision.models import ResNet18_Weights; ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)'
```

After verifying the garage dataset, optionally cache ResNet's exact 64×96 resize:

```sh
python -m race_tools.cache_dataset --dataset /path/to/gp-dataset \
  --output /path/to/gp-resnet-cache --architecture resnet
python -m apex.resnet_train --data /path/to/gp-resnet-cache \
  --output artifacts/resnet-001 --validation-track Spa --device cuda \
  --warmup-epochs 3 --finetune-epochs 12 --batch-size 64
```

Raw data also works. Keep this cache separate from the tiny model's 60×80 cache; the ResNet trainer rejects tiny caches. Use `--device mps` for the local Apple GPU. The first stage trains the new head; the second also updates layer2 at a lower learning rate, keeping earlier layers and batch-normalization statistics fixed. Defaults are initial experiment settings, to be adjusted after measuring real-data training time and validation.

Each improved validation epoch writes `weights/apex-resnet.weights.npz`. The report records initialization SHA-256, dataset/source hashes, stage, best epoch and export size. `--single-frame` and `--random-init` provide controlled ablations. Whole-track validation and official-test exclusion match the tiny trainer. Radar and damage inputs can learn useful behavior only if the data contains those conditions and labels; input support does not establish traffic competence.

Measure both consecutive history and the two-encoding path after skipped frames:

```sh
python -m apex.benchmark --weights artifacts/resnet-001/weights
python -m apex.benchmark --weights artifacts/resnet-001/weights --history-mode gapped
```

The runtime reuses previous-frame features only when the supplied previous image matches its cached image. It exports folded normalization and weights to NumPy; it never downloads ImageNet weights during a race. Only the roughly 4 MB exported checkpoint belongs in the model repo, not the full ImageNet training checkpoint.

Local verification: **52 tests passed**, including Torch/NumPy parity, cache misses, missing history, radar/damage routing, pit behavior and a runtime with Torch imports/network access blocked. A genuine ImageNet-initialized 12-epoch synthetic fit completed in 6.81 s on MPS and finished the toy lap in 170 steps. Its 300-action local p99 was **1.21 ms** with consecutive history and **1.85 ms** with gapped history, including preprocessing but excluding IPC and `Action` construction. The 4,022,960-byte export and detailed results are under local `artifacts/resnet-pretrained-smoke-001/`. These measurements establish pipeline function; they do not measure real-circuit pace or official H100 latency. Keep both candidates until paired real-circuit evaluation selects a reliable winner.

## Run the public simulator now

The [public simulator](https://github.com/Zakee47/cognition-grand-prix-sim) uses a **160×120 CPU camera**, different from the competition's 320×240 Godot view. It runs one solo lap and omits opponents, pits and tyre strategy. Keep its demonstrations, weights and results separate from the garage dataset. Local laps do not replace portal practice before each lock.

Install the pinned simulator in its own environment: it requires NumPy <2.4, while the existing training environment uses NumPy 2.5.5.

```sh
python3.12 -m venv ../gp-sim-env
../gp-sim-env/bin/python -m pip install -r requirements-practice.txt
../gp-sim-env/bin/gp-sim lap --track spielberg --policy . \
  --weights-dir artifacts/CHOSEN/weights
```

On this machine it is already installed at `../cognition-grand-prix-sim/.venv/`, pinned to simulator commit `e91c1b4f0de0121402864c60c7b5cb87870888aa`. `requirements-practice.txt` installs that same revision on another machine.

For comparisons with recorded failures, action timing, map/package/source hashes and first/last camera frames:

```sh
.venv/bin/python -m race_tools.public_sim \
  --sim-python ../gp-sim-env/bin/python \
  --candidate tiny=artifacts/TINY/weights --candidate resnet=artifacts/RESNET/weights \
  --track spielberg --track spa --seed 7001 --seed 7002 \
  --output artifacts/public-comparison-001
```

Add `--plan-only` to prepare the matrix. Every scheduled practice lap must complete with zero excursions and no measured policy calls at or above 50 ms to win this **local practice** comparison. Timing excludes rendering/IPC; the public simulator itself does not enforce the official action deadline. A fresh process/driver is used for every case, evaluation order rotates, and source/weight changes invalidate results. The full competition benchmark's `--scoring` API is different from this public package.

Measured with training seeds 0/1 and evaluation seeds 7001/7002:

| Candidate | Spielberg | Spa | Scope |
| --- | --- | --- | --- |
| Toy-trained Apex ResNet | Collision at 1.45 s (seed 7001) | Not evaluated | Pipeline weights only |
| Toy-trained Apex tiny CNN | Collision at 1.15 s (seed 7001) | Not evaluated | Pipeline weights only |
| Starter CV planner | Valid lap, 76.88 s (seed 7001) | Not evaluated | Camera-only planner |
| Public-camera Rookie | Valid laps, 71.59 / 71.84 s | Valid laps, 116.21 / 116.09 s | Four clean local laps |

The Rookie was fit locally on 6,854 original/reflected examples from 800 perturbed poses plus a teacher rollout on each of Spielberg/Spa. It uses the starter's documented map teacher **during training only**, with RGB/speed inputs during driving. These are new-seed checks on training circuits, not unseen-track generalization. Reproduce its local-only training with the [public simulator's Rookie recipe](https://github.com/Zakee47/cognition-grand-prix-sim#install-and-drive), adding `--samples 800` to each `demos` command. Our source defaults to Apex, so test the Rookie with `--entry-point participants.rookie_policy:Driver` and its `rookie.weights.npz` directory.

Current local artifacts: `artifacts/public-practice-baseline/weights/` (Rookie weights), `artifacts/public-practice-rookie-check/comparison.json` (four laps), and `artifacts/public-sim-first-check/` (Apex failures). No model or demonstration files were added to Git. The official-race candidate remains unselected until garage-data training and portal checks.

## Run the autonomous improvement loop

`apex.rsi` runs **train → evaluate → propose → retrain → retain improvements** until its time/trial limit or a plateau. It changes bounded training configurations and learned weights. It does not rewrite its own source. Each run snapshots source, records data/weight hashes, preserves every candidate and links follow-up experiments to their parent.

The default adaptive proposer works without API credentials. It uses the current incumbent, validation/recovery error, failed laps and latency failures to propose untried configurations. It tests both ResNet and tiny baselines before adapting epochs, learning rates, augmentation, history, recovery weighting, batch size, seeds and ResNet's speed cap. Each trial starts from the architecture's normal initialization; resume reuses completed trials, not partially written optimizer state.

On your own NVIDIA GPU, with the **raw verified dataset** and full competition scoring environment installed:

```sh
python -m apex.rsi --data /path/to/gp-dataset \
  --output /path/to/gp-research-001 --device cuda \
  --mode track --scoring /path/to/gp-scoring \
  --track Spielberg --track Spa --seed 7001 --seed 7002 --seed 7003 \
  --initial-epochs 12 --max-epochs 40 \
  --max-trials 8 --max-minutes 120 --trial-minutes 30
```

Use the scoring environment's Python, `GODOT_BIN`, and display setup (`xvfb-run -a` when required), as described in [race_tools/README.md](race_tools/README.md). Add `--plan-only` to inspect the run before data or GPU access exists. The loop uses the machine where the command runs; it does not allocate cloud resources. Set the time budget to leave room for final checks, uploading and the round lock. The total time limit measures active controller time across resumes, including setup and evaluations. The trial limit covers training and evaluation together per attempt; process cleanup can take an additional second. These are time limits, not a dollar cap.

Without simulator access, use `--mode offline` and omit `--scoring`. That mode saves **best-offline.json** and never creates a track champion. It screens by held-out normalized MAE and requires p99 below 25 ms with no sampled 50 ms misses in both contiguous/gapped history checks. The loop prepares distinct resize caches from the raw data automatically; `--no-cache` trades disk space for repeated preprocessing.

With the public simulator available, add `--practice-python ../gp-sim-env/bin/python --practice-cutoff 240` to either mode. This records public-camera diagnostics for each trained candidate using the separate simulator environment. Its failures and camera-domain metadata appear in `state.json`/`--status`; they **do not promote or reject official/offline candidates** or feed the adaptive proposer, because that would tune Godot models against a different camera. Use `--mode offline --device mps` locally until full scoring access exists. The public simulator's version/source fingerprint is checked on resume. Official test circuits are excluded from these development diagnostics too.

Track mode additionally requires two valid laps on **every** fixed track/seed case, with no reported collisions, worker errors or action timeouts. Each challenger is compared with the incumbent on those same cases. Promotion requires at least a 0.5% improvement in mean paired lap ratio and no case more than 2% slower; use `--min-improvement` and `--max-regression` to set those gates. A challenger that passes every case can replace an incumbent that fails revalidation. Missing or partial results cannot win. Tracks belonging to the dataset's official test split are rejected as tuning targets. Repeated tuning seeds are development cases; reserve fresh seeds/scenarios for finalist validation.

Track mode writes **champion.json** with exact source/weight locations and hashes. This is a solo-track champion. Full traffic, physical pit stops, official sandbox/H100 checks and portal acceptance remain separate requirements. Every candidate keeps using the shared pit controller; the current search does not optimize pit or contact tactics.

Inspect, stop and resume a run:

```sh
python -m apex.rsi --status /path/to/gp-research-001
touch /path/to/gp-research-001/STOP
# After stopping, remove the marker and resume the saved experiment settings:
rm /path/to/gp-research-001/STOP
python -m apex.rsi --resume /path/to/gp-research-001
# Explicitly extend the total budgets when more time is available:
python -m apex.rsi --resume /path/to/gp-research-001 --max-trials 12 --max-minutes 180
```

Ctrl-C also stops the active worker. Completed results survive; an interrupted training job restarts in a new attempt directory. Completed training is reused if interruption happened during evaluation. A file lock prevents two controllers from using the same workspace. Source/weight changes invalidate resume; start a fresh run after implementation changes. Worker logs and request/result records are under `jobs/`; `state.json` records failures, proposals, promotions and remaining progress. Best-weight pointers refer to preserved artifacts, so unsuccessful trials do not overwrite them.

For an optional LLM proposer, add `--proposer modal --model-url https://YOUR-SERVICE/v1 --model-name YOUR-MODEL` to a new run, with `MODAL_PROXY_TOKEN_ID` and `MODAL_PROXY_TOKEN_SECRET` set in the shell. Use the endpoint and model from the [Modal Model APIs dashboard instructions](https://modal.com/docs/guide/model-apis). It sends experiment summaries, accepts only validated configuration JSON and records returned token usage. Invalid, repeated or unavailable proposals fall back to the local adaptive proposer. No API credentials are required by default, and authenticated API calls have not been exercised locally.

All **90 local tests passed**. The synthetic loop has been exercised with real subprocess training, ImageNet initialization, NumPy export, adaptive follow-up selection and resume. Across four experiments it retained ResNet and increased fine-tuning, reducing held-out normalized error **0.1007 → 0.0792 → 0.0700**. Resuming ran only the fourth experiment; the first three were preserved. Total active time was 24.14 s on the laptop for this small toy dataset. Evidence is saved locally in `artifacts/rsi-smoke-002/local-check.json`. The public-camera diagnostic stage has also run through RSI end to end, preserving its offline-only status, in `artifacts/rsi-public-practice-smoke/`. The full competition scoring integration remains unvalidated.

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
| `apex/resnet_model.py`, `apex/resnet_train.py` | Pretrained challenger and two-stage training |
| `apex/resnet_numpy.py`, `apex/runtime.py` | Offline ResNet inference and checkpoint selection |
| `apex/strategy.py` | Pit planning |
| `apex/data.py`, `apex/train.py` | Data integrity, splitting and training |
| `apex/research.py`, `apex/propose.py`, `modal_app.py` | Ablations and follow-ups |
| `apex/rsi.py`, `apex/rsi_search.py` | Autonomous search, paired promotion and durable experiment state |
| `apex/rsi_jobs.py`, `apex/rsi_worker.py` | Isolated jobs, deadlines, stop handling and optional Model API proposals |
| `apex/benchmark.py`, `apex/package.py` | Latency and pinned artifacts |
| `race_tools/public_sim.py`, `requirements-practice.txt` | Pinned public simulator and separate local-practice evidence |
| `tests/test_apex.py`, `tests/test_resnet.py` | Parity, history, training, offline runtime, pit and research tests |
| [COMPETITION_PLAN.md](COMPETITION_PLAN.md) | Priorities and demo evidence |

Starting revision: `b03340c80fa4426d79a4a534d29c8717a916f951` from [the contestant template](https://github.com/Zakee47/cognition-grand-prix-contestant-template).
