# Apex Lab championship plan

## Objective and evidence

The user's priority is the Grand Prix championship. Optimize expected total
points across the six rounds. Once the official points table is available,
score strategies using their full finishing-position distribution, including
penalties and zero-point outcomes. Until then, compare finish rate, race
classification, positions, race time, penalties, damage and pit compliance.
Model prediction error is a screening metric, not the championship objective.

The latest organizer update says **no team training GPU is provided**, superseding
the earlier 6 PM assumption. Use local MPS hardware or our own cloud GPU; the
training download is in the team garage. A public CPU-camera simulator now allows
local solo practice at any time. Confirm the first submission cutoff and run
official portal practice before each lock; do not infer the cutoff from data access.

The current candidates are a 115,242-parameter temporal CNN and a 1,080,386-parameter
pretrained ResNet challenger, both with CPU NumPy inference and a separate pit
controller. Their current synthetic/toy checkpoints collided early in public
Spielberg practice. A separately trained public-camera Rookie has completed four
clean Spielberg/Spa laps. The resumable
`apex.rsi` loop can train, evaluate, propose bounded follow-ups and retain the
best offline or paired-solo-track candidate; see the root README for commands.
The racecraft, adaptive pace and contact decisions below are planned experiments;
they are not implemented, validated race behavior. Prefer a supplied organizer
checkpoint if it outperforms our candidate on the actual circuit.

## Before the first submission

1. Resolve team access; obtain the first cutoff, points/tie-break table, permitted
   defensive/contact behavior, data access and official practice instructions.
   Use the organizer's final decisions where an announcement and repository differ.
2. Prepare source and model repository destinations and authentication. Stage
   source exports and model weights separately. Practice receipt verification as
   soon as the portal permits it. A successful upload is not an accepted entry.
3. Keep the tested first-checkpoint launcher ready:
   `python -m race_tools.launch --dataset /path/to/released/data --output
   /path/to/new/run --device mps --epochs 5` (write this as one shell command).
   Use `cuda` on our own NVIDIA training machine.
   For a ZIP, use `--archive` and the current garage `--sha256` instead.
4. Prepare benchmark matrices and preserve the incumbent's exact source and
   weight hashes. Do not spend the remaining preparation time on a dashboard,
   large foundation-model integration or a new RL system.

## Release to first submission

Do these steps in dependency order, adjusting training duration to the confirmed
cutoff. These are priorities, not guaranteed wall-clock durations.

| Step | Deliverable | Decision |
| --- | --- | --- |
| Verify access and environment | Correct GPU, Python, data release and simulator | Fail early on incompatibilities |
| Establish a baseline | Supplied trained checkpoint, if provided, or our first fit | Preserve every usable candidate |
| Validate a real lap | Actual camera, dynamics and worker timing | Fix inability to finish before tuning pace |
| Validate race operation | Traffic, physical pit completion and two compounds | Confirm rules are actually satisfied |
| Stage exact artifacts | Source SHA, weights SHA and passing submission checks | Leave time for upload/access failures |
| Inspect the receipt | Portal validation status for the selected round | Keep a verified fallback for future rounds |

If release-to-lock is under 30 minutes, concentrate on one baseline and the
essential checks. Do not start four competing training jobs. If there is more
time, measure the first epoch and evaluation duration before budgeting ablations.
Five epochs in the launcher is a starting setting, not a claim that five epochs
will produce a competitive driver. Reserve time for publication and preflight;
never spend the entire window training.

## Adaptive race strategy

The same submitted driver must react using allowed live observations. Use speed,
camera/history, the four valid opponent slots, car damage, wear/grip and race
situation. Use hysteresis and a minimum dwell time so small gap changes do not
cause alternating steering or constantly changing modes.

| Situation | Pace and positioning | Pit decision |
| --- | --- | --- |
| Start / congested pack | Avoid closing faster than available braking room; seek a verified open path | Keep the planned stop unless traffic/wear justifies a change |
| Leading with a useful gap | Maintain enough pace to defend the gap while limiting wear and mistakes | Compare the planned stop with covering a credible undercut; estimate rejoin traffic only from available evidence |
| Chasing a reachable opponent | Use measured tow benefit on straights; prepare passes before braking zones | Consider an undercut when fresh-tyre gain and cleaner running exceed pit loss |
| Side by side | Use observed overlap and relative motion to hold a feasible line; abort moves without enough road/braking space | Avoid needless strategy changes during a close maneuver |
| Stuck in a slower train | Compare a pass attempt with gaining clear track through the stop | Pit earlier only when expected net time/position improves and the window is open |
| Late race, position needed | Increase measured risk tolerance and use remaining tyre performance | Avoid an extra stop unless its gain exceeds its cost before the finish |
| Worn tyres, damage or low grip | Reduce corner demand based on measured grip and remaining race distance | Consider the permitted second stop only when predicted remaining losses exceed stop cost |

Use measured total race time and points to tune pace. A lower speed target on
approach to a corner can produce a better exit and race result. Do not blindly
maximize the target-speed output or always follow the car ahead in its wake.

Championship standing is a pre-round configuration input unless the documented
observation explicitly supplies it. Choose a risk profile before pinning each
round: defend a points lead, or accept more measured variance when trailing.
Within a locked race, adaptation comes from the submitted code and observations;
there are no external control calls or changes to the pinned model.

## Contact, attacking and defending

The user explicitly wants contact considered as a simulated racing tactic.
Confirm the event's rule on deliberate contact before making it an eligible
action. Current public docs establish damage from contact but do not give a
complete intentional-contact adjudication policy.

Test clean passing, holding a defensive line, yielding and contact-tolerant
passing on the same traffic scenarios. When permitted, deliberate-contact
variants can be evaluated as a high-risk tactic. Select based on expected
positions/points **after** our damage, time loss, off-track consequences and
failure probability. Touching a rival is not itself a reward.

Risk tolerance should depend on position, remaining laps and the pre-round
championship objective. A late pass needed to reach a target position has a
different payoff from contact while already leading. Heavy contact can destroy
the chance to score; estimate that tradeoff from simulator trials rather than
assuming that larger steering inputs or pushing an opponent will help.

Before enabling an aggressive mode, exercise a stationary/slow car ahead,
closing traffic, side-by-side overlap, a crowded corner, low grip, worn tyres
and a rival making a sudden correction. Include varied opponents rather than
only copies of our own driver. Only promote tactics supported by race evidence.

## Pit policy

Start with an explicit one-stop, two-compound plan derived from the supplied
race length, allowed window and tyre parameters. Recompute the value of stopping
from observed wear/grip, remaining laps and available gap information. Estimate
pit loss from real telemetry; do not invent a fixed F1 pit duration.

- Request the mandatory stop with a margin before the final eligible approach.
- Repeat an unacknowledged request, then stop repeating once it is queued.
- Confirm the **completed stop**, not just the request, and confirm both compounds.
- Include the currently fitted compound when history is missing/empty; this
  edge case is fixed in `apex/strategy.py` and covered by regression tests.
- Compare an undercut, the planned stop and a later stop on identical conditions.
- Track served stops if adding a second-stop policy. Stay within the event's
  stop-count and compound rules; avoid oscillating pit requests.

The existing controller handles a planned mandatory stop. It does not yet
implement traffic-aware undercuts, a second-stop optimizer or championship risk.

## Experiments in priority order

| Priority | Experiment | Promote only if |
| --- | --- | --- |
| 1 | Supplied baseline versus Apex | Better real driving and worker reliability |
| 2 | Conservative/normal/faster pace around the incumbent | Race result improves after penalties and damage |
| 3 | More recovery examples and recovery weighting | Fewer spins/off-track failures without unacceptable pace loss |
| 4 | Temporal input and traffic-aware training | Better starts, following and passes on fresh scenarios |
| 5 | Adaptive pit timing and compound selection | Completed-stop compliance plus better total race outcome |
| 6 | Defensive/contact-tolerant modes where permitted | Better expected points after damage and failure costs |
| 7 | Higher-resolution perception | Real-lap improvement justifies full action latency cost |

If permitted teacher access is available, collect labels on states where our
driver fails, retrain, then compare again. Use only permitted training inputs;
the racing policy sees the documented observation. Do not blend old circuit
geometry into the current release. Maintain a whole-circuit holdout and evaluate
it sparingly before the hidden rounds.

## Candidate promotion and deadline discipline

Keep two distinct stages: offline fitting nominates a candidate, and simulator
evidence decides whether to replace the incumbent. Our offline MAE search alone
does not approve a race entry. Run candidates on identical track/seed cases.

For a normal iteration, target three fresh solo seeds and at least five varied
traffic scenarios, then broaden testing for a finalist. These are useful
screening samples, not proof of a failure rate. Report every failed run.
Do not promote a change on one lucky fastest lap or hide slower/failed seeds.

Require valid actions, correct startup, completed laps, compliant stops and
no measured action-deadline failures in the evaluation set. Prefer substantial
latency headroom; a p99 target under 25 ms is our engineering target, not an
official rule. Measure the full round trip with all cars active. Current docs
describe one H100 allocation shared by race policy processes, with 50 ms race
and 100 ms practice/qualifying action deadlines. The CPU NumPy deployment is
intended to keep our driver fast without relying on a dedicated race GPU.

Freeze architecture near a cutoff. Only promote independently tested changes.
Retain exact prior source/weight pins and record the portal receipt for every
round. Confirm whether replacements are permitted in the selected window;
the announcement and current starter docs differ on that point.

## Current work and remaining gaps

Implemented: compact inference, verified data splits, training/export, planned
pits, a current-compound history fix, dataset intake verification, an exact
preprocessing cache, a release-time launcher, and a paired solo benchmark with
deadline/failure accounting. The autonomous improvement loop connects both model
families to those tools with time budgets, stop/resume, artifact hashes and
explicit promotion gates. Local synthetic training and toy laps succeed.

Unvalidated: real-circuit behavior, official worker startup, full race timing,
traffic/defense/contact tactics, physical pit completion, and portal acceptance.
Public practice now runs locally, including a separate diagnostic stage in RSI.
Its CPU camera differs from Godot, so its laps cannot establish official race
performance. Missing access: the garage dataset and full competition scoring API. Exact
points, tie-breaks, contact adjudication and the first cutoff remain to confirm.

The Modal demo is secondary to championship progress. Reuse recorded experiments
for a presentation if time allows; do not divert the initial racing window to it.

## Reference material

- [Current starter and runtime](https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/main/README.md)
- [Policy and submission contract](https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/main/SUBMISSION.md)
- [Practice and locking behavior](https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/main/PRACTICE.md)
- [Current dataset release instructions](https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/main/driving-dataset-card.md)
- [Live portal schedule](https://cognition-grand-prix.vercel.app/#schedule)
- [Prepared local commands](race_tools/README.md)
