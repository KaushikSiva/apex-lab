# Apex Lab competition plan

## Thesis

Compete on two related outcomes: a reliable camera-driven racer and a clear demonstration of automated research on Modal. Keep the driver small. Use the Model API outside the race to propose hypotheses; run controlled GPU experiments, measure results, preserve artifacts and evaluate finalists in the official simulator.

This is a working hypothesis, not an established winning architecture. If the organizer's policy is faster or more reliable on real laps, retain that incumbent and use Apex's experiment tooling to improve it.

## Immediate dependencies

- Team registration/invited-email access and the next round's deadline/timezone.
- The pinned garage dataset. The card identifies revision `06e1fb52918ce8dacbce09f97fd24e1268612b7a` and ZIP SHA-256 `117be506f208c040af213bb5f9a352bba085869b53a8b009f860827d5c2af8ad`.
- Organizer scoring checkout or supported practice environment. Its referenced GitHub URL returned “Repository not found” for this account.
- Modal authentication/credits, Model API URL/model and Proxy Token credentials. Keep tokens out of chat and Git.
- GitHub source and Hugging Face model destinations before submission.

## Order of work

1. Establish an eligible real-track incumbent. Run the supplied baseline and preserve its weights/source hashes. Finish cleanly and serve the pit requirement before optimizing speed.
2. Fit Apex on current Godot geometry. Compare single-frame/temporal, then recovery weighting and augmentation. Keep a whole training circuit for validation and reserve the official test circuit.
3. Evaluate candidates on full laps and traffic. Reject apparent speed gains that increase DNFs, penalties or deadline misses. Report repeated seeds, not only the best lap.
4. Use practice failures to collect recovery examples with a permitted teacher. Refit and compare against the unchanged incumbent.
5. Tune pace and tyres using race evidence. Sweep speed multipliers and pit timing with fixed weights. Compare race time including pit loss, damage and penalties.
6. Freeze early enough to check exact source, publish both pins and inspect the receipt. Preserve a known-good candidate for later rounds.

Label error is a cheap filter. Promotion requires full simulator evidence: valid laps, finish rate, round-trip p99/max latency, track limits, collisions, pit completion and compound compliance. Official results determine points.

## Research questions

| Hypothesis | Comparison | Evidence needed |
| --- | --- | --- |
| History reduces oscillation and late corrections | Single frame versus adjacent pair | Steering error and clean laps |
| Recovery weighting improves finishing | Weight 1 versus 2 | Recovery and finish rates |
| Mirroring/lighting help unseen circuits | Augmentation off/on | Validation, then untouched test results |
| Planned pits avoid missed mandatory stops | Starter versus planned window | Stops served, compounds, race time |
| Image detail justifies inference cost | Current 80×60 versus future higher resolution | Paired laps and complete H100 timing |

## Hackathon demo

Opening: “Apex Lab runs experiments that improve an AI racing driver, and turns each result into a testable next hypothesis.”

Show the actual loop: baseline → Model API hypothesis → Modal H100 jobs → validation/latency comparison → checkpoint hashes → real practice replay → race result. Keep failed experiments visible. Explain what ran on Modal, compute consumed and measured improvements.

The supplied [Modal slide](https://docs.google.com/presentation/d/1If10JYmGWzc2FAmooU_D-fN8w_Qc6tPiDfHJleaad5k/edit) emphasizes automated research and a clear account of Modal's contribution. Evidence-guided iterations strengthen the story beyond a grid search. The adapter enables this next step but has not been run yet.

Do not present the toy lap or local 2.18 ms p99 as a Grand Prix lap or H100 result. No real-circuit performance evidence exists yet.
