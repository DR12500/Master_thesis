# E33 · Steering at layers 18 and 26 (goal card A, follow-up of E27, thread D022)
*Plan and criteria written on 2026-12-17, before the runs. Sprint 2, approved by the user in the chat.*

Same pipeline as E26 run (a) and E27 (weekdays, paper's wording, all other settings equal). Only this changes:

| Run | Setting | Question | What depends on it |
|---|---|---|---|
| `L26_order` | layer 26, correct order given (`intrinsic_mode=parameter` for both curves) | E27: at layer 26 the curve fails (1.33 vs. 1.42, p = 0.44, isometry 0.47), and causalab found no circle. Is the layer bad, or only the automatic circle check? | if it works: the order step is the weak point, not the layer; if not: the layer itself matters |
| `L18` | layer 18, default settings | causalab's demo recommends layer 18 and warns against 28. Does steering work there? | which layer we use as the standard |

## Criteria (fixed before the runs)
**Works** = the curve's energy is lower than the line's, paired t-test p < 0.01, **and** the curve's isometry is >= 0.9 (same as E27).
- `L26_order` works → the failure at layer 26 comes from the automatic order/circle step. Reference for this mode at layer 28: E26 (d), 0.35 vs. 1.39, isometry 1.00.
- `L26_order` doesn't work → the geometry at layer 26 itself is worse.
- `L18`: if it fails **and** the log says "No periodic pairs detected", the layer is not judged yet; then layer 18 with the correct order would be the follow-up (within the card's budget).

**Careful:** `parameter` mode also sets the output curve's order from the labels, and the scores barely notice a wrong order (E26 e). One concept, one wording.

## Run
`sbatch run.sbatch L26_order` · `sbatch run.sbatch L18` (1 GPU each; E27 at layer 26 took 1 h 26 min, 19 GB)

**Added 2026-12-17, before the runs:** `L26_order` uses `parameter` mode, which also rescales all PCA directions to the same size. Compared with E27 (layer 26), two things change: the order and the scale. The fair reference is E26 (d), which uses the same mode at layer 28.

## Results (2026-12-18)
| Run | Energy curve / line | p | Isometry curve | Verdict |
|---|---|---|---|---|
| `L26_order` | 0.33 ± 0.02 / 1.39 ± 0.14 | 1e-9 | 1.00 | **works**: layer 26 is usable when the order is given. The failure most likely comes from the circle check; order, closed shape and rescaling are not separated (E41: the decision of the check is enough; the three parts are still not separated) |
| `L18` | 1.14 ± 0.03 / 1.81 ± 0.11 | 7e-8 | 0.53 | **fails** on isometry; no circle seen → by the rule not judged yet |

Caveat: `L26_order` also rescales the directions (see above). It matches the fair reference E26 (d): 0.35 / 1.39, 1.00. At layer 18 the two directions carry almost no differences between the days (variance 0.08 and 0.16; layer 28: 33 and 23), so a follow-up there is not worth a GPU job.
