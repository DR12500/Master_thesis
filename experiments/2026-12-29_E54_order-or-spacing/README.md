# E54 · Order or spacing: what makes the curve lose on wording D? (thread D027, card A, B24)
**Question:** on wording D the curve loses (4.85 against 1.47, E52). Two things are wrong with it: the order of the months, and their spacing (some months sit almost on the same spot, so the curve swings far away, E53). Which of the two makes it lose?

**Example:** on D, September and March are neighbours on the curve (wrong order) and almost on the same spot (bad spacing). In run (a) they stay neighbours, but get a normal distance. In run (b) September also gets its right neighbours, August and October.

## Why
- **Where it comes from:** the Reviewer's check of E52 and the result of E53. In all our runs, both problems came together, so we could never separate them.
- **What it is good for:** if the spacing is the problem, the fix needs no correct answers. If the order is the problem, we need a better way to find the order. So the result decides what we work on next.
- **What speaks against a simple answer:** on weekdays, wording 0, a curve with a wrong order and even spacing was about as good as the line when measured with the right ruler (0.97 / 0.92, E34). So (a) may land in between.

## What we do
Same prompts, same averages, same ruler, same 50 trips, same line as in E52 D. Only the **positions of the 12 months along the steering curve** change:

| Run | Order | Spacing |
|---|---|---|
| E52 D (done) | wrong (Dec, Nov, Jan, Sep, Mar, Jul, May, Jun, Apr, Aug, Feb, Oct) | uneven (smallest gap 0.019, 1 = even) |
| **(a)** | the same wrong order | even |
| **(b)** | right | even |

How: `run_curve.py` overwrites the angles that causalab calculates for the steering curve (`methods/spline/train.py`, `remap_periodic_to_angle`), inside this process only. The ruler has its own import of this function and is not touched. `run_exp.sh` can't do this, so we use our own `.sbatch` with fixed limits.

## Criteria (fixed on 2026-12-29, before the runs and before the check below)
**Check before the GPU runs (CPU, `precheck.py`):** with even spacing, the mean swing of both curves is below 1.65 (twice the largest value of the winning months runs, 0.82, E53). If (a) still swings more, it doesn't separate the two, and we don't run it.

**The runs count only if** the ruler is the same as in E52 D (largest difference < 0.001), the 50 trips are the same, and the line has the same energy (mean within 0.02).

**The curve wins** = lower mean energy than the line over the 50 trips, paired t-test p < 0.01 (as in E48 and E52).
**Most of the damage is gone** = energy at most 3.16, that is, at least half of the distance between curve and line in E52 D (4.85 − 1.47) has disappeared.

| (a) wrong order, even | (b) right order, even | What we say (for wording D) | What we do next |
|---|---|---|---|
| wins | wins | the spacing made the curve lose; the wrong order alone does not | test even spacing on the other losing runs (w2, B, weekdays) |
| doesn't win, most of the damage is gone | wins | both matter: the spacing does most of the damage, the right order is needed to win | look for a way to get the order without the correct answers |
| doesn't win, most of the damage stays | wins | the order is the main problem | the same; the swing is a side effect |
| any | doesn't win | order and spacing are not enough; something else is wrong, too | stop, look at single trips |

**Prediction:** second row. (a) lands near the line, (b) wins.

Also reported, without a criterion: stricter energy, isometry, coherence, trips through a wrong month, swing, (a) against (b).

**Limits**
- (b) is told the right order. It is a test of the reason, not a new method.
- The fourth combination (right order, uneven spacing) is missing. So we can't say whether the two problems add up.
- One wording, one model, one layer, one seed. D was chosen because the curve loses there. The 50 trips share 12 months, so p looks stronger than it is.

## Run
`sbatch precheck.sbatch` · `sbatch run.sbatch a` · `sbatch run.sbatch b` (1 GPU each, about 40 min) · `sbatch evaluate.sbatch` (CPU)

## Check before the runs (2026-12-29, job 146764): passed
Swing, mean over the 50 trips: E52 D 16.7 · (a) 0.73 · (b) 0.68. Limit: 1.65. So even spacing removes the swing, and (a) keeps exactly the wrong order of E52 D. GPU runs: jobs 146765 (a) and 146766 (b), started with the OK of the user (chat, 12-29); they go beyond the budget of card A.

## Results (2026-12-29, jobs 146765, 146766; evaluation 146767; reviewed 2026-12-29: holds with limits, wording corrected below)
**Short answer:** both matter on wording D. With even spacing, the curve is about level with the line on average. This wrong order was not enough to beat the line; the right order was. This is the second row of the table, as predicted.

![Positions of the months on the three curves, and the energy of curve and line](order_or_spacing.png)

All checks passed: ruler, averages, trips and the line are identical to E52 D (difference 0 in every trip).

| Steering curve | Energy curve | Energy line | p | Curve below the line | Trips through a wrong month | Stricter energy curve / line | Isometry curve |
|---|---|---|---|---|---|---|---|
| E52 D: wrong order, uneven | 4.85 | 1.47 | 3e-11 | 3 of 50 | 44 of 50 | 40.9 / 15.1 | 0.45 |
| **(a)** wrong order, even | **1.39** | 1.47 | 0.20 | 38 of 50 | 41 of 50 | 22.4 / 15.1 | 0.39 |
| **(b)** right order, even | **0.49** | 1.47 | 5e-17 | 47 of 50 | 0 of 50 | 3.6 / 15.1 | 0.83 |

- **Spacing:** only the spacing changed from E52 D to (a), and the energy fell from 4.85 to 1.39, in all 50 trips. So on D, with this wrong order, the uneven spacing made the curve *worse* than the line. The change removed the months that sat almost on the same spot **and** the milder unevenness; E54 can't say which of them mattered, and it doesn't prove separately that the swing is the mechanism.
- **Order:** only the order changed from (a) to (b), and the energy fell from 1.39 to 0.49, again in all 50 trips (p = 7e-27). So with even spacing, this wrong order was not enough to *beat* the line on average; the right order was. We tested one wrong order (2 of 12 neighbours right). A nearly right one might be enough.
- **Example, November → December** (neighbours in all three curves): 6.20 → 0.43 → 0.42, line 0.51. Here only the spacing was the problem.
- **Example, September → October** (far apart in the wrong order): 8.11 → 1.30 → 0.43, line 0.46. Here the order was needed, too.
- **(a) against the line hides two opposite effects** (split made after seeing the results): between neighbouring months, (a) is worse in 10 of 11 trips (1.12 / 0.51); on the other trips it is better in 37 of 39 (1.47 / 1.74).
- **Two energies:** compared only with the line, the normal energy of (a) looks fine (1.39 / 1.47), although 41 of 50 trips pass a wrong month. The stricter energy shows it (22.4 / 15.1). With the right order, the normal energy falls, too (0.49).
- **Isometry** should not be compared between these runs: its measuring points lie on the steering curve and move with the positions. The line's isometry changes from 0.01 to 0.28 to 0.61, although the line is identical.

### What this does not show
- **(a) is not shown to be equal to the line.** The mean difference is −0.08 (95 % interval about −0.21 to +0.05, too narrow because the trips share months). No clear difference is not the same as equal, and "no longer worse" was not tested.
- **Shares** such as "the spacing did 79 % of it" depend on what we change first. The run with the right order and uneven spacing is missing.
- **Other cases:** one wording, months, one model, one layer, one seed. For weekdays on wording 2, spacing probably matters, too: with the right order, the curve lost with uneven spacing (0.34 / 0.21, E45) and won with even spacing (0.09 / 0.21, E30). E30 also rescales the directions, so this is likely, not shown.
- **No new method yet:** (b) was told the right order. Even spacing itself needs no correct answers, but it needs an order and the right number of groups, and the 12 averages still came from the correct answers. Perfectly even spacing is probably not needed: five months runs won with smallest gaps of 0.28 to 0.59 (E53).
- The 50 trips share 12 months, so p looks stronger than it is.

### Next (by the table fixed before)
A way to get the order of the months without the correct answers. Ideas from the review, not planned yet: the missing fourth combination on D, other wrong orders, and E45 with only the positions made even (B31). Before any new method: literature search on spacing the points of a spline (handbook §C12); causalab already has an option for spacing by distance (`chord_length`, only in `parameter` mode).
