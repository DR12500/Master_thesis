# E52 · Reading and steering right before the month (thread D027, card A, B26)
**Question:** if the model is right almost every time at the place where we read, does the order of the months on the curve decide whether the curve wins?

**Example:** "Q: It is January now. What month will it be in two months?\nA: It will be" → the next word is the month. The text " It will be" is what the model writes by itself in all 84 questions (E50).

## Why
- The supervisors suggested letting the model write until the month appears (meeting 2026-12-23). E50 did the reading part. Steering was not tested yet.
- On wording 2, the first word **and** the order were wrong, and the fix " It will be" repaired both (E24, E29). So we could never separate the two.
- E50 found two wordings that differ exactly there. In both, the model writes the same text before the month in all 84 questions:

| Months, read right before the name (E50) | Name right | On month names | Circle check (< 0.45) | Order |
|---|---|---|---|---|
| **C** "It is January now. What month **will it be** in two months?" + " It will be" | 100 % | 90 % | 0.14, circle | **12 of 12** |
| **D** "It is January now. What month **is it** in two months?" + " It is" | 99 % | 86 % | 0.02, circle | **1 of 12** |

**What speaks against it**
- C and D also differ in the question, in the text before the month, and in their rulers. So this is a test of a prediction, not a proof of a cause.
- The order in E50 was measured on our own copy of causalab's circle check. The pipeline itself may find another order.
- C was picked as the best of 30 cases. D is the contrast; it was picked because of its wrong order, before any energy was known.
- On weekdays, wording 2, the right order alone was not enough (E45).

## What we do
The full supervised pipeline with causalab's default settings (layer 28, last token, 50 trips), as in E24 and E48. Only the prompt changes. One GPU job per wording. `run_exp.sh` cannot change the wording, so we use our own `.sbatch` with fixed limits.

## Criteria (fixed on 2026-12-28, before the run)
- **The curve wins** = lower mean energy than the line over the 50 trips, paired t-test p < 0.01 (same rule as E48).
- **Order right** = 12 of 12 neighbours along the pipeline's own curve.
- **Valid run** = the first word is the right month in at least 80 % of the 84 questions. Otherwise the run is not interpreted.
- **Prediction:** C: order right, the curve wins. D: order wrong, the curve does not win.

| Result | What we say | What we do next |
|---|---|---|
| C wins, D does not | the prediction holds: right answers are not enough, and the winner goes with the order. No proof of the cause | reading before the name becomes our recipe for months; next question: weekdays |
| both win | the order is not decisive for the energy here; our explanation so far is too simple | look at the trips on D before any new run |
| C does not win | our four limits from E50 are not enough | look at spacing and scale (B24) |
| only D wins | our explanation is wrong | say so, stop the card |

Also reported, without a criterion: stricter energy, isometry, share of trips that pass a wrong month (rule from E29), trips between two months only.

**Limits:** compare curve and line only within one row, because each wording has its own ruler. One model, one layer, one seed. This uses up the GPU budget of card A (3 of 3).

## Run
`sbatch run.sbatch C` · `sbatch run.sbatch D` (1 GPU each, about 35 min) · then `sbatch evaluate.sbatch` (CPU)

## Results (2026-12-28, jobs 146488, 146489; evaluation 146490; reviewed 2026-12-29: holds with limits)
Both runs are valid (first word right in at least 80 %). Mean energy over 50 trips, lower = better.

| Months | First word right | Order along the curve | Trips that pass a wrong month | Curve | Line | p | Curve wins? |
|---|---|---|---|---|---|---|---|
| **C** "… What month will it be in two months?" + " It will be" | 100 % | 12 of 12 | 0 of 50 | **0.30** | 1.44 | 2e-17 | **yes** |
| **D** "… What month is it in two months?" + " It is" | 98 % | 2 of 12 | 44 of 50 | 4.85 | **1.47** | 3e-11 | **no, the line is lower** |

- **The prediction holds** (first row of the table above): the model is right almost every time on both wordings, both have a closed curve, and the curve wins only on C, where the order is right.
- **So:** with causalab's default settings, right answers are not enough for the curve to win. E48 showed this for weekdays, E52 now for months.
- **Other scores, curve / line:** stricter energy C 3.19 / 17.12, D 40.85 / 15.11 · isometry C 0.83 / 0.64, D 0.45 / 0.01 · coherence C 0.91 / 0.90, D 0.73 / 0.88. Isometry favours the curve on D, too, as in E48.
- **What this does not show:** the cause.
  - **Order or spacing (found by the Reviewer):** on D, some months also sit almost on the same spot of the curve (September and March 0.010 rad apart, April and August 0.010, November and January 0.047; smallest gap on C: 0.30). The curve then swings far away from the averages (E53). E52 cannot separate the order from the spacing.
  - **Only a weak test of the order:** the wrong order on D was already known from E50, and C and D differ in the question, the text before the month and the ruler. Cleaner: keep D and its ruler, change only the curve.
  - **The difference comes from the curve:** the line costs almost the same on both (1.44, 1.47), and the ruler on D is fine (12 of 12, evenly spaced).
  - C was the best of 30 cases in E50. One model, one layer, one seed. The 50 trips share 12 months, so p looks stronger than it is.

**Note on the table "What we say, what we do next" (fixed before the run, unchanged):** "our recipe for months" is too strong. D was read before the name, too, and only 4 of 15 wordings (w0, C, G, N3) have 12 of 12 there. Better: it works on C; check order and spacing first.

*D has "1 of 12" in E50 and "2 of 12" here: two counting rules (neighbours in one direction, or in both).*

## Check after the run: is the wrong order an even/odd split? (written on 2026-12-29, before this check)
**Seen in the results:** the order on D is Dec, Nov, Jan, Sep, Mar, Jul, May, Jun, Apr, Aug, Feb, Oct. All six odd months (1, 3, 5, …) lie next to each other, and so do all six even ones. The known orders on wording 2 (E29) and on wording B (E48) show the same split. For a random order round a circle this has a chance of 12/924 = 1.3 %.

**Idea (our own, found after looking at the data):** one direction inside the model says "even or odd month". If it is stronger than the second direction of the circle, causalab uses it for the curve, and the order becomes wrong. The circle may still be there in the next direction. *Fits with Feucht et al. 2026, who find number patterns with period 2, but at layer 18 and for the numbers (their Sec. 4); this is not a proof.*

**What we do:** saved inner states (E48, E50, E51), no GPU. 15 month wordings, at the ":" and before the name. Coordinates as in causalab's plane (PCA of the questions, then averages per correct month), directions 1 to 6. **Split** = in one direction, all even months lie on one side and all odd ones on the other (chance 2/924 per direction).

**Criteria:**
1. **The split is real** if on D (before the name), on B and on wording 2 (both at the ":") direction 1 or 2 shows the split, and on C, G and wording 0 neither does.
2. **It is a general pattern** if, among the *other* cases with a wrong order (fewer than 10 of 12 neighbours right), at least half show the split in direction 1 or 2, and at most 10 % of the cases with the right order (12 of 12) do.
3. **The circle is still there** if on D, B and wording 2 another pair of the first four directions gives the right order (12 of 12).

If 1 fails, the split is dropped as a coincidence. Even if all three hold, it only describes *what* is wrong. That it makes the curve lose would need a steering run without this direction. `sbatch evenodd.sbatch` (CPU)

### Result of the check (job 146753, `results_evenodd.json`): the criteria are not met
| Criterion | Result | Met? |
|---|---|---|
| 1. Split in direction 1 or 2 on D, B and wording 2; not on C, G, wording 0 | B yes, wording 2 yes, **D no**; C, G, wording 0 no (as expected) | **no** |
| 2. At least half of the other cases with a wrong order; at most 10 % of those with the right order | 7 of 19 (37 %); 0 of 8 | **no** |
| 3. Another pair of the first four directions gives 12 of 12 | B yes (1+3), wording 2 yes (1+4), **D no** (best pair 6 of 12) | **no** |

- **So we don't have an explanation for the wrong order on D,** the case that this check was made for.
- **What we still see:** at the ":", all seven wordings with a nearly completely wrong order (at most 2 of 12: wording 2, A, B, D, E, N1, N2) show the split in direction 2, and for six of them (w2, A, B, D, E, N1) another pair of directions gives 12 of 12. But the cut at "2 of 12" and the limit to the ":" were both chosen **after** seeing the numbers (the second one leaves out D before the name), the wordings share the same 84 questions, and a split appears somewhere in directions 1 to 6 in 20 of 30 cases. So we give no chance level for it.
- **Why D fails:** its split lies diagonally between directions 1 and 2 (odd months at −1.86 to −0.04 rad, even ones at 1.27 to 3.28; found by the Reviewer). The criterion only looked at single directions. The check still counts as failed.
- **Also:** w0 and G count twice in "0 of 8" (at the ":" and before the name), so it is 6 wordings. The check was written after E52, and no copy of the README from its start exists, so the timing can't be proven.
- **Next:** nothing now. The idea goes to the backlog (B30) and needs a new test on wordings that we haven't looked at, with criteria that allow a tilted split.
