# E45 · Wording 2 with only the limit of the circle check raised (thread D026)
*Plan and criteria written on 2026-12-21, before the run. Suggested by the Reviewer. Decided by Claude (handbook §C8.0).*

**Question:** is the circle check the reason why the weekdays curve loses on wording 2?

**Why again:** E30 gave the order from the labels and the curve won (0.08 / 0.31). But that mode also changes the scale of the directions, the closed, even spacing and the ruler. Here only **one number** changes, as in E41 for layer 26.

**Method:** same as E23 weekdays (wording 2, layer 28, default `pca` mode). The circle check for the curve inside the model accepts a difference of up to **0.75** instead of 0.45. Measured on our own activations: 0.66, with the days in the right order (7/7, E36). The group averages use the correct answers (supervised). The ruler is built as in E23; its check already found a circle there. The pullback is left out.

**0.75 is the value of E41,** not tuned for this case, but we knew the 0.66 before.

## Criteria (fixed before the run)
- **Works** = energy of the curve lower than of its line (paired t-test, p < 0.01).
- Works → the "no" of the check is enough to explain the failure on wording 2 (weekdays).
- Doesn't work, but energy at most half of E23 (≤ 0.46) → it explains part of it.
- Otherwise → something else that E30 changed matters.
- If the log shows that the check still says "no circle", the run doesn't count.
- Always reported: stricter energy, isometry, order of the days on the curve **and on the ruler**.

**References (curve / line):** E23 0.92 / 0.32 · E30 0.08 / 0.31.
**Caveats:** weekdays only (for months the order itself is wrong, E36); on wording 2 all energies are small, because the normal answers are so alike; one seed.

## Run
`sbatch run.sbatch` (1 GPU, about 35 to 70 min)
Extra check (CPU): `sbatch check.sbatch` → `results.json` (order on curve and ruler, names on the way, name pairs alone)
Check after the review (CPU): `sbatch compare_runs.sbatch` → `results_compare_runs.json` (are the activations of E23 and E45 the same?)

## Results (jobs 144915, 145114, 145117; reviewed 2026-12-22, corrections included)
The log shows that the check now says "circle", so the run counts.

| Weekdays, wording 2 (50 paths; lower = better) | Energy curve / line | p | Stricter energy curve / line | Isometry curve | Order on the curve | Name pairs whose curve passes a wrong day |
|---|---|---|---|---|---|---|
| limit 0.45 (E23) | 0.92 / **0.32** | 1e-9 | 3.62 / **0.76** | 0.53 | 2 of 6 (E29) | 71 % |
| **limit 0.75 (this run)** | 0.39 / 0.31 | 0.11 | 1.23 / **0.74** (p = 6e-4) | 0.88 | **7 of 7** | **0 %** |
| order given (E30) | **0.08** / 0.31 | 1e-9 | **0.10** / 0.75 | 0.99 | 7 of 7 | 0 % |

**On the 21 name pairs alone:** normal energy 0.34 / 0.21 (p = 0.03, the line is lower), stricter 0.78 / 0.56 (p = 0.10, no clear difference). These 21 paths all start and end at the right day (among the seven day names).

**By the rule: explains part of it.** The curve doesn't beat its line, but its energy falls to less than half of E23 (0.39 ≤ 0.46). The rule is about the *check*, not about the order.

**What it shows:** with the circle check passed, the days are in the right order and no path passes a wrong day, but the curve still doesn't beat the line. So **the right order alone is not enough here**.

**What it doesn't show:**
- How much the wrong order contributed. Raising the limit changes three things together: the order, an open line into a closed curve, and places on one direction into angles in a plane.
- "71 % → 0 %" overstates the order problem: an open line can't go round the end of the week, so even in perfect order it would fail on 6 of 21 pairs (29 %).
- A low energy doesn't mean that the right days are passed: the line passes a wrong day in 3 of 21 pairs.

**Pattern found afterwards (not planned, not a proven cause):** the days are unevenly spaced on the curve, with two large gaps (Tuesday to Wednesday 1.70 rad, Saturday to Sunday 2.02 rad). The 9 name pairs that cross no large gap have a curve energy of 0.05 to 0.17, the 12 that cross one 0.33 to 0.91. This fits uneven spacing as a reason. The scale of the directions is not separated from it. The ruler is an unlikely reason for the normal energy: the lines of E45 and E30 get nearly the same energy (0.210 / 0.209).

**Is the comparison with E23 fair?** The log shows 0.47 for the check in this run, not the 0.66 of E23, although both use the same prompts. We compared the saved activations: they differ by about 5 %, the first direction is rotated by 8°, and the plane of the first two directions is almost the same (2°). The order along the first direction is identical in both runs (2 of 6), and the check would have said "no" in both. So the same setting would very likely have failed here too; a control run was not made. The runs used different GPU types; whether that causes the difference is not tested.

**About the check itself:** the first two directions are nearly equally strong (16 % and 15 %), so a small difference between runs can rotate them, and the check's number moves a lot (0.66 or 0.47, limit 0.45).

**Limits:** weekdays only, one seed, one layer; 0.75 was chosen knowing the 0.66; all energies on wording 2 are small. `check.py` treats the places of E30's curve as angles, so its printed places for E30 are wrong; the order is not affected.
