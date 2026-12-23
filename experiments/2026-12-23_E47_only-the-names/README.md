# E47 · Read only the days or months, scaled to 100 % (thread D027, card A, B26)
**Question:** does the curve get a lower energy than the line on wording 2 if we keep only the probabilities of the 7 days (12 months) and scale them up to 100 %?

**Why:** suggestion of the supervisors (meeting 2026-12-23). On wording 2, only 0.37 (weekdays) and 0.22 (months) of the probability falls on the names. So the energy mostly compares "other words", and the line may win only because of that.

**What speaks against it:**
- It hides the other words. A path on which the model stops naming days looks better than it is.
- It can't repair the order: scaling changes the size of the probabilities, but not which day is the most likely one. On wording 2 the curve passes a wrong day in 15 of 21 pairs (E23, E29). That stays.

**Method:** saved trips, no new steering. For each question and each step: drop "other", divide by the sum. Build the ruler again from the scaled normal outputs, then measure all saved trips.
2 × 2 comparison: probabilities (8 / only names) × ruler (**as before** = causalab's default way · **right order** = names equally spaced in the correct order on a closed curve).

## Criteria (fixed on 2026-12-23, before the run)
Main numbers: normal energy, trips between two real names only (weekdays 21, months the saved pairs).
- **Check:** with the old probabilities and the saved ruler, the saved energies must come out again (difference < 0.01).
- **"Curve wins"** = curve lower than line, paired t-test p < 0.01.
- **Helps on wording 2** = the curve wins with only the names, with **both** rulers. Only with the ruler as before: the ruler may share the wrong order (E34), so it doesn't count.
- **Harmless elsewhere** = the curve still wins on wordings 0 and 1.
- Months and weekdays are judged separately.

**Expectation:** harmless on wordings 0 and 1. On wording 2 it does not help with the right ruler, because the order of the curve is still wrong. If it helps although the order is wrong, this expectation was wrong.

## Run
`sbatch run.sbatch` (CPU)

## Results (job 145512, 2026-12-23, 1 min)
Normal energy, curve / line, trips between two real names. **Bold** = the curve wins (p < 0.01).

| | 8 probabilities, ruler as before | only names, ruler as before | only names, ruler in the right order | curve shows a wrong name |
|---|---|---|---|---|
| Weekdays, wording 0 | **0.32 / 0.92** | **0.37 / 1.20** | **0.44 / 1.20** | 0 of 21 |
| Weekdays, wording 1 | **0.35 / 0.76** | **0.40 / 0.94** | **0.40 / 0.94** | 0 of 21 |
| **Weekdays, wording 2** | 0.76 / 0.22 | 1.40 / 0.55 | 1.35 / 0.55 | **15 of 21** |
| Weekdays, wording 2, circle check loosened (E45) | 0.34 / 0.21 | 0.72 / 0.54 | 0.72 / 0.53 | 0 of 21 |
| Weekdays, wording 2 + "It will be" (E31) | 1.29 / 0.75 | 1.47 / 0.94 | 1.51 / 0.93 | 15 of 21 |
| Months, wording 0 | **0.37 / 1.08** | **0.44 / 1.53** | **0.45 / 1.53** | 0 of 50 |
| Months, wording 1 | **0.65 / 1.33** | **0.76 / 1.63** | **0.77 / 1.62** | 0 of 50 |
| **Months, wording 2** | 6.38 / 0.34 | 6.04 / 1.45 | 8.44 / 1.42 | **39 of 50** |
| Months, wording 2, order given (E30) | **0.31 / 0.34** | **1.17 / 1.46** | **1.12 / 1.43** | 3 of 50 |
| Months, wording 2 + "It will be" (E24) | **0.39 / 1.39** | **0.44 / 1.61** | **0.43 / 1.60** | 0 of 50 |

- **Verdict by the criteria: harmless on wordings 0 and 1, no help on wording 2,** for weekdays and for months, with both rulers. The expectation was right.
- **Why it can't help:** scaling changes how much probability the names get, not which name leads. The curve still passes wrong names.
- **Months with the order given:** the curve already won before; with only the names the gap is larger, also relative to the line (about 9 → 20 %).
- **The right order alone is still not enough for weekdays** (E45 row): 0.72 / 0.54, p = 0.15 to 0.20. **Left out here:** weekdays with the order given (E30), where the curve wins on wording 2 (0.08 / 0.31).
- **Check:** passed in 9 of 10 cases. **Failed for months, wording 2:** the largest difference in one trip is 0.57, the average differs by 0.02 (6.38 instead of 6.40), so more than one trip differs. We haven't looked for the reason. It is small against the gap of 4.6, so the verdict doesn't change.
- **Not shown:** whether reading the answer where it really comes helps (E50). One model, one layer, one seed. Reviewed on 2026-12-23, corrected.
