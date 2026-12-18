# E40 · Why did the free curve fail: the names or the smoothing? (goal card D, thread D025)
*Plan and criteria written on 2026-12-18, before the runs. Two extra GPU jobs, approved by the user in the chat.*

**Question:** E38 steered along a curve without correct answers and failed (energy 2.03; its line 1.53; supervised curve 0.64). E39: the names sit in the wrong places, or the curve runs too far inside. Which one is it?

**Same as E38:** months, wording 1, layer 28, the order of the points (kappa = 5, 20 steps), start and target points, the supervised ruler, all scores. **One change per run:**

| Run | Change | Unchanged |
|---|---|---|
| `A_less_smoothing` | the 12 points handed to the spline are drawn with kappa = 30 (about 6 of 84 points on average; kappa = 5: about 15; where months are crowded, neighbours are mixed) | the places of the names along the curve, as in E38 |
| `B_other_names` | the place of a name = the point of the curve nearest to the average of the prompts with that own answer | the curve of E38 |

No correct answers are used in either run. kappa = 30 was set in advance from the number of points per name (84 / 12 = 7), not from a score.

## Criteria (fixed before the runs)
- A change **explains the failure** if the new curve beats the line of its own run (normal energy, paired t-test p < 0.01).
- It **helps** if the energy falls by at least half of the distance between E38 (2.03) and the supervised curve (0.64), i.e. to 1.34 or lower, without beating the line.
- If both help: both matter. If neither: the approach "12 places on a free curve" is the problem.
- Always reported: price in percent as in E38, stricter energy, share of paths with the right start and target month.

**Caveats:** one case; the pairs share months; months are not a clean test set.

## Run
`sbatch selftest.sbatch` (CPU) · `sbatch run.sbatch A_less_smoothing` · `sbatch run.sbatch B_other_names` (1 GPU each, about 33 min)

## Self-test (job 144134, CPU, 2026-12-18), before any GPU run
| | Size of the curve (1 = as far from the centre as the true averages) | Distance to the groups' own averages |
|---|---|---|
| E38 | **0.67** | 0.49 |
| A, less smoothing | **0.90** | 0.34 |
| B, other names | 0.67 | 0.49 |

**B is dropped:** the other way of naming gives almost the same places (largest shift 0.06 rad), so the run would only repeat E38. Two ways of naming agree; this doesn't show that the names are right. E38's curve is about a third too small. Only run A goes to the GPU.

## Results run A (job 144135, 39 min, 2026-12-18)
| Months w1, ruler built the same way (not byte-identical) | Free curve, less smoothing (E40 A) | Its own line | Free curve (E38) | Supervised curve / line (E25) |
|---|---|---|---|---|
| Normal energy ± SE | **0.97 ± 0.08** | 1.53 ± 0.08 | 2.03 | 0.64 / 1.33 |
| Stricter energy ± SE | 9.17 ± 1.70 | 14.74 ± 1.32 | 8.71 | 3.73 / 14.52 |
| Isometry | 0.44 | 0.36 | 0.40 | 0.82 / 0.64 |
| Right start **and** target month (job e40_names, added after the review) | **68 %** | 100 % | 40 % | 100 % / 100 % |
| Passes a wrong month | 18 % | 0 % | 28 % | 0 % / 0 % |

**Holds with limits (reviewed 2026-12-18, corrected).** By our criterion, the change explains the failure on the normal energy: 0.97 against 1.53, lower in 45 of 50 pairs (p = 1e-10, only a rough guide: the pairs share months). This fits "the curve ran too far inside", but size and shape changed together, so the cause is not isolated.
- **It doesn't steer reliably to the right months.** Only 68 % of the paths start and end at the right month. At the place "January" the model says December, at "April" it says March.
- **March and April snap to the same point** (causalab takes the nearest of the 12 points), so the method can't tell them apart. Without these 16 pairs: 0.86 against 1.42 (Reviewer, by hand). The energy can't see this: it measures the distance to the nearest point of the ruler, not whether the month is right.
- **Price of having no correct answers** (fixed formula): 47 % (normal), 50.4 % (stricter, just "large" by our rule); both too uncertain to separate from 50 %. Against its own line, the advantage shrinks by 17 % (normal) and 48 % (stricter).
- **Stricter energy not repaired:** 8 pairs give 5.7 of the 9.2. Six of them run the long way round, two are exactly 6 months apart. So uneven spacing accounts for most of it (seen after the run, not a test).
- **Third round on the same case** (E37, E38, E40), which was picked because it looked best in E37; kappa = 30 was introduced after E38 failed. It has to be repeated unchanged on other cases (E42).
- **Not compared:** own groups (E36) were never steered on months w1, so the gain over them is unknown.

Files of the extra check: `names_check.py`, `names_check.sbatch`, `names_check.json`.
