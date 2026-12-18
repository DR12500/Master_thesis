# E38 · Steering along a curve that was drawn without the correct answers (goal card D, step 2, thread D025)
*Plan and criteria written on 2026-12-17, before the run. Last GPU job of card D, approved by the user in the chat.*

**Question:** how good is steering along the E37 curve compared with the supervised curve?

**Case:** months, wording 1, layer 28. The only case that passed E37 and also kept the right walk with a looser curve.

**What changes against the supervised run (E25 months):**
1. **The curve:** closed principal curve through all 84 single points (E37: start from the PCA angle, kappa = 5, 20 steps). causalab's spline runs through 12 places on it.
2. **The names on the curve:** the place of "March" is the mean place of the prompts for which the model itself says "March".
3. **Start and target points:** averages of the prompts with the same own answer (as in E36).

**Not changed:** the ruler (output curve built with the correct answers, as in E25), all scores, the pairs.

**Technical:** the places are handed over through causalab's `parameter` mode. That mode normally rescales all directions to the same size, which E25 did not do; the rescaling is switched off (found in the self-test, before the run).

**What the method knows:** the list of month names, the model's own answers, and that the shape is closed. It never sees a correct answer. It also isn't told the order of the months.

## Criteria (fixed before the run)
Reference E25 months: energy curve 0.64, line 1.33 (normal), 3.73 and 14.52 (stricter); isometry 0.82.
- **Works:** the free curve has a lower normal energy than the line of its own run (paired t-test, p < 0.01).
- **Price of having no labels:** (free curve − supervised curve) / (supervised line − supervised curve), for both energies, with SD over pairs. Up to 20 % small, above 50 % large.
- Isometry is reported, not used for the decision.

**Caveats:** one case, chosen because it looked best in E37; months are not a clean test set; kappa was set in advance but matters a lot (E37); the pairs share months, so p-values are only a rough guide; smoothing pulls the curve inwards.

## Run
`sbatch selftest.sbatch` (CPU: builds the curve from E25's saved features and checks it) · `sbatch run.sbatch` (1 GPU; E25 months took 33 min)

## Results (job 143948, 2026-12-17)
| Months w1, same ruler | Free curve | Its own line | Supervised curve (E25) | Line (E25) |
|---|---|---|---|---|
| Normal energy ± SE | **2.03 ± 0.12** | 1.53 ± 0.08 | 0.64 ± 0.04 | 1.33 ± 0.07 |
| Stricter energy | 8.71 | 14.76 | 3.73 | 14.52 |
| Isometry | 0.40 | 0.38 | 0.82 | 0.64 |

**Does not work by our criterion** (normal energy worse than the line, p = 9e-5). On the stricter energy it is better than the line (p = 2e-7), but far from the supervised curve. Price: 203 % (normal), 46 % (stricter). Where it fails: E39.

**Caveats after the review (2026-12-18):** no bug found that explains the failure; ruler byte-identical to E25. The 12 places are unevenly spaced (0.11 to 1.37 rad), and causalab takes the shorter way by curve length, so some paths run the long way round (July → November through 8 months). Eight of the 50 pairs make up about 4.8 of the 8.71 in the stricter energy. causalab also snaps each start/target average to the nearest of the 12 places (no two months were merged).
