# E41 · Only the limit of the circle check is raised (goal card A, thread D022)
*Plan and criteria written on 2026-12-18, before the run. Suggested by the Reviewer. Last GPU job of card A.*

**Question:** is causalab's circle check really the reason why the weekdays curve fails at layer 26?

**Why again:** E33 gave the order from the labels and the curve worked. But that mode changes several things at once: the order, the scale of the directions, the closed shape with even spacing, and the ruler's mode. Here only **one number** changes.

**Method:** same as E27 at layer 26 (default `pca` mode, paper's wording). The check accepts two directions as a circle if their strengths differ by less than **0.75** instead of 0.45 (`detect_periodic_dims`, `eigenvalue_tol`), only for the curve inside the model. The order still comes from the points, not from the labels. The pullback is left out.

**Openly:** 0.75 was chosen after seeing the measured difference at layer 26 (0.71). So this run explains the failure; it does not recommend 0.75 as a setting.

## Criteria (fixed before the run; same as E27)
Works = energy of the curve lower than of the line (paired t-test p < 0.01) **and** isometry >= 0.9.
- Works → the circle check alone explains the failure at layer 26.
- Doesn't work → something else that E33 changed matters too.

Reference: E27 layer 26: 1.33 / 1.42, isometry 0.47. E26 (a) layer 28: 0.32 / 1.40, 0.99.

## Run
`sbatch run.sbatch` (1 GPU, about 35 min)

## Results (2026-12-18)
| Layer 26 | Energy curve / line | p | Stricter energy curve / line | Isometry curve |
|---|---|---|---|---|
| limit 0.45 (E27) | 1.33 / 1.42 | 0.44 | 19.32 / 6.12 | 0.47 |
| **limit 0.75 (this run)** | **0.31 ± 0.02 / 1.41 ± 0.13** | 2e-10 | **0.57 / 6.16** | **0.99** |
| layer 28, limit 0.45 (E26 a) | 0.32 / 1.40 | 1e-10 | 0.66 / 5.86 | 0.99 |

**Works** (both criteria). Only the limit changed. For weekdays at layer 26 (one wording, one seed), the "no" of the circle check is enough to explain the failure: once it accepts the oval, the curve works. Which part of the circle fit matters (closed shape, placement by angle, rescaling) is not separated.
**Not shown:** that 0.75 is a good setting in general (chosen after seeing 0.71; a higher limit could accept shapes that are no circles); other layers, months, wording 2. One seed. The order of the days at layer 26 was not checked directly (layers 25 and 27: 7 of 7). The group averages use the correct answers, so this is a supervised result. The isometry of the line also rises (0.14 to 0.89), because the score takes its points from the fitted curve; energy separates curve and line better here.

**Reviewed 2026-12-18:** numbers and the single changed setting confirmed; wording above corrected.
