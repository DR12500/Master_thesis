# E30 · Wording 2 with the correct order given (B20, thread D026)
**Question:** does the curve lose on wording 2 because it visits the days and months in the wrong order (E29)?

**Method:** the same runs as E23 (wording 2, layer 28, same runners and wrapper), with one setting changed: `intrinsic_mode=parameter` instead of `pca`, for both the activation and the output curve. The order then comes from the labels, so it is correct.

## Criteria (fixed on 2026-12-15, before the runs)
Reference (E23): energy curve / line = weekdays 0.92 / 0.32, months 6.40 / 0.34.

| Outcome | Condition (per concept) | Meaning |
|---|---|---|
| A | curve lower than line, paired t-test p < 0.01 | the wrong order was the reason |
| B | not A, but the curve's energy is at most half of E23 (weekdays <= 0.46, months <= 3.2) | the wrong order was part of the reason |
| C | neither | the order was not the main reason |

Sanity check first: the fitted curve has all neighbours right (7/7, 12/12) and the accuracy equals E23 (0.59, 0.08).

**Expectation:** A is hard to reach, because the line's energy is already very low on wording 2 (even not steering costs only 1.1–1.4, E29). For months, the first-word problem (" It") stays. So B would not be a surprise.

**Note:** the output curve changes too, so the line's energy can also shift. Compare curve and line within the run.

## Run
`sbatch run.sbatch weekdays` · `sbatch run.sbatch months` (1 GPU each; E23 took 1 h 48 min and 40 min)

## Added 2026-12-17, before the runs started
`intrinsic_mode=parameter` changes **two** things in causalab, not one: the order comes from the labels, **and** all PCA directions are rescaled to the same size before the curve is fitted (`SplineManifoldConfig.standardize_coords`). E23 (`pca` mode) does not rescale. So a difference between E30 and E23 can come from the order or from the rescaling. Hint that the effect is small: on wording 0, E26 (a) and (d) differ in the same way and give 0.32 and 0.35. Criteria unchanged.

## Results (2026-12-18)
| | Energy curve / line | p | Stricter energy curve / line | Isometry curve | Outcome | E23 for comparison |
|---|---|---|---|---|---|---|
| weekdays | 0.084 ± 0.006 / 0.312 ± 0.029 | 1e-9 | 0.10 / 0.75 | 0.99 | **A** | 0.92 / 0.32 |
| months | 0.305 ± 0.011 / 0.335 ± 0.011 | 0.001 | 0.33 / 1.08 | 1.00 | **A, but only 9 % lower** | 6.40 / 0.34 |

Accuracy as in E23 (0.59, 0.08). With the order given (closed, evenly spaced, rescaled curve) the curve wins on wording 2. A shuffled order was not tested here; on wording 0 it also won (E26 e). Caveats: order **and** rescaling changed (see above), so the order is the likely, not the proven reason; on wording 2 the normal answers are so alike that all energies are small; months answers mostly start with " It".
