# E34 · Does a fixed, correct ruler notice the wrong order? (goal card B, threads D018, D019)
*Plan and criteria written on 2026-12-17, before the run. Sprint 2, approved by the user in the chat. CPU only, uses saved outputs, no new model run.*

**Question:** E26 (e) steered weekdays along a curve with a **wrong** order, and the scores barely changed (energy 0.39 vs. 0.35). There, the output curve that serves as the ruler had the same wrong order. What do the scores say when the ruler has the correct order?

**What depends on it:** if the fixed ruler notices the error, our scoring proposal (D018: one frozen scorer for all versions) gets a concrete, tested reason. If not, the energy can't check the order at all, and the order always needs its own score.

**Method:** saved answer distributions of the 21 day pairs (50 steps, 16 prompts) from E26 (d) correct order and (e) wrong order. Both are scored with causalab's own function (`distance_from_behavior_manifold.compute_score`) against both rulers: the output curve of (d) and the one of (e).
- **Normal energy:** distance to the nearest point of the ruler ("is this *a* normal answer?").
- **Stricter energy** (causalab: `geodesic`): distance to the point that should come at this step ("is this the *expected* answer now?").
- Also: the days that become the top answer on the way, per pair.

## Criteria (fixed before the run)
- **Sanity:** each run scored with its own ruler reproduces causalab's saved per-pair scores (largest difference < 0.01). Otherwise stop.
- **A ruler "notices" the wrong order** if, with the correct ruler, the wrong-order curve has a higher energy than the correct-order curve (paired t-test over the 21 pairs, p < 0.01) **and** it no longer beats the straight line at p < 0.01.

**Caveats:** one shuffle, one concept; 21 pairs (the saved E26 table uses 50, incl. 29 extra pairs), so the numbers differ from E26. The correct ruler uses labels.

## Run
`sbatch run.sbatch` (1 core, 6 GB, 15 min limit) → `results.json`, log

## Results (job 143915, 2026-12-17, 4 min 49 s; sanity check passed, largest difference 0.0003)
Energy, mean ± SD over the 21 pairs, lower = better:

| Steering | Ruler | Normal energy | Stricter energy |
|---|---|---|---|
| curve, correct order | correct | 0.35 ± 0.16 | 0.47 ± 0.16 |
| **curve, wrong order** | **correct** | **0.97 ± 0.26** | **11.72 ± 6.57** |
| straight line | correct | 0.92 ± 0.52 | 4.47 ± 3.92 |
| curve, correct order | wrong | 1.09 ± 0.34 | 12.07 ± 6.36 |
| curve, wrong order | wrong | 0.39 ± 0.10 | 0.71 ± 0.12 |
| straight line | wrong | 0.91 ± 0.39 | 8.00 ± 6.05 |

**With a correct ruler, both energies get worse for the wrong order** (both criteria met as written):
- wrong vs. correct curve: normal p = 6e-9, stricter p = 1e-7;
- wrong curve vs. line: normal no clear difference (+0.05, p = 0.61), stricter clearly **worse** than the line (p = 2e-4).

The pairs share days, so the p-values are only descriptive. They say nothing about other shuffles, concepts or layers.

With the wrong ruler the picture turns around. So both energies measure **agreement with the ruler**, not whether the order is right. In E26 (e) the error was invisible because curve and ruler shared the same wrong order.

**Reading:** to compare versions with the energy, all must use the same ruler. If the order should count, that ruler needs the correct order. For the stricter energy this result is expected by construction (the wrong curve takes another route in 19 of 21 pairs). The fixed ruler favours the supervised version, because both use the same day positions; use it only for the final score.

**Not shown:** whether isometry and pullback also react with a correct ruler; other shuffles; months. The correct ruler still needs labels.

*Reviewed on 2026-12-17 (Reviewer agent): numbers right, wording above corrected ("the ruler was the problem, not the energy" was too strong).*

## E34b · Does the ruler punish a correct order with other spacing? (written before the run)
**Why:** the stricter energy compares step by step. A version with the right order but other distances between the days could be punished too. That would be unfair to the unsupervised versions.
**Test (CPU, saved outputs):** score E26 (a) (default mode, day positions from the PCA angle) with the fixed ruler of (d).
**How we read it:** the spacing penalty is the stricter energy of (a) minus that of (d), in percent of the gap between (d) and the line. Below 10 % = small; above 20 % = the stricter energy must not be used alone to compare versions. Also saved: per-pair scores and "x of 21 pairs".
Run: `sbatch run2.sbatch` → `results_timing.json`

**Result E34b (job 143926):** spacing penalty small. Stricter energy: (a) 0.645 ± 0.31, (d) 0.469 ± 0.16, line 4.472 → 4.4 % of the gap. Normal energy: 0.366 vs. 0.348, line 0.921 → 3 %. Wrong order (e) is higher than (d) in 21 of 21 pairs for both energies; higher than the line in 10 of 21 (normal) and 20 of 21 (stricter). One other spacing, weekdays only.
