# E44 · Scoring with a ruler from the model's own answers (goal card B/D, threads D025, D026)
*Plan and criteria written on 2026-12-19, before the run. CPU only, saved outputs of E26, E30 and E36, no new model run. Started by the user in the chat.*

**Question:** our ruler (output manifold) averages the model's outputs by the **correct** answer. This may favour the supervised curve over own groups (E36), most of all on wording 2, where the model's own answer is correct for only 67 % (weekdays) and 77 % (months) of the questions. How do the scores change with a ruler that averages the same outputs by the model's **own** answer?

**What depends on it:** whether the price of own groups on wording 2 is real or partly made by the ruler.

**Method:** same saved steering paths, same causalab functions for both energies. Only the ruler changes:
- **correct ruler:** as before;
- **own ruler:** the same outputs, grouped by the model's own answer (E09, as in E36). Same settings; same places of the names on w2, recomputed from the new averages on w0 (`pca` mode).

| Case | Supervised run | Own groups run |
|---|---|---|
| weekdays w2, months w2 | E30 (order given) | E36 |
| weekdays w0 (control: groups agree for 92 %) | E26 (a) | E36 |

Normal energy over all saved paths (50); stricter energy only over the paths between two names (weekdays 21, months 50), because the others need extra reference points. So the stricter values for weekdays can differ from the E30/E36 READMEs.

## Criteria (fixed before the run)
- **Sanity:** the rebuilt correct ruler reproduces causalab's saved scores per path (largest difference < 0.01). Otherwise stop.
- **A method wins** if its curve has lower energy than its own line (paired t-test, p < 0.01). **It wins for sure only if it does so with both rulers.**
- **Price** = (own curve − supervised curve) / (supervised line − supervised curve), per ruler. The ruler made a **large part** of the price if the price at least halves with the own ruler. If it changes by less than a quarter: the ruler hardly matters. In between: partly.
- If the supervised line and curve are too close (months w2, normal energy: gap 0.03), the price is not interpreted; then only the raw energies count.

**Caveats, known before:** the own ruler is not neutral either: it favours own groups by construction. The paths share names, so p-values are only a rough guide. One layer, one model, one seed.

Run: `sbatch run.sbatch` → `results.json`

## Results (2026-12-19, job 144659, 2.5 min; reviewed 2026-12-21, wording corrected)
Sanity passed: the rebuilt correct ruler reproduces all saved scores (largest difference 0.003).

Curve / line, lower = better. **Bold** = curve beats its own line (p < 0.01).

| Case, score | Supervised, correct ruler | Supervised, own ruler | Own groups, correct ruler | Own groups, own ruler | Price, correct → own ruler |
|---|---|---|---|---|---|
| weekdays w2, normal | **0.08 / 0.31** | **0.27 / 0.42** | 0.33 / 0.36 | **0.11 / 0.35** | 106 % → −109 % |
| weekdays w2, stricter (21 paths) | **0.10 / 0.57** | **0.46 / 1.09** | **0.49 / 0.83** | **0.13 / 0.76** | 83 % → −53 % |
| months w2, normal | **0.31 / 0.34** | 0.41 / 0.43 | 0.61 / 0.55 | **0.25 / 0.33** | not interpreted |
| months w2, stricter | **0.33 / 1.08** | **0.49 / 1.32** | **0.64 / 1.30** | **0.28 / 1.28** | 41 % → −26 % |
| weekdays w0, normal (control) | **0.32 / 1.40** | **0.34 / 1.40** | **0.62 / 1.60** | **0.30 / 1.44** | 27 % → −3 % |
| weekdays w0, stricter (21 paths) | **0.60 / 4.62** | **0.72 / 4.99** | **1.18 / 5.37** | **0.60 / 5.18** | 14 % → −3 % |

**Against the criteria**
- **Own groups win for sure** (both rulers): weekdays w0 on both scores; weekdays w2 and months w2 only on the stricter score. On the normal score of w2 they win only with the own ruler.
- **Supervised wins for sure:** everywhere except months w2, normal score (own ruler: p = 0.28).
- **Price:** it at least halves in every case where it is interpreted, so the rule says "large part". Because the new ruler favours own groups, this only shows that the price depends on the ruler, not how much of it is real.

**What it does not show**
- Not that own groups are as good or better. The negative prices are expected: the own ruler uses the same groups as the own-groups curve, as the correct ruler does for the supervised curve. On all rows the method that shares its groups with the ruler has the lower mean energy; on one of them (weekdays w0, stricter, own ruler) the difference is not clear (p = 0.10). So **the energy cannot say which of the two is better**; only the comparison of each curve with its own line holds up.
- In the control (w0, groups agree for 92 %) the change of ruler hardly moves the supervised curve (0.32 → 0.34) but halves the energy of the own-groups curve (0.62 → 0.30). We do not know why. The sanity check covers the correct ruler, not the own ruler.
- **Limit found later (E46):** on weekdays w1 the supervised curve is better with both rulers. So the statement above holds for these three cases, not in general.
- A method-independent score is still missing. Paths share names, so p-values are a rough guide; one layer, model and seed.
