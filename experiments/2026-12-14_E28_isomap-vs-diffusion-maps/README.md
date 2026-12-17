# E28 · Isomap vs. diffusion maps: finding the order without labels (B05, thread D024)

**Question:** which method finds the true order better from the single prompts, without labels and without labelled groups?

## Plan (fixed on 2026-12-14, before the run)

**Data** (no new GPU run; Llama 3.1 8B, last token, hidden_states[29] = causalab layer 28)

| Case | Points | Source | Role |
|---|---|---|---|
| weekdays, wordings 0–3 | 98 each (1–14 days ahead) | E09 | w0 = easy case |
| months, wordings 0–3 | 132 each (1–11 months ahead) | E09 | **w2 = hard case**; months are not a clean test set |
| ages | 909 | E19 | a line instead of a circle |

Letters stay untouched (held out).

**Same input for all methods:** centre, PCA to 10 dimensions (as in E02–E22). Then two coordinates from
- **Isomap**, k = 10 neighbours (the setting used so far);
- **diffusion maps** (Coifman & Lafon 2006): Gaussian kernel, bandwidth = distance to the 10th neighbour, alpha = 1, t = 1, first two non-constant eigenvectors;
- **PCA** (first two components) as the simple baseline.

k = 10 for both was set in advance, not tuned. k = 5, 15, 20, 30 are reported as a sensitivity check, never picked by their score.

**Scores** (labels only here)
- **Circle:** `R` = agreement between each single point's position on the circle (rank of its angle) and its true answer, free of rotation and direction. 0 = none; best possible 0.97 (weekdays) / 0.99 (months).
- **Line (ages):** |Spearman rho| between the first coordinate and the true age.
- Also: order of the group means (k of 7 / 12, as in earlier experiments), and `R` for the **start value**, to see what was found instead.

**Criteria**
- **Found:** R >= 0.80 (ages: |rho| >= 0.95) **and** above the highest of 5 untrained models (ages: no untrained activations saved, so only a label-permutation check).
- **One method is better** in a case: score difference >= 0.10 **and** the same sign in >= 95 % of 200 random 80 % subsamples.
- Main cases: weekdays w0, ages, months w2. The rest is context.

**Exploratory, uses labels:** best pair among the first 6 coordinates. It only tells whether the circle is there but not in the first two coordinates.

## Run
`sbatch run.sbatch` (CPU, 4 cores, 8 GB)
Ran as job 142832 (volta node, CPU only, 2 min 37 s, MaxRSS 1.6 GB). Follow-up: `sbatch followup.sbatch`, job 142834 (14 s).

## Results (2026-12-14) · `results.json`, `figure.png`

Score on single points: `R` (circle) or |rho| (ages). "Subsamples" = middle value and 2.5–97.5 % range over 200 random 80 % subsamples.

| Case | Isomap | Diffusion maps | PCA | Untrained, highest | Found? | Isomap vs. diffusion maps |
|---|---|---|---|---|---|---|
| **weekdays w0** | 0.32 | 0.41 | 0.35 | 0.10 | none | no clear difference |
| **ages** | 0.985 | 0.976 | 0.963 | not available | all three | no clear difference |
| **months w2** | 0.44 | 0.43 | 0.33 | 0.11 | none | no clear difference |
| weekdays w1 | 0.35 | 0.37 | 0.32 | 0.12 | none | no clear difference |
| weekdays w2 | 0.24 | 0.17 | 0.27 | 0.10 | none | no clear difference |
| weekdays w3 | 0.09 | 0.05 | 0.05 | 0.09 | none | no clear difference |
| months w0 | 0.86 | 0.52 | 0.50 | 0.10 | Isomap | no clear difference (same sign in 90 %, needed 95 %) |
| months w1 | 0.86 | 0.88 | 0.87 | 0.09 | all three | no clear difference |
| months w3 | 0.19 | 0.28 | 0.18 | 0.11 | none | no clear difference |

**Stability**
- **Ages:** Isomap breaks easily. k = 15 gives 0.42, and in subsamples its middle value is 0.47 (0.09–0.99). Diffusion maps stay at 0.97 (0.94–0.98), and 0.93–0.98 for every k. PCA is as stable (0.96).
- **Months w0:** diffusion maps are the unstable one (subsamples 0.63, 0.44–0.90; k = 5 gives 0.93). The circle is there, but in coordinates 1 and 3 (0.88, found with labels).

## Follow-up (exploratory, added after seeing the results) · `results_followup.json`
Why is weekdays w0 so low? These prompts go 1–14 days ahead, and the model is right in only 69 %. With causalab's range (1–7) it is right in 92 %:

| Only 1–7 ahead | Model correct | Isomap | Diffusion maps | PCA | Untrained, highest |
|---|---|---|---|---|---|
| weekdays w0 (49) | 0.92 | 0.67 | 0.76 | 0.74 | 0.13 |
| weekdays w1 (49) | 0.90 | 0.75 | 0.77 | 0.77 | 0.11 |
| weekdays w2 (49) | 0.67 | 0.55 | 0.44 | 0.54 | 0.16 |
| months w0 (84) | 0.99 | 0.94 | 0.98 | 0.97 | 0.22 |
| months w1 (84) | 0.90 | 0.92 | 0.97 | 0.98 | 0.20 |
| months w2 (84) | 0.77 | 0.51 | 0.35 | 0.34 | 0.27 |

## Reading
1. **No clear winner** by the criteria set in advance, in any of the 9 cases.
2. **PCA is about as good** in most cases. So these data do not yet show a need for a nonlinear method.
3. **The prompts matter more than the method:** with prompts the model can answer, months reach 0.92–0.98 and weekdays 0.67–0.77.
4. **Wording 2 stays unsolved** with all three methods. Labels show a circle there (E22), but it is not in the first coordinates.
5. **Earlier "7/7" and "12/12" were too optimistic as evidence for label-free order:** they average the points per true answer first. Weekdays w0 has 7/7 with a single-point score of only 0.32.

## Caveats
- **Ages cannot tell answer from start value:** the two differ by at most 10 years, and the start value scores the same (0.98). No untrained control.
- One layer (28), one way of reducing to 10 dimensions, one version of diffusion maps. The 0.80 / 0.95 / 0.10 limits are our own.
- The "same sign" share over subsamples measures stability; it is not a significance test.
- Choosing only prompts the model answers correctly would use labels. Choosing the range 1–7 (as the paper does) does not.
