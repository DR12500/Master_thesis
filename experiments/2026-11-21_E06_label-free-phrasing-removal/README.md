# E06 · Phrasing removed without its label (D007_1_3)

Data: E02 (h29). Phrasing groups found by k-means on PCA(10) of all prompts (k = best silhouette, 2..8); template ids and answers only for scoring.
Then (a) centered per found cluster, (b) each found cluster alone (≥ 30 prompts): Isomap (k=10) order of the answers + E04 loop flags.
Slurm job 128011 (2026-11-21): 7 min, 0.43 GB, 4 cores. Run: `sbatch analyze.sbatch`. Output: `results.json`.

| dataset | k | ARI vs. template | found clusters | best result |
|---|---|---|---|---|
| months | 3 | 0.71 | {t0+t1}, {t2}, {t3}, each pure | cluster t0+t1 (264 prompts): **12/12, spread 0.11**; centered: 10/12, 0.35 |
| weekdays | 7 | 0.63 | {t2}, {t3} pure; t0+t1 split into 5 groups of 28–46 | ≤ 4/7 (circle not recovered) |
| weekdays, random model | 8 | 0.79 (k=4: 1.00) | phrasings separate perfectly at k=4 | ≤ 3/7 (no circle, as expected) |

Months: label-free grouping recovers the circle (phrasings 0 and 1 are near-identical and merge harmlessly).
Weekdays: silhouette picks k=7 and splits phrasings 0+1 into small groups, most likely along the answer itself, which destroys the circle.
The E04 loop flags in `results.json` are not a reliable test (see E07/E08).
