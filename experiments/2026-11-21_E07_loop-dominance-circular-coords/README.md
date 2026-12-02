# E07 · Loop dominance + circular coordinates (D007_1_1)

Data: E02 (h29). Sets as in E04. Label-free statistics after PCA(10):
**dom** = top H1 bar / 2nd bar; **r2** = variance explained by (cos θ, sin θ), θ = circular coordinate of the top bar
(persistent cohomology, Z/47, least squares on the Rips graph at birth + 0.9·life). p vs. the cluster-Gaussian null of E04
(50 nulls per template, 20 centered; smallest p 0.02 / 0.048). Labels only for scoring the order along θ.
Slurm job 128029 (2026-11-21): 1 min 34 s, 0.55 GB max RSS, 4 cores. Run: `sbatch analyze.sbatch`. Output: `results.json`.

| set | dom (null q95) | r2 (null q95), p | order along θ | random model: dom · r2 · order |
|---|---|---|---|---|
| weekdays t0 | 1.22 (1.30) | 0.35 (0.37), 0.10 | 3/7 | 1.13 · 0.15 · 2/7 |
| weekdays t1 | 1.19 (1.67) | 0.38 (0.31), 0.06 | 4/7 | 1.26 · 0.09 · 3/7 |
| weekdays t2 / t3 | 1.17 / 1.97 | 0.08 / 0.09 | 4/7 (θ collapsed) | ≤ 1.08 · ≤ 0.11 · 2/7 |
| weekdays centered | 1.07 | 0.03 | – | 1.37 · 0.03 · 2/7 |
| months t0 | 1.27 (1.82) | **0.29 (0.25), 0.04** | **12/12** (spread 0.12) | – |
| months t1 | 1.14 (1.67) | 0.25 (0.29), 0.14 | **12/12** (spread 0.07) | – |
| months t2 / t3 / centered | ≈ 1.0 | 0.09 / 0.15 / 0.09 | 4/12, 8/12, 3/12 | – |

No set passes (b)+(c). Dominance never separates anything (all ≈ 1.0–1.3; a single dominant bar doesn't exist here).
r2 does separate trained from random: 0.25–0.38 on the phrasings with a known circle vs. ≤ 0.15 on the random model.
For months t0/t1 the top bar's circle coordinate orders all 12 months. "θ collapsed" = spread ≈ 0, i.e. θ is nearly constant (degenerate coordinate).
