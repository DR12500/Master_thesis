# E20 · Two-null loop test on Llama (D007_2_4, option a)

- `analyze.py` (imports E18's `loop_stats`), `analyze.sbatch` → Slurm job 128235 (pascal partition, 4 CPUs, 8 GB cap; ran 3 min 12 s, 1.7 GB MaxRSS).
- LEARNED = chosen loop's circle R² > best R² of every one of 20 untrained models; HOLE = its bar length (normalised by the median pairwise distance) > longest bar of every one of 20 Gaussian clouds with the trained cloud's covariance; LOOP = both. Data: E09/E12 activations, h29, per phrasing.
- Synthetic data: E18's BOTH column already is this test (no untrained model there; both nulls Gaussian).

| | R² / untrained max | bar / Gaussian max | LEARNED | HOLE | LOOP | untrained pass HOLE |
|---|---|---|---|---|---|---|
| weekdays t0 | 0.353 / 0.195 | 0.193 / 0.176 | ✓ | ✓ | ✓ | 19/20 |
| weekdays t1 | 0.379 / 0.224 | 0.266 / 0.176 | ✓ | ✓ | ✓ | 13/20 |
| weekdays t2 | 0.138 / 0.235 | 0.154 / 0.185 | ✗ | ✗ | ✗ | 17/20 |
| weekdays t3 | 0.141 / 0.207 | 0.107 / 0.190 | ✗ | ✗ | ✗ | 17/20 |
| months t0 | 0.288 / 0.208 | 0.241 / 0.187 | ✓ | ✓ | ✓ | 9/20 |
| months t1 | 0.247 / 0.203 | 0.216 / 0.172 | ✓ | ✓ | ✓ | 8/20 |
| months t2 | 0.240 / 0.254 | 0.219 / 0.264 | ✗ | ✗ | ✗ | 10/20 |
| months t3 | 0.264 / 0.209 | 0.179 / 0.213 | ✓ | ✗ | ✗ | 15/20 |

p-values: every pass is p = 1/21 ≈ 0.048 (floor with 20 nulls); not corrected for the 8 tests. Full output: `results.json`, `logs/`.

## Rerun with 200 Gaussian clouds (D007_2_4 b; job 128236, 8 cores, 10 min, 1.7 GB MaxRSS) → `results_ng200.json`

Same seeds (the first 20 clouds equal the run above). Two ways to read HOLE:

| | bar | Gaussian max (200) | p_hole (200) | HOLE, "beats all" | HOLE, p ≤ 0.05 | LEARNED (p 0.048) | LOOP (p ≤ 0.05 rule) |
|---|---|---|---|---|---|---|---|
| weekdays t0 | 0.193 | 0.261 | 0.035 | ✗ | ✓ | ✓ | ✓ |
| weekdays t1 | 0.266 | 0.216 | 0.005 | ✓ | ✓ | ✓ | ✓ |
| weekdays t2 | 0.154 | 0.197 | 0.234 | ✗ | ✗ | ✗ | ✗ |
| weekdays t3 | 0.107 | 0.207 | 0.95 | ✗ | ✗ | ✗ | ✗ |
| months t0 | 0.241 | 0.224 | 0.005 | ✓ | ✓ | ✓ | ✓ |
| months t1 | 0.216 | 0.213 | 0.005 | ✓ | ✓ | ✓ | ✓ |
| months t2 | 0.219 | 0.264 | 0.010 | ✗ | ✓ | ✗ | ✗ |
| months t3 | 0.179 | 0.213 | 0.060 | ✗ | ✗ | ✓ | ✗ |

- "Beats all N nulls" = p ≤ 1/(N+1): with N = 200 that is p ≤ 0.005, much stricter than with N = 20 (p ≤ 0.048). The fixed-α rule (p ≤ 0.05) gives the same LOOP verdicts as the 20-cloud run.
- With a Bonferroni correction over the 8 tests (α = 0.05/8 = 0.006), weekdays t0 fails HOLE (p 0.035); the other three circles pass (p 0.005). LEARNED can't be corrected with 20 untrained models (its floor is 0.048).
- Untrained models passing HOLE under the "beats all 200" rule: 5–12 of 20.
