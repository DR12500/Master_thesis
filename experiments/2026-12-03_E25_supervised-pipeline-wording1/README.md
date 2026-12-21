# E25 · causalab's supervised pipeline on wording 1 (D012_1_2)

**Question:** wording 1 is the closest to the paper's template ("is" → "comes"). Does the paper's supervised result (labelled curve more natural than the straight line) hold there?

**How:** same wrapper as E23/E24 (`run_wording.py` changes the preset template inside the Python process only; causalab unchanged, commit `1b6f43a`; the dict in the script is still called `WORDING2`, but holds wording 1). Runners `runners/{weekdays,months}/<domain>_8b_pipeline` (Llama-3.1-8B, layer 28), Slurm via `run.sbatch` (ampere, 1 GPU, 48 GB cap, 2 h).

| Domain | Template | Job |
|---|---|---|
| weekdays | `Q: What day comes {number} days after {entity}?\nA:` | 137771 (1 h 14 min, 7.1 GB) |
| months | `Q: What month comes {number} months after {entity}?\nA:` | 137770 (33 min, 7.0 GB) |

## Result

Both COMPLETED 2026-12-04.

| | Weekdays w0 (D003) | **Weekdays w1** | Weekdays w2 (E23) | Months w0 (E11) | **Months w1** | Months w2 (E23) |
|---|---|---|---|---|---|---|
| Accuracy (top-1 token) | 0.92 | **0.90** (44/49) | 0.59 | 0.99 | **0.90** (76/84) | 0.08 |
| Top-1 token is a day/month | – | **49/49** | 42/49 | – | **84/84** | 7/84 |
| E_BC curve (mean ± SE, 50 pairs) | 0.33 ± 0.02 | **0.35 ± 0.02** | 0.92 ± 0.09 | 0.37 ± 0.01 | **0.64 ± 0.04** | 6.40 ± 1.19 |
| E_BC straight line | 1.40* | **1.15 ± 0.11** | 0.32 ± 0.03 | 1.08 ± 0.05 | **1.33 ± 0.07** | 0.34 ± 0.01 |
| Paired t-test | curve better | **curve better** (t = −7.4, p = 2e-9) | line better | curve better | **curve better** (t = −11.0, p = 9e-15) | line better |
| Isometry r, curve / line | 0.99 / 0.89 | **1.00 / 0.92** | 0.53 / 0.23 | 0.89 / 0.52 | **0.82 / 0.64** | 0.07 / 0.01 |
| Pullback R², optimised / line (k32) | 0.72 / 0.42 | **0.68 ± 0.03 / 0.46 ± 0.07** (paired t = 4.2, 21 pairs) | 0.44 / 0.43 | 0.72 / 0.32 (E17) | not run | not run |

\* weekdays runner adds 29 extra non-centroid pairs (D003); the same runner is used in all weekdays runs.

**Reading:** the paper's result holds on wording 1 for both concepts; weekdays w1 is almost identical to w0, months w1 is somewhat weaker (curve E_BC 0.64 vs. 0.37). With E23/E24: the pipeline is robust to wording as long as the first output token is the answer.

*Corrected 2026-12-22:* the last sentence is a pattern over a few runs, not a proven cause. On months the first word and the order were repaired together (E24, E29); on weekdays the right order alone is not enough (E45).

Check: the weekdays t-value (−7.40) is close in size to E23's (+7.42), but per-pair values, means and sign differ, and the logs show the intended templates; it is a coincidence.

Outputs: `artifacts/<domain>/` (large files stay local; small `.json` kept, see `../REPRODUCE.md`).
