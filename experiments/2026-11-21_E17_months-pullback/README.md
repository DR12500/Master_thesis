# E17 · Months pullback (D007_2_1_1_1)

- `code/configs/runners/months_8b_pullback.yaml`: pullback only, on E11's months artifacts; norm_reg_weight 5e-4 (paper App. A.8), rest = causalab defaults.
- `run.sbatch`: runs causalab's `run_exp.sh` inline inside a Slurm job (ampere, 1 GPU, 4 CPUs, 48 GB, 3 h). Must be submitted FROM `~/Master_thesis/causalab`
  (run_exp.sh uses SLURM_SUBMIT_DIR as repo root); the runner is found via `CAUSALAB_SESSION_CODE=<this folder>` (code/configs/runners/).
  Failed starts: 128073 (runner not found), 128077 (no causalab module) — both from submitting elsewhere. Running: job 128078.
- Output: `../2026-11-21_E11_months-supervised-reproduction/artifacts/months/pullback/` (next to the reused artifacts).
- Paper (§3.3): months R²_pullback = 0.75 ± 0.04 vs. R²_linear = 0.32 ± 0.05.

Results: pending.

## Result (job 128078, 1 h 55 min, 18.9 GB MaxRSS)

| 25 month pairs, R² to the circle (mean ± SE) | Ours | Paper §3.3 |
|---|---|---|
| Optimised path (pullback, k32) | 0.723 ± 0.036 | 0.75 ± 0.04 |
| Straight line | 0.322 ± 0.047 | 0.32 ± 0.05 |

Matches within one SE. File: `E11/artifacts/months/pullback/pca_k64/L28_last_token/spline_s0.0/result/metrics/path_recapitulation_k32.json`.
