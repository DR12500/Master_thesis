# E19 · Letters and ages: supervised reproduction (D007_2_1_1_2)

- `cd ~/Master_thesis/causalab && SBATCH_PARTITION=ampere SBATCH_MEM_PER_NODE=64G ./scripts/run_exp.sh --slurm <runner> experiment_root=<this folder>/artifacts`
  - letters: `alphabet_8b_pipeline` (incl. pullback, norm_reg_weight 5e-4) → job 128074
  - ages: `age_8b_pipeline` (pullback off, n_train = n_test = 1000) → job 128075
  Logs: `~/Master_thesis/causalab/slurm_logs/causalab_{alphabet,age}_8b_pipeline_<job>.{out,err}`.
- Paper (§3.2, E_BC manifold vs. linear): letters 2.42 ± 0.07 vs 6.95 ± 0.27; ages 5.21 ± 0.09 vs 13.49 ± 0.29.

Results: pending.

## Results (128074: 2 h 40 min, 11.0 GB; 128075: 2 h 47 min, 13.5 GB MaxRSS)

| | Letters (ours / paper §3.2) | Ages (ours / paper §3.2) |
|---|---|---|
| E_BC manifold (50 pairs, mean ± SE) | 2.346 ± 0.068 / 2.42 ± 0.07 | 5.219 ± 0.092 / 5.21 ± 0.09 |
| E_BC linear | 6.938 ± 0.270 / 6.95 ± 0.27 | 13.440 ± 0.288 / 13.49 ± 0.29 |
| paired t-test | t = −17.7, p = 7e-23 | t = −25.9, p = 3e-30 |
| Baseline accuracy | 0.81 (39/48) | 0.99 (901/909) |
| Isometry r manifold / linear | 1.000 / 0.712 | 0.999 / 0.357 |
| Coherence manifold / linear | 0.952 / 0.941 | 0.865 / 0.877 |
| Pullback R² optimised / linear (k32, 25 pairs) | 0.740 ± 0.043 / 0.234 ± 0.026 | not run (off in shipped config) |

E_BC matches the paper within one SE for both tasks; the other rows were not compared with the paper.
Files: `artifacts/{alphabet,age}/path_steering/pca_k64/L28_last_token/spline_s0.0/result/criteria/`, `artifacts/alphabet/pullback/…/metrics/path_recapitulation_k32.json`.
