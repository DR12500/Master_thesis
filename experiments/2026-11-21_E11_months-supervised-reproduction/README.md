# E11 · Supervised manifold steering on months: reproduction of Wurgaft et al. [21] (D007_2_1)

- Run with causalab's shipped runner, as D003 did for weekdays:
  `cd ~/Master_thesis/causalab && SBATCH_PARTITION=ampere SBATCH_MEM_PER_NODE=48G ./scripts/run_exp.sh --slurm months_8b_pipeline experiment_root=<this folder>/artifacts`
  (as a Hydra override: the launcher's own `--experiment-root` flag is not forwarded into the Slurm job and job 128059 failed on it after 3 s)
  → Slurm job 128060 (ampere, 1 GPU, 48 GB cap, 4 h limit; ran 32 min 48 s, 19.4 GB). Logs: `~/Master_thesis/causalab/slurm_logs/causalab_months_8b_pipeline_128060.{out,err}`.
  Artifacts: `artifacts/` here (git-ignored), not inside causalab.
- Config `runners/months/months_8b_pipeline.yaml`: Llama-3.1-8B, layer 28, analyses baseline, subspace, activation_manifold,
  output_manifold, path_steering (pullback is commented out in the shipped months config; weekdays ran it).
- Weekdays reference (D003, job 127948): 1 h 20 min, 19.3 GB.

Results vs. the paper (Wurgaft et al. [21], arXiv 2605.05115 HTML: §3.2 for E_BC, §2.3 for isometry; local PDF not readable on pascal):

| Metric | Ours | Paper |
|---|---|---|
| Baseline accuracy (84 prompts) | 0.99 (83/84) | not reported |
| E_BC manifold (50 sampled centroid pairs; mean ± SE) | 0.371 ± 0.013 | 0.36 ± 0.01 |
| E_BC linear | 1.084 ± 0.054 | 1.09 ± 0.06 |
| paired t-test manifold vs. linear | t = −13.4, p = 5e-18 | p < 0.001 |
| Isometry r, manifold / linear | 0.886 / 0.521 | 0.89 / 0.53 |
| Coherence, manifold / linear | 0.73 / 0.72 | not reported |
| Pullback R² (E17, job 128078) | 0.723 ± 0.036 (linear 0.322 ± 0.047) | 0.75 ± 0.04 (linear 0.32 ± 0.05) |

All reported numbers match within one standard error. Months config uses n_extra_pairs = 0 (centroid pairs only, as in the paper).
