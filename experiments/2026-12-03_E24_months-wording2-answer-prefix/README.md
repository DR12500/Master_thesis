# E24 · Months wording 2 with answer prefix (D012_1_1)

**Question:** in E23, months on wording 2 failed because Llama starts its answer with " It" (" It will be …") in 70 of 84 prompts, and causalab's pipeline reads only the first output token. Does the paper's result come back if the prompt already ends with the answer start?

**How:** same wrapper as E23 (`run_wording.py` changes `DOMAIN_PRESETS["months"]["template"]` inside the Python process only; causalab unchanged, commit `1b6f43a`), causalab runner `runners/months/months_8b_pipeline` (Llama-3.1-8B, layer 28), Slurm job via `run.sbatch` (ampere, 1 GPU, 48 GB cap, 2 h).

Template: `Q: If it is {entity} now, what month will it be in {number} months?\nA: It will be`

## Result

Job 137769, COMPLETED 2026-12-04 (36 min, MaxRSS 7.3 GB).

| Months | wording 0 (E11) | wording 2 (E23) | **wording 2 + " It will be" (E24)** |
|---|---|---|---|
| Accuracy (top-1 token = correct month) | 0.99 | 0.08 | **1.00** (84/84) |
| Top-1 token is a month | – | 7/84 | **84/84** |
| E_BC curve (mean ± SE, 50 pairs) | 0.37 ± 0.01 | 6.40 ± 1.19 | **0.39 ± 0.01** |
| E_BC straight line | 1.08 ± 0.05 | 0.34 ± 0.01 | **1.39 ± 0.08** |
| Paired t-test | curve better | line better | **curve better** (t = −13.3, p = 8e-18) |
| Isometry r, curve / line | 0.89 / 0.52 | 0.07 / 0.01 | **0.83 / 0.59** |

The months runner has no pullback step (as in E11/E23).

**Reading:** E23's reversal for months is explained by the first-token assumption. With the answer prefix, the labelled curve is again much more natural than the straight line, close to the paper's wording.

*Corrected 2026-12-22:* this is too strong. The prefix also repaired the order of the months along the curve (E29), so the first word alone is not shown to be the cause.

Outputs: `artifacts/months/` (large files stay local; small `.json` kept, see `../REPRODUCE.md`). Numbers from `baseline/accuracy.json`, `baseline/top_logits.json`, `path_steering/.../criteria/{distance_from_behavior_manifold,isometry}/`.
