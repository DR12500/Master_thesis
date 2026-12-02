# E02 · Label-free loop detection: more prompts, months, random-model null (D007)

- `collect.py` / `collect.sbatch`: GPU job 127971 (2026-11-20, 1 min 22 s, 17.7 GB RAM). Last-token activations of Llama-3.1-8B at hidden_states[28] and [29] → `data/`.
  hidden_states[29] reproduces causalab's cached "layer 28" (cos 0.9998), so the analysis uses `h29`.
- `analyze.py` / `analyze.sbatch`: CPU job 127978 (2026-11-21, 1 min, 0.85 GB max RSS, ~2 cores). **Run only via `sbatch analyze.sbatch`, never on the login node** (two Claude sessions died while it ran there).
- Outputs: `results.json`, `figure.png`.

| Dataset | n | model acc. | top H1 loop (null max) | Isomap k=10 order, answer | PCA-2D order |
|---|---|---|---|---|---|
| weekdays (4 templates, offsets 1–14) | 392 | 0.46 | **0.273** (0.181) ✓ | 7/7 (spread 0.90) | 2/7 |
| months (4 templates, offsets 1–11) | 528 | 0.59 | 0.187 (0.174), barely | 5/12 | 2/12 |
| weekdays, random-init model | 392 | 0.16 | 0.119 (0.175) ✗ | 2/7 | 2/7 |

Caveat: the Isomap plots split into several clusters (probably the 4 templates); within each answer, the angles spread widely (0.84–0.90).
