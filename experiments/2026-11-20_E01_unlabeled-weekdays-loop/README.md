# E01 · Unlabeled weekdays loop (2026-11-20)

Discussion: `~/Master_thesis/discussions/2026-11-20_expose-sources-mini-experiments-notes-sync/D007_mini-experiment-unlabeled-weekdays-loop.md` · Thesis: RQ1 in miniature.

**Question:** can the weekday circle be found in Llama-3.1-8B activations (layer 28, last token) **without labels**?

**Data:** 49 cached prompts from job 127948 (`~/Master_thesis/causalab/artifacts/natural_domains_arithmetic/llama31_8b/weekdays/subspace/pca_k64/result/features/raw_features.safetensors`, 49 × 4096).

**Pipeline (label-free):** center → PCA(10) → (a) persistent homology, H1 (`ripser`) · (b) Isomap 2D → angle. Labels are used only afterwards, for scoring. Null: column-shuffled activations.

**Run:** `~/Master_thesis/causalab/.venv/bin/python run.py` (ripser is installed in `./pylib`; appended to `sys.path`, so the venv's numpy wins).

**Results** (`results.json`, `figure.png`):
- (b) Isomap angle orders the answer days cyclically 7/7 for k = 5, 7, 10, 14 (null: 1–4/7). Answer days are tighter than start days, so the circle encodes the answer.
- (a) Longest H1 bar / median distance: 0.213 vs. null 0.130 on average (max 0.172 over 20 shuffles). There is one loop above chance, but the margin is moderate (49 points).
- Plain PCA-2D also gives 7/7, so weekdays can't tell the methods apart.
- One off-circle group = prompts starting Mon/Tue/Wed with small offsets, so the start day is also encoded.

The normalized H1 numbers and the cluster check come from an extra snippet run in the same session; they are not yet in `run.py`.
