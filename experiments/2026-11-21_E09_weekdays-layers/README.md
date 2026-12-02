# E09 · Weekdays circle across layers (D007_1_2; data also used by E10 / D007_1_3)

- `collect.py` / `collect.sbatch`: GPU job 128050 (ampere, 2 min, 18.4 GB; acc weekdays 0.46, months 0.59). E02's prompts (weekdays 392, months 528), hidden_states 2, 4, …, 32 and 29, last token,
  trained Llama-3.1-8B + random-init seeds 0–4 → `data/` (float16, git-ignored).
- `analyze.py` / `analyze.sbatch`: CPU job 128051 (2 min 44 s, 1.0 GB). Per layer × template (weekdays): Isomap order + spread, and E08's loop test
  (best-of-top-3 circle R², trained vs. max of 5 random models) → `results.json`, `figure.png`.

Results (weekdays; Isomap order of 7 · loop test = trained circle R² > max of 5 random models):
- Phrasings 0/1: order reaches 7/7 at h24 (t0) / h26 (t1) and stays high to h32 (5–7/7); the loop test passes on every layer from h20 (t0) / h14 (t1) on.
- Phrasings 2/3: no circle at any layer (≤ 5/7 except isolated hits), loop test fails on all layers ≥ h22.
- The loop test also passes on scattered early layers without any answer order (e.g. h2 t1: R² 0.64 vs 0.12, order 3/7) →
  "earliest layer that passes" is NOT a usable label-free layer choice; a pass ≠ the answer circle (as in E08).
