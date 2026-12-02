# E12 · Loop test with 20 untrained models (D007_2_2; data also used by E13)

- `collect.py` / `collect.sbatch`: GPU job 128055 (1 min 16 s). Random-init Llama-3.1-8B seeds 5–19 on E09's prompts and layers → `data/` (float16, git-ignored).
  Seeds 0–4 and the trained model are in E09's `data/`.
- `analyze.py` / `analyze.sbatch`: CPU job 128056 (20 s, 1.06 GB). h29, per concept × phrasing: trained circle R² vs. 20 random R²s,
  p = (1 + #random ≥ trained)/21, z-score → `results.json`.

Results (h29; trained R² vs. 20 random: mean ± sd, max; z; p):
- weekdays t0 0.35 vs 0.13 ± 0.03 (max 0.20), z 7.1, p 0.048 ✓ · t1 0.38 vs 0.14 ± 0.04 (max 0.22), z 5.5 ✓ · t2/t3 0.14 vs 0.16, z < 0 ✗
- months t0 0.29 vs 0.15 ± 0.03 (max 0.21), z 4.5 ✓ · t1 0.25 vs 0.16 ± 0.02 (max 0.20), z 3.9 ✓ · t2 0.24 (max 0.25), z 2.1, p 0.095 ✗ · t3 0.26 (max 0.21), z 3.5 ✓ (order only 7/12)
E08's verdicts on phrasings 0/1 hold; months t2 (passed vs. 5 in E10) now fails; months t3 passes without an ordered answer circle.
