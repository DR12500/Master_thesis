# E08 · Loop test = circle R², trained vs. 5 random-init models (D007_1_1)

- `collect.py` / `collect.sbatch`: GPU job 128033 (2026-11-21, 1 min 35 s, 17.9 GB, ampere). Weekdays offsets 1–28 (196 per template), months offsets 1–24 (288 per template),
  4 templates; trained Llama-3.1-8B + random-init seeds 0–4; h29, last token → `data/` (git-ignored). Model accuracy: weekdays 0.28, months 0.41.
- `analyze.py` / `analyze.sbatch`: CPU job 128034 (2 min 13 s, 0.58 GB). Per concept × template × model: circular coordinate of each of the top-3 H1 bars
  (persistent cohomology, Z/47), keep the highest R² of (cos θ, sin θ); loop found = trained R² > max of the 5 random R²s; bootstrap + R² vs. n. → `results.json`.
- `diagnose.py` / `diagnose.sbatch`: CPU job 128037 (48 s, 0.40 GB; 128036 failed on an import-name clash). Subsets: all / small offsets (E02 range) /
  large offsets / correct answers only; Isomap order + circle R² → `diagnose.json`.

Main result (templates 0/1; Isomap order of the answers; R² trained vs. max of 5 random models):

| subset | weekdays t0 | weekdays t1 | months t0 | months t1 |
|---|---|---|---|---|
| all prompts | 2/7 · 0.28 vs 0.21 ✓ | 4/7 · 0.27 vs 0.26 ✓ | 2/12 · 0.12 vs 0.20 ✗ | 10/12 · 0.15 vs 0.19 ✗ |
| small offsets (≤ 14 / ≤ 11) | **7/7 · 0.35 vs 0.18 ✓** | 5/7 · **0.37 vs 0.14 ✓** | **12/12 · 0.29 vs 0.18 ✓** | **12/12 · 0.25 vs 0.17 ✓** |
| large offsets (> 14 / > 11) | 7/7 · 0.25 vs 0.17 ✓ | 7/7 · 0.18 vs 0.22 ✗ | 2/12 · 0.24 vs 0.18 ✓ | 1/12 · 0.14 vs 0.21 ✗ |
| correct answers only | 4/7 · 0.28 vs 0.17 ✓ | 3/7 · 0.27 vs 0.17 ✓ | 8/12 · 0.16 vs 0.18 ✗ | 12/12 · 0.19 vs 0.17 ✓ |

On the E02 offset range, the test passes on all four sets with a clear margin. Adding offsets beyond one cycle breaks the months circle
(Isomap 12/12 → 2/12), and the test then correctly fails. Caveat: a pass means "a loop stronger than in any random model", not necessarily the answer circle
(weekdays t0, all prompts: passes with order 2/7).
