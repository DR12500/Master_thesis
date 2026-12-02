# E21 · Corrected two-null loop test: 160 untrained models + 200 Gaussian clouds (D007_2_4, APPLY a + b)

- `collect.py` / `collect.sbatch`: GPU job 128237 (ampere, 1 GPU, 32 GB cap; ran 9 min 33 s). Random-init Llama-3.1-8B seeds 20–159, h29 only, E02's prompts → `data/` (git-ignored).
  Together with E09 (seeds 0–4) and E12 (5–19): 160 untrained models.
- `analyze.py` / `analyze.sbatch`: CPU job 128238 (8 cores, 12 GB cap; ran 2 min 29 s, 3.9 GB MaxRSS). Per concept × phrasing (h29):
  p_learned = circle R² vs. 160 untrained (floor 1/161 ≈ 0.006); p_hole = bar length vs. 200 Gaussian clouds (floor 1/201 ≈ 0.005; same seeds as E20);
  LOOP at α = 0.05 and Bonferroni α = 0.05/8 ≈ 0.006 → `results.json`.

## Results (h29)

| | circle R² | untrained mean ± sd (max), z | p_learned | bar / Gaussian max | p_hole | LOOP α=0.05 | LOOP Bonferroni (0.006) | answer order (E03/E05) |
|---|---|---|---|---|---|---|---|---|
| weekdays t0 | 0.353 | 0.142 ± 0.035 (0.232), 6.1 | 0.006 | 0.193 / 0.261 | 0.035 | ✓ | ✗ (hole) | 7/7 |
| weekdays t1 | 0.379 | 0.143 ± 0.038 (0.277), 6.2 | 0.006 | 0.266 / 0.216 | 0.005 | ✓ | ✓ | 7/7 |
| weekdays t2 | 0.138 | 0.165 ± 0.038 (0.260), −0.7 | 0.73 | 0.154 / 0.197 | 0.23 | ✗ | ✗ | no |
| weekdays t3 | 0.141 | 0.159 ± 0.044 (0.284), −0.4 | 0.55 | 0.107 / 0.207 | 0.95 | ✗ | ✗ | no |
| months t0 | 0.288 | 0.151 ± 0.034 (0.236), 4.0 | 0.006 | 0.241 / 0.224 | 0.005 | ✓ | ✓ | 12/12 |
| months t1 | 0.247 | 0.150 ± 0.031 (0.225), 3.1 | 0.006 | 0.216 / 0.213 | 0.005 | ✓ | ✓ | 12/12 |
| months t2 | 0.240 | 0.158 ± 0.036 (0.254), 2.3 | 0.019 | 0.219 / 0.264 | 0.010 | ✓ (!) | ✗ | 2–4/12 |
| months t3 | 0.264 | 0.149 ± 0.033 (0.250), 3.5 | 0.006 | 0.179 / 0.213 | 0.060 | ✗ | ✗ | 6–7/12 |

- p = 0.006 / 0.005 are the floors (trained beats all 160 untrained / all 200 clouds).
- α = 0.05 (uncorrected): 5 pass, incl. **months t2, which has no ordered answer circle** (E03: 3/12; E05: 2–4/12) → one false positive w.r.t. the answer circle. With 20 untrained models (E12/E20) months t2 had failed (p 0.095).
- Bonferroni over 8 tests: 3 pass (weekdays t1, months t0, t1); no false positive; weekdays t0 is missed (learned p 0.006, but hole p 0.035).
- More untrained models raise the untrained maximum (0.20–0.22 with 20 → 0.23–0.28 with 160); the trained circles still beat all 160.
