# E22 · Labelled circle per phrasing and layer (D012, step 1)

- `analyze.py` / `analyze.sbatch`: CPU only (4 cores, 8 GB cap). No new GPU run: E09's saved activations (Llama-3.1-8B + 5 random-init seeds,
  hidden_states 2..32 and 29, last token, E02's 4 phrasings; weekdays 4 × 98, months 4 × 132 prompts).
- Three runs (each ~4 min, 1.1 GB):
  - v1 job 128811 → `results_v1_top2.json`: centroid order in the PC1–PC2 plane only. **Flawed**: misses circles that lie in other centroid PCs (months t0 h29: 2/12 although Isomap 12/12).
  - v2 job 128814 → `results_v2_best4.json`: order in the best of the 6 planes of centroid PCs 1–4; null = 5 untrained models with the same procedure (the label-permutation p is kept but is not a fair null, since shuffling breaks the balanced start × offset design).
  - v3 job 128816 → `results.json`: v2 + `answer_minus_start` (subtract each start value's mean first; rules out an answer circle inherited from the start-value circle; in months, answer class c never contains start c).
- Per cell: label = true answer / model's own answer / start value; `label_r2` = between-class share of variance (PCA-10 space); `order` = k of 7/12 neighbours in order around the centroid circle; untrained max for both.

## Results (h29; answer after removing the start value)

| | model acc. (chance .14/.08) | answer share of variance: trained / untrained max | labelled answer order / untrained max | label-free Isomap order (E09/E05) |
|---|---|---|---|---|
| weekdays t0 | .69 | .21 / .01 | 7/7 / 5 | 7/7 |
| weekdays t1 | .63 | .18 / .01 | 7/7 / 7 | 7/7 |
| weekdays t2 | .40 | **.10** / .01 | **7/7 / 4** (h20–h32: untrained 3–5) | 3/7 |
| weekdays t3 | .13 | .00 / .01 | 7/7 / 7 | 1/7 |
| months t0 | .89 | .68 / .01 | 7/12 / 5 (12/12 at h22–h26) | 12/12 |
| months t1 | .76 | .62 / .01 | 12/12 / 5 | 12/12 |
| months t2 | .56 | **.43** / .06 | **12/12 / 4** (h22–h32) | 3/12 |
| months t3 | .16 | **.09** / .01 | **12/12 / 6** (h22–h32) | 7/12 |

- **Phrasing 2 has a learned, ordered answer circle in both concepts**: the answer is encoded far above the untrained models, and its centroids are in perfect cyclic order (untrained ≤ 4–5). The label-free pipeline (Isomap on the whole cloud) does not recover it (3/7, 3/12). → a real miss of the label-free method; months t2 (E21 "false positive" at α = .05) is more likely a true positive.
- **Months t3**: a weak (9 % of variance) but ordered answer circle exists although the model answers near chance (.16), and it survives removing the start value. **Weekdays t3**: no answer encoding at all (.00 = untrained) → no circle; consistent with chance accuracy.
- The answer circle appears from h20–h22 on, as in E05/E09.
- Untrained activations are dominated by the start word (start share .53–.96), the trained ones much less (.07–.31).

Caveats: with 7 classes the order score is not discriminative on its own (untrained models also reach 7/7 in several cells; use the variance share); best-of-6-planes is a search (applied identically to the untrained models); months t0 at h29/h32 drops to 7–10/12 although strongly encoded (circle spread over > 4 centroid PCs); this is a centroid check, not causalab's spline fit or steering.
