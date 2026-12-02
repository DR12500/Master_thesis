# E10 · Phrasing groups from an early layer, circle at layer 29 (D007_1_3)

- `analyze.py` / `analyze.sbatch`: CPU job 128052 (1 min 5 s, 0.88 GB; after E09's GPU job 128050). Data: E09.
  - Fix 1 (main): k-means (silhouette k 2..8) on PCA(10) of hidden_states 4 / 8 / 12; the layer with the best silhouette is used.
  - Fix 2 (fallback; computed in the same job, reported only if fix 1 fails): k-means at h29 with the smallest k whose silhouette ≥ 0.9 × best.
  - Per group (≥ 30 prompts), at h29: Isomap order + spread, E08's loop test (circle R² vs. 5 random models).
  - Pre-set success (weekdays): no phrasing split (≥ 90 % in one group) AND a phrasing-0/1 group with order ≥ 5/7 and loop test passed.

Results: **fix 1 works** (pre-set criterion met for weekdays and months).
- Clustering on h8 or h12 recovers the 4 phrasings exactly (k = 4, ARI 1.00) for both concepts; h4 is coarser (k = 3, ARI 0.71). Best silhouette: h12.
- Weekdays at h29 within the groups: phrasings 0 and 1 → 7/7 each, loop test passes (R² 0.35 / 0.38 vs. random max 0.15 / 0.14); phrasings 2/3 → no circle, test fails.
- Months: phrasings 0 and 1 → 12/12 each (spread 0.11 / 0.12), test passes; phrasings 2/3 also pass the test (0.24 / 0.26 vs. 0.21) without an ordered circle (3/12, 7/12).
- Fix 2 (coarse k at h29) was computed in the same job but is not needed (it fails the criterion: weekdays splits phrasings 0+1 across two groups).
