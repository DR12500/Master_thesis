# E04 · Stronger null for the H1 loop test (D007_1_1)

Data: E02's activations (h29). Sets: each template alone (98 / 132 prompts) and all templates centered (392 / 528).
Statistic: top H1 bar / median pairwise distance, after PCA(10). No labels used.
Nulls: column shuffle (old); **cluster_gauss** (k-means clusters keep their shape, centres redrawn from a Gaussian);
**cluster_perm** (centres' coordinates shuffled among clusters); k = best silhouette, plus 5, 10, 15.
p = (1 + #null ≥ real)/(1 + N), N = 50 (per template) / 20 (centered); smallest possible p = 0.02 / 0.048.
Slurm job 128005 (2026-11-21): 8 min, 1.05 GB max RSS, 4 cores. Run: `sbatch analyze.sbatch`. Output: `results.json`.

| set | trained: top H1 | loop at sil. k (gauss / perm) | random model: top H1 | loop at sil. k (gauss / perm) |
|---|---|---|---|---|
| weekdays template 0 | 0.19 | ✗ / ✗ | 0.24 | ✓ / ✓ |
| weekdays template 1 | 0.27 | ✓ / ✓ (all k) | 0.30 | ✓ / ✓ (all k) |
| weekdays template 2 | 0.25 | ✗ / ✓ | 0.25 | ✗ / ✓ |
| weekdays template 3 | 0.24 | ✓ / ✗ | 0.28 | ✓ / ✓ |
| weekdays centered | 0.19 | ✗ / ✓ | 0.09 | ✗ / ✗ |
| months template 0 | 0.24 | ✓ / ✓ (all k) | – | – |
| months template 1 | 0.22 | ✓ / ✓ | – | – |
| months template 2 | 0.23 | ✓ / ✓ (all k) | – | – |
| months template 3 | 0.18 | ✗ / ✗ | – | – |
| months centered | 0.18 | ✗ / ✗ | – | – |

Main point: the cluster-preserving nulls do **not** remove the random model's "loops" (3 of 4 templates still pass), and the random
model's top bars are as long as the trained model's. So the top H1 bar is not specific to an ordered circle here.
Months template 2 passes although E03 found no order there (3/12).
