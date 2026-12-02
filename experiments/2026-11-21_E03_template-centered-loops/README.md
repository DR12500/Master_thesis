# E03 · Phrasing (template) effect removed (D007)

Data: E02's activations (`../2026-11-20_E02_unlabeled-loops/data/`, h29). Same label-free pipeline as E02, in two variants:
**centered** (subtract each template's mean activation; uses only the template id) and **per template** (each of the 4 phrasings alone).
Slurm job 127979 (2026-11-21): 1 min 41 s, 1.1 GB max RSS, 4 cores. Run: `sbatch analyze.sbatch`. Outputs: `results.json`, `figure.png`.

Order score = neighbouring answers next to each other on the Isomap (k=10) angle, out of K; spread 0 = tight, 1 = random.

| | weekdays (K=7) | months (K=12) | weekdays, random model |
|---|---|---|---|
| E02 (raw, all templates) | 7/7, spread 0.90 · loop ✓ | 5/12, 0.84 · loop ~ | 2/7 · no loop |
| centered | 3/7, 0.72 · loop ✗ | **10/12, 0.36** (k=15: 12/12, 0.34) · loop ✗ | 0/7 · no loop |
| template 0 alone (causalab's) | 7/7, 0.64 · loop ✗ | **12/12, 0.11** · loop ✓ | 3/7 · "loop" ✓ (!) |
| template 1 alone | 7/7, 0.65 · loop ✓ | **12/12, 0.12** · loop ✓ | 2/7 · "loop" ✓ (!) |
| templates 2, 3 alone | 3/7, 1/7 | 3/12, 7/12 | 2/7, 1/7 · "loop" ✓ (!) |

Main points: months become a clean circle once the phrasing is controlled; the column-shuffled H1 null gives false positives on the random model (start-word clusters), so it's too weak as a loop test.
