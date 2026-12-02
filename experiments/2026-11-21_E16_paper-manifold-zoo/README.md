# E16 · Loop test on the manifold zoo as constructed in Bhalla et al. [9] (D007_2_4; replaces E14's own construction)

- `analyze.py` / `analyze.sbatch`: CPU job 128062 (2 min 41 s, 1.4 GB). Construction from the paper (arXiv 2604.28119, Sec. 4.2, App. E, Table 4, Eqs. 12–13): 48 instances
  (8 types × 6 variants), unit-RMS normalisation, random orthonormal frames in R^128, sparse mixture L0 = 4, noise σ = 1e-5; 30,000 samples.
  Gaps the paper leaves open (elided Table 4 values, parameter ranges) are listed in the script docstring; no new values were invented.
- The authors' repo (github.com/goodfire-ai/sae-manifold, commit f2632dd) has no synthetic generator; it only covers the Llama evaluations.
- Test per instance: candidate group = samples where the instance is active (ground-truth mask), n = 120; "pure" (own contribution) and
  "mixed" (full x); circle R² vs. 19 same-covariance Gaussian nulls; 5 reps → `results.json`.

Results ("loop found" rate over 6 variants × 5 reps = 30 tests per type; pure / mixed):
- real loops: circle 1.00 / 1.00 · torus 1.00 / 1.00 · Möbius 0.90 / 0.73 (misses the widest strips, w = 1.0, 1.5)
- no loop: sphere 1.00 / 0.97 · disk 0.63 / 0.37 · helix 0.33 / 0.47 (flattest helices α = 0.1–0.2 ≈ a circle traversed 3 times) ·
  Swiss roll 0.03 / 0.30 · segment 0.00 / 0.30
- In the mixed view, part of the false positives are real loops of the 3 co-active manifolds (on average ~0.4 of a samples' co-active
  instances are circles/tori/Möbius strips), so the group is not pure.
→ Same picture as E14 with the paper's construction: sensitive to every real loop, not specific (sphere, disk, flat helix).
