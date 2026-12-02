# E14 · Synthetic manifold zoo: does the loop test find exactly the loops? (D007_2_4)

- `analyze.py` / `analyze.sbatch`: CPU job 128058 (2 min 16 s, 0.95 GB). Own construction after the zoo types in Bhalla et al. [9] (circle, torus, Möbius, helix, sphere,
  disk, segment, Swiss roll) + a 7 × 14 cluster grid; n = 120 in R^256, noise σ ∈ {0.05, 0.15, 0.3}, superposition background ρ ∈ {0, 1, 3};
  null = 19 Gaussian clouds with the data's covariance; 5 reps → `results.json`.
- The paper's own generator was not used (the PDF can't be rendered on pascal: no poppler / PDF library); the zoo types are taken from the exposé.

Results (share of 5 reps with "loop found"; over the 9 noise × superposition conditions):
- Real loops: circle 44/45, Möbius 43/45, torus 40/45 found; the recovered angle matches the true one (PLV 0.85–0.98, lower only at the hardest condition).
- No loop, but found anyway: helix 41/45, sphere 37/45, Swiss roll 36/45, cluster grid 30/45, disk 19/45, segment 20/45.
→ With a same-covariance Gaussian null, the circle-R² test detects "curved / clustered structure", not "a loop". It is sensitive, not specific.
  On Llama, specificity came from the untrained-model null (which also has structure), not from R² itself.
