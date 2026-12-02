# E18 · Loop test + topological check (D007_2_4, option a)

- `analyze.py` / `analyze.sbatch`: CPU job 128076 (2 min 29 s, 2.3 GB). For the chosen loop also its H1 bar length (normalised by median pairwise distance);
  R2 / TOPO / BOTH verdicts vs. the same nulls: E16's synthetic zoo (19 Gaussian nulls) and Llama h29 per phrasing (20 untrained models).

Results (pass counts out of 30; R2 / TOPO / BOTH):
- synthetic, pure:  circle 30/30/30 · torus 30/30/30 · Möbius 27/26/26 · sphere 30/16/16 · helix 10/10/9 · disk 19/2/2 · Swiss roll 1/0/0 · segment 0/0/0
- synthetic, mixed: circle 30/30/30 · torus 30/29/29 · Möbius 22/14/13 · sphere 29/8/7 · helix 14/4/3 · disk 11/0/0 · Swiss roll 9/0/0 · segment 9/0/0
- Llama h29 vs. 20 untrained models: TOPO fails for every phrasing, incl. the real circles (bar 0.19–0.27 vs. untrained max 0.30–0.32);
  R2 alone passes weekdays t0/t1, months t0/t1/t3 as in E12.
→ With a Gaussian null, the hole check removes most false positives (disk, Swiss roll, segment ~0; sphere halved) and keeps circles/tori.
  With the untrained-model null on Llama it rejects everything: untrained models have equally long bars (as in E04).
  Natural combination (not run yet): learned = R² vs. untrained models; hole = bar vs. a structure-free (Gaussian) null.
