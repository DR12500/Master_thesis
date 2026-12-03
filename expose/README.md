# Thesis folder

Master's thesis: **Unsupervised Manifold Steering: Discovering and Navigating Concept Manifolds in LLMs without Labels** (Leibniz University Hannover, KBS; supervisors Prof. Dr. Sandipan Sikdar, Tobias Kalmbach). Set up 2026-11-20 (discussion D005).

```
~/Master_thesis/            (moved here from ~/thesis/ on 2026-11-21, D006)
  expose/
    README.md              this file: layout + source index
    *.tex / *.pdf          exposé versions (expose_V2.md no longer exists)
    sources/               PDFs of the exposé's references, named NN_<firstauthor><year>_<short-title>_<arxiv-id>.pdf
  expose_Dominik_Rittner_V2.pdf   the submitted exposé PDF
  experiments/             thesis experiments, one folder each: <date>_E<NN>_<name>/ (scripts, results.json, README.md)
  causalab/                code (git-ignored)
  discussions/             discussion files with Claude
```

Related: discussions in `~/Master_thesis/discussions/`, code in `~/Master_thesis/causalab` (branch `manifold_steering`), reproduction plan in `~/methodology/methodology_recommendations.md`.

## Source index (exposé reference numbers)

All arXiv titles were checked against the arXiv API on 2026-11-20. "web/journal" = not downloaded (no arXiv version or not a paper).

| # | Reference | Local file / link | Used in exposé |
|---|---|---|---|
| 1 | Zou et al. 2023, Representation Engineering | `sources/01_zou2023_repe_2310.01405.pdf` · [arXiv:2310.01405](https://arxiv.org/abs/2310.01405) | §1, §4.4 |
| 2 | Elhage et al. 2022, Toy Models of Superposition | `sources/02_elhage2022_toy-superposition_2209.10652.pdf` · [arXiv:2209.10652](https://arxiv.org/abs/2209.10652) | §2, §3.1 |
| 3 | Engels et al. 2025, Not All LM Features Are One-Dimensionally Linear (ICLR) | `sources/03_engels2025_not-all-features-linear_2405.14860.pdf` · [arXiv:2405.14860](https://arxiv.org/abs/2405.14860) | §2, §3.1, §4.1, §4.3 |
| 4 | Modell, Rubin-Delanchy, Whiteley 2025, Origins of Representation Manifolds | `sources/04_modell2025_origins-representation-manifolds_2505.18235.pdf` · [arXiv:2505.18235](https://arxiv.org/abs/2505.18235) | §2, §3.1, §6 |
| 5 | Gurnee et al. 2025, When Models Manipulate Manifolds (counting) | `sources/05_gurnee2025_manipulate-manifolds_2601.04480.pdf` · [arXiv:2601.04480](https://arxiv.org/abs/2601.04480) (+ web: transformer-circuits.pub/2025/linebreaks) | §2, §3.1 |
| 6 | Korznikov et al. 2026, Sanity Checks for SAEs | `sources/06_korznikov2026_sae-sanity-checks_2602.14111.pdf` · [arXiv:2602.14111](https://arxiv.org/abs/2602.14111) | §2, §4.1, §6 |
| 7 | Bereska & Gavves 2024, Mech. Interp. for AI Safety – A Review | `sources/07_bereska2024_mechinterp-safety-review_2404.14082.pdf` · [arXiv:2404.14082](https://arxiv.org/abs/2404.14082) | §3.1 |
| 8 | Park, Choe, Veitch 2024, Linear Representation Hypothesis (ICML) | `sources/08_park2024_linear-representation_2311.03658.pdf` · [arXiv:2311.03658](https://arxiv.org/abs/2311.03658) | §3.1 |
| 9 | Bhalla, Fel, Rager et al. 2026, Do SAEs Capture Concept Manifolds? | `sources/09_bhalla2026_saes-concept-manifolds_2604.28119.pdf` · [arXiv:2604.28119](https://arxiv.org/abs/2604.28119) | §3.1, §4.1, §5, §6 |
| 10 | Geiger et al. 2026, The World Inside Neural Networks (Goodfire) | web: https://www.goodfire.com/research/the-world-inside-neural-networks | §3.1, §5 |
| 11 | Karkada et al. 2026, Symmetry in Language Statistics … | `sources/11_karkada2026_symmetry-language-statistics_2602.15029.pdf` · [arXiv:2602.15029](https://arxiv.org/abs/2602.15029) | §3.2 |
| 12 | Prieto et al. 2026, From Data Statistics to Feature Geometry (ICLR) | `sources/12_prieto2026_data-statistics-feature-geometry_2603.09972.pdf` · [arXiv:2603.09972](https://arxiv.org/abs/2603.09972) | §3.2 |
| 13 | Biderman et al. 2023, Pythia (ICML) | `sources/13_biderman2023_pythia_2304.01373.pdf` · [arXiv:2304.01373](https://arxiv.org/abs/2304.01373) | §3.2 |
| 14 | Gu & Dao 2023, Mamba | `sources/14_gu2023_mamba_2312.00752.pdf` · [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) | §3.2, §8 |
| 15 | Feucht et al. 2026, Arithmetic in the Wild | `sources/15_feucht2026_arithmetic-in-the-wild_2605.01148.pdf` · [arXiv:2605.01148](https://arxiv.org/abs/2605.01148) | §3.2 |
| 16 | Bhalla, Fel, Rager et al. 2026, Can SAEs Capture Neural Geometry? (blog) | web: https://www.goodfire.com/research/can-saes-capture-neural-geometry | §4.1 |
| 17 | Shafran et al. 2026, From Directions to Regions (MFA, ICML) | `sources/17_shafran2026_directions-to-regions-mfa_2602.02464.pdf` · [arXiv:2602.02464](https://arxiv.org/abs/2602.02464) | §4.2 |
| 18 | Francel 2026, SMIXAE | `sources/18_francel2026_smixae_2605.09224.pdf` · [arXiv:2605.09224](https://arxiv.org/abs/2605.09224) | §4.2, §6 |
| 19 | Gardinazzi et al. 2024, Persistent Topological Features in LLMs | `sources/19_gardinazzi2024_persistent-topology-llms_2410.11042.pdf` · [arXiv:2410.11042](https://arxiv.org/abs/2410.11042) | §4.3 |
| 20 | Tauzin et al. 2021, giotto-tda (JMLR) | `sources/20_tauzin2021_giotto-tda_2004.02551.pdf` · [arXiv:2004.02551](https://arxiv.org/abs/2004.02551) | §4.3, §6 |
| 21 | **Wurgaft, Rager, Kowal et al. 2026, Manifold Steering** (the paper being reproduced) | `sources/21_wurgaft2026_manifold-steering_2605.05115.pdf` · [arXiv:2605.05115](https://arxiv.org/abs/2605.05115) | §4.4, §6, §8 |
| 22 | Wu et al. 2025, AxBench (ICML) | `sources/22_wu2025_axbench_2501.17148.pdf` · [arXiv:2501.17148](https://arxiv.org/abs/2501.17148) | §5, §6 |
| 23 | Appapogu et al. 2026, MAxBench | `sources/23_appapogu2026_maxbench_2609.13072.pdf` · [arXiv:2609.13072](https://arxiv.org/abs/2609.13072) | §5, §6 |
| 24 | Karvonen et al. 2025, SAEBench | `sources/24_karvonen2025_saebench_2503.09532.pdf` · [arXiv:2503.09532](https://arxiv.org/abs/2503.09532) | §5 |
| 25 | Modell 2026, Probing for Representation Manifolds in Superposition | `sources/25_modell2026_probing-manifolds-superposition_2605.18537.pdf` · [arXiv:2605.18537](https://arxiv.org/abs/2605.18537) | §6 |
| 26 | Tiblias et al. 2026, Supervised MDS (TMLR) | `sources/26_tiblias2026_supervised-mds_2510.01025.pdf` · [arXiv:2510.01025](https://arxiv.org/abs/2510.01025) | §6 |
| 27 | Oozeer et al. 2026, Riemannian-Manifold Steering | `sources/27_oozeer2026_riemannian-manifold-steering_2605.24942.pdf` · [arXiv:2605.24942](https://arxiv.org/abs/2605.24942) | §6 |
| 28 | Tenenbaum, de Silva, Langford 2000, Isomap (Science) | journal, not downloaded | §6 |
| 29 | Coifman & Lafon 2006, Diffusion Maps (ACHA) | journal, not downloaded · [DOI 10.1016/j.acha.2006.04.006](https://doi.org/10.1016/j.acha.2006.04.006) (free copies exist on course pages, unofficial) | §6; slide 10 (D017) |
| 30 | Fay et al. 2026, Shape of Adversarial Influence (ICLR) | `sources/30_fay2026_shape-adversarial-influence_2505.20435.pdf` · [arXiv:2505.20435](https://arxiv.org/abs/2505.20435) | §8 |
| 31 | Google DeepMind Safety Research 2025, Negative Results for SAEs | web: deepmindsafetyresearch.medium.com (see exposé for full URL) | §8 |
| 32 | Arad, Mueller, Belinkov 2025, SAEs Are Good for Steering (EMNLP) | `sources/32_arad2025_saes-steering-feature-selection_2505.20063.pdf` · [arXiv:2505.20063](https://arxiv.org/abs/2505.20063) | §8 |
| 33 | Sun et al. 2026, Valence-Arousal Subspace in LLMs | `sources/33_sun2026_valence-arousal_2604.03147.pdf` · [arXiv:2604.03147](https://arxiv.org/abs/2604.03147) | §8 |
| 34 | Jones 2024, Diffusion Geometry | `sources/34_jones2024_diffusion-geometry_2405.10858.pdf` · [arXiv:2405.10858](https://arxiv.org/abs/2405.10858) | slide 10 (D017); cited in Wurgaft et al. Sec. 8 |
| 35 | Jones & Lanners 2026, Computing Diffusion Geometry | `sources/35_jones2026_computing-diffusion-geometry_2602.06006.pdf` · [arXiv:2602.06006](https://arxiv.org/abs/2602.06006) | slide 10 (D017); Wurgaft Sec. 8 |
| 36 | Meilă & Zhang 2023, Manifold Learning: What, How, and Why (Annu. Rev. Stat. Appl. 2024) | `sources/36_meila2023_manifold-learning-survey_2311.03757.pdf` · [arXiv:2311.03757](https://arxiv.org/abs/2311.03757) | slide 10 (D017); Wurgaft Sec. 8 |
| 37 | Brand 2002, Charting a Manifold (NeurIPS 15) | `sources/37_brand2002_charting-a-manifold_nips.pdf` · [NeurIPS](https://papers.nips.cc/paper/2165-charting-a-manifold) | slide 10 (D017); Wurgaft Sec. 8 |
| 38 | Schölkopf, Smola, Müller 1997, Kernel PCA (ICANN '97, LNCS 1327) | not downloaded (paywalled) · [DOI 10.1007/BFb0020217](https://doi.org/10.1007/BFb0020217); journal version Neural Computation 1998, [DOI 10.1162/089976698300017467](https://doi.org/10.1162/089976698300017467) | slide 10 (D017); Wurgaft Sec. 8 |
| 39 | Roweis & Saul 2000, LLE (Science 290) | not downloaded · PDF on the [author page](https://cs.nyu.edu/~roweis/lle/publications.html); [DOI 10.1126/science.290.5500.2323](https://doi.org/10.1126/science.290.5500.2323) | slide 10 (D017); Wurgaft Sec. 8 |
| 40 | Bookstein 1989, Principal Warps: Thin-Plate Splines (IEEE TPAMI 11) | not downloaded (paywalled) · [DOI 10.1109/34.24792](https://doi.org/10.1109/34.24792) | the fitting protocol Wurgaft et al. actually use (Sec. 2.2, 4, 8) |
