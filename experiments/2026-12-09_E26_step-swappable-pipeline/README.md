# E26 · Step-swappable supervised pipeline (backlog B03)

**Date:** 2026-12-09 · **Status:** jobs submitted, results pending

## Goal
Thesis design: start from causalab's supervised manifold-steering pipeline (Wurgaft et al. 2026, branch
`manifold_steering`, pinned at 1b6f43a) and replace **one** label-dependent step at a time, measuring the
same end metrics (E_BC naturalness, isometry r, pullback R²). E26 builds the harness for that:
(1) a map of where class labels enter the pipeline, (2) a wrapper that runs causalab's runner unchanged
but lets each label-dependent step be swapped in-process, (3) a reproduction run per domain plus one
control swap (`order=shuffled`).

## Files
| file | what |
|---|---|
| `steps.py` | registry `STEPS[step][variant]` of hook functions; `supervised` = no-op (causalab's own behaviour) |
| `run_pipeline.py` | entry point: `run_pipeline.py <domain> <runner> <out_root> [--swap step=variant ...] [hydra overrides]`; installs the swaps, writes `<out_root>/e26_steps.json`, then runs `causalab.runner.run_exp` as `__main__` (E23 pattern) |
| `run.sbatch` | GPU job (ampere, 1 GPU, 4 CPU, 48 GB, 2 h, thread vars = 4, `/usr/bin/time -v`): `sbatch run.sbatch <domain> <runner> <run_name> [--swap ...]` |
| `summarize.py` | stdlib-only table over `artifacts/*` (accuracy, E_BC curve/line + t-test, isometry, pullback R²) |
| `artifacts/<run_name>/` | causalab output (`<run_name>/<domain>/...`) + `e26_steps.json` |
| `logs/` | Slurm stdout/stderr |

## Where labels enter
Code paths relative to `~/Master_thesis/causalab/causalab/`. "Label" = the class value of the target
variable `result` (the answer weekday/month) of each prompt. Default configs: `subspace.method=pca`,
`activation_manifold.intrinsic_mode=pca`, `output_manifold.intrinsic_mode=pca`.

| # | step (E26 name) | file:line | what the label is used for | label needed for… |
|---|---|---|---|---|
| 0 | data | `tasks/natural_domains_arithmetic/causal_models.py:58` (`create_causal_model`), `tasks/loader.py:143` | the prompt set itself is enumerated from the causal model (entity × number → result) | prompt construction (not a pipeline step) |
| 1 | readout | `analyses/baseline/main.py:287,307` | accuracy = argmax over the W label tokens vs. true class | metric only |
| 2 | — (none) | `analyses/subspace/pca.py` (`find_pca_subspace`), `analyses/subspace/main.py:296,651` | PCA on **all** prompts' activations; labels only colour the plots | label-free |
| 3 | grouping | `methods/spline/train.py:362-370` (`extract_parameters_from_dataset`), `methods/spline/builders.py:95` (`compute_centroids`), called at `train.py:407` | prompts grouped by class → W activation centroids = spline control points | activation manifold |
| 4 | order | `analyses/activation_manifold/main.py:345` (`embeddings=task.causal_model.embeddings`), `tasks/natural_domains_arithmetic/causal_models.py:195-202,215` (value → index, period W) | class → scalar position (Mon=0 … Sun=6), period W | **only** grouping and centroid row order in pca mode (`train.py:396-485`): the spline coordinates are the angle of the centroids' top PCs (`detect_periodic_dims`/`remap_periodic_to_angle`, `train.py:443-447`), not the class order. Only in `intrinsic_mode=parameter` (`train.py:486-530`) do the positions + periods become the spline coordinates |
| 5 | readout | `analyses/output_manifold/main.py:179` (`class_probabilities`), `analyses/path_steering/main.py:374` (`tokenize_variable_values`) | output space = probabilities of the W label tokens + "other" | output manifold, E_BC, isometry, pullback |
| 6 | grouping | `analyses/output_manifold/main.py:306-316` (`_class_assignments` via `task.intervention_value_index`) | per-class mean output distribution → W belief centroids (Hellinger PCA TPS, `methods/spline/belief_fit.py:246-300`) | output manifold |
| 7 | grouping | `analyses/path_steering/main.py:548-576` | steering endpoints = per-class activation centroids (PCA + raw), encoded onto the spline | path steering endpoints |
| 8 | pairs | `analyses/path_steering/main.py:422-443` (`_sample_pairs`, seed) ; extra pairs `:947` | steered pairs = class-index pairs (weekdays: all 21 + 29 extra; months: 50 of 66 sampled) | E_BC, coherence |
| 9 | correspondence (grouping) | `methods/scores/isometry.py:276-282` | activation control point row i ↔ belief control point row i (same class) — implicit, relies on both being in class-index order | isometry r |
| 10 | correspondence (grouping) | `methods/scores/distance_from_behavior_manifold.py:18-21` | "geodesic" E_BC variant: reference = matched point on the belief geodesic between the **same two classes** ("manifold" variant: nearest belief-manifold point, no class needed) | E_BC (geodesic variant) |
| 11 | pairs + grouping | `analyses/pullback/main.py:335-340` (pairs), `:429`, `:700` (per-class samples / belief path between class centroids) | pullback start/end classes and belief target path | pullback R² |

**Main reading:** in the default (pca) configuration the class **order** does not shape any manifold —
both splines take their coordinates from PCA angles of the centroids. Labels enter through **grouping**
(which prompts form a centroid, steps 3/6/7), the **readout** (W label tokens as output space, 1/5), the
**cross-space correspondence** (class i ↔ class i, steps 9/10/11) and **pair choice** (8/11).

## Hook interface (`steps.py`)
`STEPS = {step: {variant: apply(ctx)}}`, selected with `--swap step=variant`; unspecified steps = `supervised`.

| step | hook point(s) a non-supervised variant patches | variants |
|---|---|---|
| `grouping` | `causalab.tasks.loader.Task.intervention_value_index`, `causalab.methods.spline.train.extract_parameters_from_dataset` | `supervised` |
| `order` | `causalab.tasks.natural_domains_arithmetic.causal_models.CREATE_CAUSAL_MODEL` (+ `methods.spline.train.compute_centroids` for row order) | `supervised`, `shuffled` |
| `pairs` | `causalab.analyses.path_steering.main._sample_pairs` | `supervised` |
| `readout` | (none yet) | `supervised` |

`order=shuffled`: class i gets position `perm[i]`, `perm = numpy.RandomState(0).permutation(W)` (same
permutation as causalab's own `activation_manifold.embedding_shuffle_seed=0`). Class identity, output
tokens and pairs are unchanged. Because `compute_centroids` sorts centroid rows by position, the wrapper
puts the rows back into class-index order, so the isometry row alignment (#9) is not broken as a side
effect. The permutation is printed to the job log (`[E26] order=shuffled: ...`).

## Runs (Slurm, ampere, paper wording = causalab default template)
| run | swaps | job | dependency |
|---|---|---|---|
| (a) `artifacts/weekdays_supervised` | none | 140994 | — |
| (b) `artifacts/months_supervised` | none | 140995 | — |
| (c) `artifacts/weekdays_order-shuffled` | `order=shuffled` | 140996 | `afterany:140995` |

Command: `sbatch run.sbatch <domain> runners/<domain>/<domain>_8b_pipeline <run_name> [--swap order=shuffled]`.

## Results: pending
After the jobs finish: `python3 summarize.py` (reads small JSON only) and `sacct -j 140994,140995,140996 --format=JobID,Elapsed,MaxRSS,State`.

Reference numbers (paper wording):
| | accuracy | E_BC curve | E_BC line | isometry curve / line | pullback R² opt / lin |
|---|---|---|---|---|---|
| weekdays wording 0 (D003) | 0.92 | 0.33 ± 0.02 | 1.40 | 0.99 / 0.89 | 0.72 / 0.42 |
| months wording 0 (E11) | 0.99 | 0.37 ± 0.01 | 1.08 ± 0.05 | 0.89 / 0.52 | — (no pullback in months runner) |

Pass criterion for (a)/(b): reproduce these within run-to-run noise.

Expectation for (c): the plan expected curve E_BC clearly worse than (a). **Code reading predicts
otherwise:** with `intrinsic_mode=pca` the class order only reaches `compute_centroids` as a grouping key
and row order (both neutralised), so (c) should equal (a) up to GPU nondeterminism. If so, (c) is
evidence that the default supervised pipeline does not use the label order at all — the label
dependence sits in grouping, readout, correspondence and pair choice. A real order control would need
`activation_manifold.intrinsic_mode=parameter` (and `output_manifold.intrinsic_mode=parameter`) for both
the reference and the shuffled run.

## Added by the Scrum Master (2026-12-09): a real order control in `parameter` mode

In causalab's default `intrinsic_mode: pca` (activation and output manifold), the spline coordinates come from the PCA angle of the class centroids (`methods/spline/train.py:396-447`); the class order is used only in `parameter` mode (`train.py:486`). So run (c) tests **whether the default pipeline ignores the label order** (expected: (c) ≈ (a)), not whether the hook is live. Two extra weekdays runs give the real control:

| Run | Swap | Overrides | Job |
|---|---|---|---|
| (d) weekdays, parameter mode, supervised | — | `activation_manifold.intrinsic_mode=parameter output_manifold.intrinsic_mode=parameter` | 140998 (after 140994) |
| (e) weekdays, parameter mode, shuffled order | `--swap order=shuffled` | same | 140999 (after 140998) |

Expected: (e) clearly worse than (d) (curve E_BC up, isometry down) → the order hook works. At most 2 GPU jobs run at once (dependency chain).

## Results (2026-12-10; all 5 jobs COMPLETED, no errors; `python3 summarize.py`)

| Run | Swap | acc | E_BC curve | E_BC line | iso curve | iso line | pullback R² opt | lin |
|---|---|---|---|---|---|---|---|---|
| (a) weekdays | none | 0.94 | 0.32 ± 0.02 | 1.40 ± 0.13 | 0.99 | 0.89 | 0.72 | 0.42 |
| (b) months | none | 1.00 | 0.33 ± 0.01 | 1.08 ± 0.05 | 0.88 | 0.52 | – | – |
| (c) weekdays, pca mode | order=shuffled | 0.94 | 0.32 ± 0.02 | 1.40 ± 0.13 | 0.99 | 0.89 | 0.72 | 0.42 |
| (d) weekdays, parameter mode | none | 0.94 | 0.35 ± 0.02 | 1.39 ± 0.13 | 1.00 | 0.89 | 0.68 | 0.43 |
| (e) weekdays, parameter mode | order=shuffled | 0.94 | 0.39 ± 0.01 | 1.26 ± 0.09 | 1.00 | 0.62 | 0.88 | 0.46 |

E_BC: n = 50 pairs, curve < line with p ≤ 1.3e-9 in every run. Months pullback is not part of the months runner (E17 did it separately).

- **Reproduction:** (a) matches D003 (acc 0.92, 0.33 vs 1.40, iso 0.99/0.89, pullback 0.72/0.42); (b) matches E11 (acc 0.99, 0.37 vs 1.08, iso 0.89/0.52). The wrapper does not change results.
- **(c) = (a) exactly,** as expected: pca mode takes the order from the centroid geometry and ignores the label order.
- **(e) is not worse than (d)**, against the expectation. Curve E_BC is only slightly higher (0.39 vs 0.35); the line baseline and pullback even move in its favour. Likely reason: the shuffled order is applied to the activation and the output manifold alike (both come from the causal model), so the curve-vs-curve end metrics stay self-consistent. **The end metrics do not detect a wrong order when both sides use the same labels.** The order step needs its own check (see D018: frozen labelled scorer + label-free ruler). One permutation, one seed; why pullback R² rises is not explained yet.
