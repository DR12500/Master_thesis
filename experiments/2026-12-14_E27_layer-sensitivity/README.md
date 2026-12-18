# E27 · Layer sensitivity check: does the supervised weekdays result depend on layer 28? (B13)

*Plan written and approved (chat, 2026-12-14) **before** the runs. Roadmap: B13; decides whether B14 (label-free layer choice) is needed.*

## Objective
Find out whether the supervised weekdays result depends on layer 28.

## Motivation
All our supervised results use layer 28 of 32 (Llama 3.1 8B). The paper's only stated reason is "a late layer … to ensure that concept geometries are fully computed" (Wurgaft et al. 2026, App. A.2). So the layer is an untested assumption.

## Hypothesis and criteria (fixed before the runs)
- **Robust** if at **both** layers 26 and 30:
  1. E_BC curve < E_BC line, paired t-test p < 0.01, and
  2. isometry of the curve r ≥ 0.9.
- **Not robust** if either layer fails one of them → B14 becomes necessary.
- **Layer 24 is exploratory** (not part of the decision): the answer order first appears around layers 24–26 (E13), so it may break here.

## Out of scope
Other concepts, other wordings, label-free steps, the 70B model.

## Setup
- Same pipeline as E26 run (a) (`weekdays_supervised`, layer 28 = reference); only the layer changes. E26's `run_pipeline.py` is called unchanged, no step swaps.
- Overrides: `locate.layers`, `subspace.layers`, `activation_manifold.layers` = [L]. causalab's layer L = `hidden_states[L+1]`.
- Check: baseline accuracy and the output manifold do not depend on the layer and must equal E26 (a).

## Files
- `run.sbatch` (GPU job; `sbatch run.sbatch <layer>`), `summarize.py` (stdlib, small JSON reads only), `artifacts/L<layer>/`, `logs/`.

- Jobs: layer 26 = 142748, layer 30 = 142749, layer 24 = 142750 (starts after 142748; at most 2 GPU jobs at once).

## Results (2026-12-18; E_BC ± SE over 50 pairs)
| Layer | Energy curve / line | p | Isometry curve | Pullback curve / line | causalab sees a circle | Criteria |
|---|---|---|---|---|---|---|
| 24 (exploratory) | 1.38 ± 0.05 / 1.52 ± 0.14 | 0.25 | 0.51 | 0.59 / 0.51 | no | – |
| 26 | 1.33 ± 0.06 / 1.42 ± 0.13 | 0.44 | 0.47 | 0.43 / 0.44 | no | **fails** |
| 28 (E26 a) | 0.32 ± 0.02 / 1.40 ± 0.13 | 1e-10 | 0.99 | 0.72 / 0.42 | yes | reference |
| 30 | 0.37 ± 0.04 / 2.08 ± 0.18 | 8e-13 | 0.95 | 0.72 / 0.38 | yes | passes |

**Not robust** by our rule (layer 26 fails). But the failures come exactly where the circle check says "no circle"; with the order given, layer 26 works (E33). E41: raising only the limit of the check makes layer 26 work, so its "no" is enough to explain that failure (layers 18 and 24 not rerun).
