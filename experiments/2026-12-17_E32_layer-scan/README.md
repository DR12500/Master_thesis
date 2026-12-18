# E32 · Layer scan: at which layer does the answer sit? (goal card A, thread D022)
*Plan and criteria written on 2026-12-17, before the run. Sprint 2, approved by the user in the chat.*

**Question:** at which layer can the answer be moved by copying the model's inner state, and can this choose a layer without labels?

**Method:** causalab's `locate` analysis (runner `demos/weekdays_locate_demo`), Llama 3.1 8B, paper's wording, all 32 layers × all token positions. Two kinds of scan per concept (weekdays, months):

| Scan | What is copied in | Compared with | Correct answers needed? |
|---|---|---|---|
| `pairwise` | the state of one other prompt (only the start day/month differs) | the model's **own** output on that other prompt | **no** (only the list of possible answer words) |
| `centroid` | the average state of all prompts with the same answer | average output of that answer group | yes |

Each with two scores, both higher = better: `string_match` (share of cases with the same top answer) and `kl` (negative KL divergence, 0 = identical). Together 8 short scans.

**Why not `run_exp.sh --slurm`:** eight short scans in one job with a small fixed time limit, so that it can fit into a gap in the queue.

## How we read it (fixed before the run; last token only)
- **Found layer** = the earliest layer from which the pairwise `string_match` is >= 0.95 at that layer and all later ones. "Earliest", because copying the last token's state near the output almost automatically copies the answer, so late layers score well by construction.
- **The label-free choice works** if the found layer (a) differs by at most 2 from the one found with `centroid` by the same rule, and (b) the supervised curve beats the line there (E_BC, paired t-test p < 0.01, and isometry >= 0.9). Part (b) comes from E27 and E33, or from a follow-up.
- Expected from causalab's demo: about layer 18 for the centroid scan of weekdays (it tested only layers 0, 8, 16, 18, 20, 24; 18 was the first with score 1.0).
- A high score says "the answer can be moved from here", **not** "there is a clean circle here".

**Caveats:** one wording, one model. causalab's layer L = `hidden_states[L+1]`. The pairwise prompts differ only in the start value.

## Run
`sbatch precheck.sbatch` (CPU, only composes the configs) · `sbatch run.sbatch` (1 GPU, limit 40 min)

## Results (job 143911, 2026-12-17; stopped by the 29 min limit during the last of 8 scans, months `centroid` `kl`, which the criteria don't use)
Last token, `string_match`, earliest layer from which the score stays >= 0.95:

| | pairwise (no correct answers) | centroid (correct answers) |
|---|---|---|
| weekdays | **22** (0.90 from 18, 0.98 from 22) | **21** (1.00 at 18, dips to 0.946 at 20) |
| months | **21** (0.73 at 18, 0.99 at 21) | **21** (0.71 at 18, 0.98 at 21) |

(a) is met: both scans agree within 1 layer. (b) is **not tested**: no steering at layers 21 or 22. Both concepts jump at layer 18, as in Feucht et al. 2026. The scan finds where the answer is, not where a usable circle is: layer 24 is later and still fails in the default pipeline (E27).
