# E39 · Where does the free curve fail? (goal card D, thread D025) + missing numbers for E31 (D026)
*Written on 2026-12-18, before the run. CPU only, saved outputs of E25, E31 and E38. Small check without asking (handbook §C8a).*

**Why:** E38 failed: energy of the free curve 2.03, line 1.53, supervised curve 0.64 (E25). What should be fixed first?

**Part 1 (E38):** normal energy per steering step (50 steps, mean over pairs and prompts) for the free curve, its line, and the supervised curve, all with E25's ruler. Also the names on the way.
- Reading, fixed before the run: energy already high at the **ends** (mean of the first and last 3 steps at least half of the mean of the middle 20 steps) → the curve misses the data even where it has a name; smoothing or naming is the problem. Low at the ends, high in between → the stretches between the names are the problem.
- Also: share of pairs that start on the start month and end on the target month, and share of paths that pass a wrong month.

**Part 2 (E31):** natural probability on day names (needed: at least 0.70) and the order of the days along the fitted curve (method of E29: top names along the paths between neighbours).

Run: `sbatch run.sbatch` → `results.json`

## Results (job 144132)
| | Sum | Energy per step, ends | middle | Start and target month right | Passes a wrong month |
|---|---|---|---|---|---|
| free curve (E38) | 2.03 | **0.043** | 0.040 | **40 %** | 28 % |
| its line | 1.53 | 0.018 | 0.053 | 100 % | 0 % |
| supervised curve (E25) | 0.64 | 0.013 | 0.013 | 100 % | 0 % |

**Part 1:** the energy is as high at the ends as in the middle → by the rule, smoothing or naming is the problem, not the stretches between the names. Example: the place named "January" makes the model say December, the place named "February" makes it say March. The months are in the right order. In the first two PCA directions the names point the right way, but January to August sit 13–28 % too far inside (Reviewer). This favours "too far inside"; E40 tests it.
**Part 2 (E31):** natural probability on day names 0.744 (needed 0.70: ok); order along the curve Sun, Sat, Mon, Fri, Tue, Thu, Wed: 2 of 6 neighbours right.
