# E35 · From which layer on does the pipeline see the circle? (goal card A, thread D022)
*Plan written on 2026-12-17, before the run. CPU only, saved activations from E09, no new model run. Exploratory.*

**Why now:** Feucht et al. 2026 (arXiv 2605.01148, same model) report that the answer appears at the last token after layer 18, but that a circle can't be probed reliably there until layers 22–25. E27 showed that the supervised curve fails at layer 26, where causalab found no circle.

**Question:** per layer: is there a circle of the group averages, and does causalab's automatic check see it?

**What depends on it:** if the circle is there but the check misses it, the order step is the weak point and we don't need another layer. If there is no circle, the layer matters.

**Method:** weekdays and months, paper's wording, 1–7 ahead (49 and 84 prompts, as in causalab), last token, hidden_states 2, 4, …, 32 and 29 (causalab's layer L = `hidden_states[L+1]`, so 29 = layer 28; layer 26 = hidden state 27 is not saved, its neighbours 26 and 28 are). Per layer:
1. **causalab's check, rebuilt:** PCA on all prompts → group averages on the first two directions → "circle" if both have at least 10 % of the variance of these two and differ by less than 45 % (`builders.py:213`, `train.py:396`).
2. **Order there:** right neighbours by angle in these two directions.
3. **Circle of the group averages themselves:** PCA on the 7 (12) averages only → right neighbours by angle. This uses labels and is kinder to the circle.

**Reading (fixed before the run):** "the check is to blame" at a layer if (3) has all neighbours right and (1) says no circle.
**Sanity:** at hidden state 29 the check must find the circle with 7/7 and 12/12 (as in E26 at layer 28). Otherwise stop.

**Caveat:** activations are float16 from our own script, not causalab's run. 7 points with all neighbours right can happen by chance in a random order with probability 1/360, but averages of untrained models sometimes get there too (E22).

Run: `sbatch run.sbatch` → `results.json`

## Results (job 143928, 2026-12-17; sanity passed: layer 28 circle seen, 7/7 and 12/12)
Weekdays (causalab layer; order = right neighbours in the pipeline's own two directions):

| Layer | Answer's share of the spread | Order | Check sees a circle (difference < 0.45) |
|---|---|---|---|
| 15, 17 | 0.01 | 7/7 | no (0.76, 0.64) |
| 19 | 0.14 | 7/7 | no (0.84) |
| 21 | 0.33 | 7/7 | yes, just (0.44) |
| 23 | 0.36 | 7/7 | **no (0.61)** |
| 25 | 0.37 | 7/7 | **no (0.53)** |
| 26 (from E27's log) | – | – | **no (0.71)** |
| 27, 28, 29, 31 | 0.35–0.39 | 7/7 | yes (0.40, 0.31, 0.40, 0.14) |

1. **At layers 23 and 25 the check is to blame** (criterion met): the days are in the right order, but the oval is too flat for the 45 % limit. Layer 26 itself was not saved; E33 `L26_order` tests it.
2. The answer's share rises from 0.01 (layer 17) to 0.14 (19) and 0.33 (21), which fits Feucht et al. 2026 (answer after layer 18, circle from 22–25).

**Months: the order of the group averages is no evidence here.** Untrained models also get 12/12, because with 1–7 of 12 months ahead, neighbouring answers share most of their prompts' start months. The answer's share rises at the same place (0.05 at 17, 0.27 at 19, 0.45 at 21). Odd: at layer 27 the order is only 4/12 and 2/12, not explained.

**Careful:** early layers (weekdays 5–17) also show 7/7, but the answer explains only about 1 % of the spread there. Exploratory, one wording.

*Reviewed 2026-12-18: layer 26 itself was never checked for the order, only its neighbours (layers 25 and 27, both 7/7).*
