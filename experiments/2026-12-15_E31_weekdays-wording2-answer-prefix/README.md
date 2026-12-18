# E31 · Weekdays wording 2 with the answer start "It will be" (thread D026)
**Question:** does the curve win again for weekdays on wording 2 when the next word is clearly the day? E24 showed this for months; for weekdays it was never run.

**Why:** on wording 2 only 0.37 of the probability falls on day names (E29), although the top word is a day in 42 of 49 prompts (E23). So the first-word problem may matter for weekdays too.

**Method:** same as E23 weekdays (layer 28, same runner, default `pca` order), one change: the prompt ends with `A: It will be`.

## Criteria (fixed on 2026-12-15, before the run)
Reference (E23): accuracy 0.59, energy curve / line 0.92 / 0.32.

**Check first:** at least 0.70 of the natural probability is on day names (as on wording 0: 0.74). If not, the prefix did not repair the outputs and the run does not answer the question.

"Curve wins" = curve lower than line, paired t-test p < 0.01. "Order right" = 7 of 7 neighbours right along the fitted curve (E29's `order.py`).

| Curve wins? | Order right? | Meaning |
|---|---|---|
| yes | no | clear outputs are enough, the wrong order was not the reason |
| yes | yes | the prefix repaired both; only together with E30 can we separate them |
| no | yes | neither clear outputs nor the right order is enough, something else matters |
| no | no | the wrong order is still a candidate |

**With E30** (right order, unclear outputs): if E30 also lets the curve win, the order alone is enough. If E30 does not, but E31 does, clear outputs are needed.

**Expectation:** curve wins and the order is right, as for months in E24.

## Run
`sbatch run.sbatch` (1 GPU; E23 weekdays took 1 h 48 min)

## Results (2026-12-18)
Accuracy 0.88, natural probability on day names 0.74 (check passed). Energy curve / line 1.40 ± 0.08 / 1.15 ± 0.09 (p = 0.03, the line is lower), isometry 0.51. causalab sees no circle; order along the curve 2 of 6 neighbours right (E39). → **Row "no / no": clear outputs alone are not enough, the wrong order is still a candidate.** Together with E30 (right order → the curve wins), the order is the likely reason for weekdays. The expectation (curve wins) was wrong.
