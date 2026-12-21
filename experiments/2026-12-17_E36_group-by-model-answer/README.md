# E36 · Grouping by the model's own answer instead of the correct one (goal card D, thread D025)
*Written on 2026-12-17, before the run. Goal card approved by the user in the chat.*

**Card question:** how much worse does the curve get if the points are grouped by the model's own answer instead of the correct one?

## Part 1: check on saved activations (CPU)
**Why first:** it shows where the two groupings differ at all, and so which GPU runs are worth it.

**Data:** E09, trained Llama 3.1 8B, hidden state 29 (= causalab's layer 28), last token, 1–7 ahead, wordings 0, 1, 2 (weekdays 49 prompts each, months 84). Model's own answer = the most likely name among the 7 (12) names (`pred_among_values`). This needs the list of names, not the correct answers.

**Per concept × wording × grouping (correct / model's own):**
- share of prompts where both groupings agree; smallest group;
- causalab's circle check and the order in the pipeline's own two directions (as in E35);
- order of the group averages on their own best plane;
- how far the averages move when the grouping changes, as a share of the mean distance between averages.

**Decision rule (fixed before the run):**
- averages move by less than 10 % and the order is the same → no GPU run needed for this case, one control run is enough;
- otherwise → GPU steering run with the model's own grouping, same ruler as the supervised version.
- A name that the model never answers leaves an empty group: then the curve can't be built this way, and we report that.

**Caveats:** months: the order of averages is weak evidence with 1–7 of 12 (E35). Own activations (float16), not causalab's run. Steering itself is not tested here.

## Part 2: steering (GPU, at most 4 jobs)
Filled in after part 1.

## Results part 1 (job 143931, 2026-12-17)
| Case | Groupings agree | Averages move (share of the mean distance) | Order in the pipeline's plane: correct / own groups | Check sees a circle: correct / own |
|---|---|---|---|---|
| weekdays w0 | 92 % | 0.13 | 7/7 / 7/7 | yes / yes |
| weekdays w1 | 90 % | 0.12 | 7/7 / 7/7 | yes / yes |
| weekdays w2 | 67 % | 0.45 | 7/7 / **2/7** | no / no |
| months w0 | 99 % | 0.02 | 12/12 / 12/12 | yes / yes |
| months w1 | 90 % | 0.11 | 12/12 / 12/12 | yes / yes |
| months w2 | 77 % | 0.28 | 2/12 / 1/12 | yes / yes |

- Wordings 0 and 1: the model's own answers give the same order. Months w0: no GPU run needed (rule).
- Wording 2: the groups differ a lot, so steering has to be tested.
- **Weekdays w2 with the correct groups: the order is 7/7, but causalab's check says "no circle"** (difference 0.66, limit 0.45) and the pipeline then uses only the first direction. So the wrong order found in E29 for weekdays comes from the check, as at layers 23–26 (E35). Months w2 is different: there the order in the plane really is wrong.
- Own groups have uneven sizes (weekdays w2: 4 to 15 prompts; months w2: 2 to 11).

## Part 2: three steering runs (plan fixed before the runs)
| Run | Order of the curve | Compare with (same ruler) |
|---|---|---|
| weekdays w0 | found by causalab (default) | E26 (a): 0.32 vs. line 1.40 |
| weekdays w2 | order of the names given | E30 weekdays |
| months w2 | order of the names given | E30 months |

Only the groups of the curve and of the start/target points change; the ruler keeps the correct answers. The pullback is left out (not a criterion). For w2 the order of the **names** (Mon, Tue, …) is given, not the answer of any prompt.

**Reading:** difference to the supervised curve in percent of the gap between supervised curve and line, for both energies, ± SD. Up to 10 %: the correct answers hardly matter for the curve. Above 20 %: they matter. In between: open. If the supervised curve doesn't beat the line (possible on w2), only the raw difference is reported.
**Not tested:** other layers, wording 1, letters, ages.

**Added 2026-12-17, before the runs:** the two wording 2 runs use `parameter` mode, which also rescales all PCA directions to the same size. E30 does the same, so this comparison is fair. Don't compare them directly with E23.

## Results part 2 (2026-12-18; same ruler within each row)
| Case | Own groups: curve / own line | p | Supervised curve / line | Price, normal energy | Price, stricter energy |
|---|---|---|---|---|---|
| weekdays w0 | 0.62 ± 0.06 / 1.59 ± 0.13 | 1e-7 | 0.32 / 1.40 (E26 a) | **27 %** | 11 % (1.24 vs. 0.66, line 5.86) |
| weekdays w2 | 0.33 ± 0.02 / 0.36 ± 0.02 | 0.36 | 0.08 / 0.31 (E30) | **106 %** | 59 % (0.49 vs. 0.10, line 0.75) |
| months w2 | 0.61 ± 0.06 / 0.55 ± 0.05 | 0.14 | 0.30 / 0.33 (E30) | not meaningful (gap only 0.03) | 41 % (0.64 vs. 0.33, line 1.08) |

± = SE over 50 pairs; SD = SE × 7.1.

- **Wording 0:** the curve still clearly beats the line. Its energy rises by 27 % of the supervised gap (stricter energy: 11 %). The line also gets worse with the new start and target points, so the advantage over the own line shrinks by only 9 %.
- **Wording 2:** with own groups the curve no longer beats the line on the normal energy (p = 0.36 and 0.14). On the stricter energy it still does (0.49 vs. 0.89 and 0.64 vs. 1.30, p < 1e-6).

### Corrections after the review (2026-12-18)
How much of the advantage over the line is lost, measured in two ways:

| Case | Formula fixed before the run (against the supervised line), normal / stricter | Against the own line, normal / stricter |
|---|---|---|
| weekdays w0 | 27 % / 11 % | **9 % / 5 %** |
| weekdays w2 | 106 % / 59 % | 86 % / 38 % |
| months w2 | – / 41 % | – / 11 % |

- The 27 % has an SE of roughly 6 points (hand calculation), so "above 20 %" is not certain.
- **The ruler favours the correct groups:** it is built from outputs averaged by the correct answer. On w2 the model answers differently in a third of the prompts, so part of the price may only be the ruler. **Done in E44 (2026-12-19):** with an own-answer ruler the price disappears, also on w0; that ruler favours own groups, so the energy cannot rank the two methods.
- Weekdays w1 (0.12) and months w1 (0.11) were above the 10 % limit, but were not run (budget).
- The w0 ruler is built the same way as in E26 (a), but is not byte-identical to it.
