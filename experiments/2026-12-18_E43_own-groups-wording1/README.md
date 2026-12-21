# E43 · Own groups on wording 1 (goal card D, thread D025)
*Plan and criteria written on 2026-12-18, before the runs. Decided by Claude (handbook §C8.0).*

**Question:** E36 grouped the points by the model's own answer instead of the correct one, and the curve beat the line on weekdays, wording 0. Does this also hold on wording 1, for weekdays and months?

**Why now:** the free curve (E37–E42) gives the order, but names share points. With own groups each name has its own average.

**Method:** as E36, weekdays wording 0: only the groups of the curve and of the start/target points change (model's own answer, from E09). Order found by causalab from the points (`pca` mode), paper's layer 28, last token. The ruler stays supervised. No pullback.

**Known before (E36 part 1, CPU):** own and correct groups agree for 90 % of the prompts in both cases; order right (7/7, 12/12); the circle check sees a circle.

## Criteria (fixed before the runs)
A case **works** if
1. the energy of the curve is lower than that of its own line (paired t-test, p < 0.01), **and**
2. at least 90 % of the paths start and end at the right name.

- Both work: own groups work on wordings 0 and 1 (with E36). One: it depends on the case. None: E36 was a single good case.
- Always reported: price = (own − supervised curve) / (supervised line − supervised curve) and loss against its own line, both energies; isometry; wrong names on the way.
- As in E36: price up to 10 % = the correct answers hardly matter, above 20 % = they matter.

**References (supervised curve / line, E25):** weekdays w1 0.35 / 1.15 · months w1 0.64 / 1.33.

**Caveats:** the list of names and the group "model's own answer" are given; the supervised ruler favours the correct groups; one seed, one layer, one model; wording 2 stays difficult (E36). Months w0 isn't run: own and correct groups agree for 99 % (rule of E36). Own groups depend on the model answering mostly right (90 % here).

## Run
`sbatch --time=02:15:00 run.sbatch weekdays 1` · `sbatch run.sbatch months 1` (1 GPU each; 36 min on an A100, 1 h 09 min on an A6000, so 1 h can be too short)

## Results
**Months w1 (job 144341, 2026-12-19): works**, both criteria met.

| Lower = better | Curve, own groups | Its line | Supervised curve / line (E25) |
|---|---|---|---|
| Energy | 0.90 | 1.53 (p = 1e-12) | 0.64 / 1.33 |
| Stricter energy | 2.65 | 14.76 (p = 1e-12) | 3.73 / 14.52 |
| Paths with right start and target | 100 % | 100 % | – |
| Isometry (higher = better) | 0.94 | 0.73 | – |

No path passes a wrong name. Price 37 % of the supervised gap, so above 20 % = the correct answers matter (by the rule above). The advantage over the own line is 0.64, against 0.68 for supervised (7 % smaller). After E44 the price must be read with care: the ruler favours the correct groups.

**Weekdays w1, first try.** Job 144340 hit the 1-hour limit at line path 20 of 21: it ran on pascal-node14 (RTX A6000), about 3 times slower per path than the A100 of the months run. The curve had energy 0.52 (stricter 0.82); the line is missing, so there is no verdict. Partial output kept in `artifacts/weekdays_w1_timeout_144340`. Restarted on 2026-12-19 as job 144713, same settings, limit 2 h 15 min.

**Weekdays w1 (job 144713, 2026-12-19, 1 h 09 min): works**, both criteria met. The curve reproduces the stopped run (0.52).

| Lower = better | Curve, own groups | Its line | Supervised curve / line (E25) |
|---|---|---|---|
| Energy | 0.52 | 1.20 (p = 6e-7) | 0.35 / 1.15 |
| Stricter energy | 0.82 | 3.53 (p = 4e-10) | 0.43 / 3.31 |
| Paths with right start and target (21 name pairs) | 100 % | 100 % | – |
| Isometry (higher = better) | 0.99 | 0.91 | – |

Price 21 % (just above the 20 % limit; the uncertainty was not calculated). The advantage over the own line is 0.68, against 0.80 for supervised (15 % smaller).

**Verdict by the rule above: both cases work.** In all three cases we steered on wordings 0 and 1 (weekdays w0 from E36, weekdays w1 and months w1 here), the own-groups curve has lower energy than its own line. Months w0 was not steered. One seed, layer and model.

## Corrections after the review (2026-12-21: approved with corrections)
- **Which paths:** the energies use 50 paths. For weekdays only 21 of them run between two days; the other 29 run between in-between points, where "right name" is not defined. The 100 % covers the 21 name pairs (months: all 50 are name pairs). On the 21 name pairs alone the weekday effect is smaller (0.53 against 0.86, p = 0.007; E46).
- **Neighbours:** for weekdays the curve is slightly worse than the line on all 7 neighbour pairs (e.g. Monday → Tuesday) and better on the 14 others. The supervised curve (E25) shows the same.
- **Price on the stricter energy** (was missing, although promised): weekdays 13 % (open by the rule), months −10 %. The negative value doesn't mean that own groups are better: three supervised paths between months exactly 6 apart have very high scores.
- **Ruler:** scored with the correct ruler here. **E46 (2026-12-21, not reviewed): with both rulers and on name pairs only, the curve still beats its line in both cases** (weekdays p = 0.007 and 7e-4). Same ruler as E25: byte-identical for months, built the same way but not byte-identical for weekdays (other GPU type).
- No path passes a wrong name (weekdays, too).
- The swap itself was checked: no correct answers in the construction of the curve. They remain in the ruler and the scores.
