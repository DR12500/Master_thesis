# E42 · Does the free curve also work on other cases? (goal card D, thread D025)
*Plan and criteria written on 2026-12-18, before the runs. Decided by Claude (handbook §C8.0).*

**Question:** E40 steered along a curve drawn without correct answers and beat the line (months, wording 1: 0.97 / 1.53). That was the third round on the same case. Does the same method work elsewhere, or was it luck?

**Method:** exactly E40 run A, **no setting changed**: closed curve through the single points (kappa = 5, 20 steps), names from the model's own answers, last step with kappa = 30. Layer 28, last token. The ruler stays supervised.
**New cases:** weekdays wording 0, weekdays wording 1, months wording 0.

**What the method is told:** the shape is closed, the list of names, the settings. No correct answers.

## Criteria (fixed before the runs)
- A case **works** if the energy of the curve is lower than that of its own line (paired t-test, p < 0.01).
- **All 3 work:** the method carries over to wordings 0 and 1. **1 or 2:** it depends on the case. **0:** E40 was probably luck.
- If the self-test already shows two names at the same place, the case counts as failed and gets no GPU run.
- **Added after the review of E40 and after the first self-test output (job 144319), still before any GPU run of E42:**
  - "Same place" also means: the start/target points of two names snap to the same point of the curve (causalab takes the nearest of the K points). In E40 this happened with March and April and went unnoticed. By this rule E40 itself would have failed.
  - "Works" also needs the right start **and** target name in at least 90 % of the paths (lines and supervised curve in E39: 100 %). The energy alone does not see a wrong name.
- Always reported: price = (free curve − supervised curve) / (supervised line − supervised curve), loss against its own line (both for both energies), isometry, merged names, paths that run the long way round.

**References (supervised curve / line):** weekdays w0 0.32 / 1.40 (E26) · weekdays w1 0.35 / 1.15 (E25) · months w0 0.37 / 1.08 (E11).

**Caveats, known before:** kappa = 5 and 30 were set on months (7 prompts per name; weekdays also have 7). E37: for weekdays the curve missed the distance limit (0.56 and 0.54, limit 0.50), months w0 was right only at kappa = 5. Wording 2 is left out: the order already fails there (E37). One seed, one layer, one model.

## Run
`sbatch selftest.sbatch` (CPU; months w1 must reproduce E40's self-test: size 0.90, distance 0.34) · `sbatch run.sbatch <weekdays|months> <0|1>` (1 GPU each, about 35 min)

## Results (self-tests, jobs 144330 and 144335, CPU, 2026-12-18): no GPU run
| Case | Names in the right order | Merged names | Distance to the true averages (0 = exact, 1 = as far as the centre) | Verdict |
|---|---|---|---|---|
| months w1 (E40, for comparison) | 12/12 | 1 (March = April) | 0.33 | would fail this rule too |
| months w0 | 12/12 | 1 (June on May's point, July on June's) | 0.39 | **fails** |
| weekdays w0 | 7/7 | 1 (Friday on Saturday's point; Thursday on Friday's) | 0.84 | **fails** |
| weekdays w1 | 7/7 | 2 (Thursday on Wednesday's point, Friday on Saturday's) | 0.88 | **fails** |

**0 of 3 cases pass the later rule, so no GPU run was started.** In all four cases, including E40, the order is right but at least two names share a point. Whether the energy result of E40 repeats elsewhere was not tested, so "0 = luck" cannot be concluded. The months w1 check reproduces E40 (size 0.90, distance 0.34).
- **What works everywhere:** the order of the names along the curve.
- **What doesn't:** the exact place of each name. For weekdays, the points lie almost as far from the true averages as the centre does.
- **Openly:** the rule about merged names was added after the review of E40 and after the first self-test output (job 144319: right order, 10/12 nearest averages for months w0), but before merged names were measured in E42. With the original check alone (gap between places), all three cases would have gone to the GPU. So their energy is **not known**.
- **Not shown:** that no free curve can work. Only this recipe (kappa 5, then 30) was tested.
- The first two weekday tests crashed because the script expected the wrong number of directions (64, then 49; right: 48).

*Reviewed 2026-12-21 (approved with corrections): measurements right, wording above corrected. In each of the 3 new cases, 2 names sit on a wrong point.*
