# E51 · Does the vote correct wrong answers on new wordings? (thread D027, card C, B27)
**Question:** many small groups from many wordings, each named by the majority of the model's own answers: is the name right more often than the model's own answer, on wordings we have not looked at yet?

**Why:** user's idea (chat 2026-12-23): more wordings give more points. E49 follow-up 2 failed by its fixed criteria (six test wordings: weekdays 0.63 → 0.63, months 0.73 → 0.69). Afterwards we saw a pattern: the two unfinished sentences (F, G; they don't end with "A:") got worse, the four "Q: … A:" wordings got better, most clearly with 6 groups per name (weekdays 0.64 → 0.83, months 0.72 → 0.79). **This pattern was found after the fact**, so it needs a test on new wordings.

**Where the idea comes from:** see "Earlier work" below.

**What speaks against it:** the new wordings may lie differently inside the model. If the model really "thinks" the wrong day, the point lies with that day and the vote can't help.

**Method**
- **New wordings (six, all "Q: … A:"),** weekday version: N1 "If today is Monday, what will the day be in two days?" · N2 "Suppose today is Monday. Which day will it be two days from now?" · N3 "It is Monday today. What day will it be after two days?" · N4 "Two days from Monday, what day is it?" (number written in small letters) · N5 "A shop opens on Monday and closes two days later. On which day does it close?" · N6 "Tom leaves on Monday and comes back two days later. On which day does he come back?" Months: the same with months.
- **Helpers:** the seven "Q: … A:" wordings from E48 (w0, w2, A, B, C, D, E).
- 1 to 7 ahead, inner state `h29`, each wording's average subtracted, PCA 10, k-means with **6 groups per name (42 and 72)**, best of 100 starts. All of this is fixed now.

## Criteria (fixed on 2026-12-23, before the run)
Main number: share of questions with the right name, average over the six **new** wordings.
- **The vote helps** = at least 5 percentage points better than the model's own answers. Weekdays and months are judged separately.
- **More wordings are the reason** = the vote with all wordings is at least 5 points better than the vote within each new wording alone (same number of points per group).
- **Control:** votes in random groups of the same sizes must be clearly worse than the own answers.
- **Too easy:** if the own answers are right in more than 0.95 on average, the test can't show anything.
- If it doesn't help, the vote is dropped.

**Expectation:** it helps for weekdays; for months I'm not sure.

## Run
`sbatch collect.sbatch` (1 GPU, limit 20 min), then `sbatch run.sbatch` (CPU)

## Earlier work
Two web searches (2026-12-23), only titles and summaries read: no paper found that names clusters of inner states by the model's own majority answer. Related, not checked in detail: CLUE (arXiv 2510.01591) clusters inner states but uses correct answers as examples; CCS (arXiv 2212.03827) finds truth directions without labels. The Literature agent should check this before we claim anything about it.

## Results (2026-12-23, jobs 145522 and 145523; reviewed on 2026-12-23, corrected)
| Share right, average of the six new wordings | Own answers | Vote | Vote in random groups | Corrected / spoiled |
|---|---|---|---|---|
| Weekdays | 41 % | 40 % | 17 % | 24 / 26 |
| Months | 50 % | 42 % | 14 % | 27 / 69 |

- **The vote does not help** (at least 5 points better was needed). By the fixed rule it is **dropped**. The pattern seen in E49 did not carry over to new wordings.
- **My comparison "each wording alone" was badly designed:** with the same number of points per group there are only 3 (weekdays) or 6 (months) groups for 7 or 12 names, so it had to lose. "More wordings are the reason" = True in `results.json` therefore means nothing.
- **Useful side result:** on some new wordings the first word is never the right name, but the name in the written text mostly is (N3: weekdays 0 and 88 %, months 0 and 96 %). That is the case for E50.
- The new wordings are harder than the old ones (own answers 41 and 50 % right). But the vote also fails on the two the model handles best (N1, N2). The model may really have the wrong day in mind there, and then no vote can help. Not tested.
