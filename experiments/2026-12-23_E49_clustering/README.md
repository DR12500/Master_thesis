# E49 · Clustering instead of the correct answers (thread D027, card C, B27)
**Question:** does a clustering algorithm find the seven days (twelve months) in the inner states at layer 28, and do its centres lie where the supervised averages lie? Does it get better with more wordings (more points)?

**Why:** suggestion of the supervisors (meeting 2026-12-23, `~/notes/Questions.md`): "unsupervised centroid: pca -> k-means, check if this results in centroids similar to the supervised. OR: first k-means, then pca". It would replace step 2 of the method, which needs the correct answers. More wordings: the user's idea (chat 2026-12-23), because 49 points are few for 7 groups.

**What speaks against it:**
- The points of one day are not one clump: the start day and the number also move them (Thursday forms two clumps).
- Different wordings form separate clumps (E02, E03). Mixed without care, k-means would find the wordings. Fix: subtract each wording's own average first (E03; the wordings can also be found without labels, E10).
- More numbers (8 to 14 days later) give more points, but the model is wrong more often there.

**Still not label-free:** the number of groups is given (we also try to find it), the names come from the model's own answers, and the wording of each question is known.

**Data:** E09 (saved states, `h29` = causalab's layer 28, last token; 4 wordings; weekdays 1 to 14 ahead, months 1 to 11). Outputs: saved runs E26, E25, E11.

**Method:** k-means with 7 (12) groups, best of 100 starts. Two orders: **PCA first** (10 directions, as in E06 and E10; also 2, 3, 5, 20, 40) and **k-means first** (all 4096 numbers, PCA only afterwards). Extra check: Ward clustering, a method without random starts.

**Scores**
- **Right group:** the groups are matched one to one with the days so that as many questions as possible fit. Share of questions in the right group. Comparison: random groups of the same size.
- **Centre distance:** distance between a group centre and the supervised average of its day, divided by the distance between two neighbouring supervised averages. 0 = same place, 1 = a whole day off.
- **Order:** neighbours right on the circle (angle in the two strongest directions of the centres).
- **What else could the groups be?** Agreement (ARI, 0 = chance, 1 = same) with the answer, the start day, the number and the wording.
- **Untrained models:** the same with 5 random models.

## Criteria (fixed on 2026-12-23, before the run)
**Good enough to steer** (then a GPU run follows): at least **80 %** of the questions of wording 0, 1 to 7 ahead, are in the right group, **and** every name appears exactly once (name = most frequent own answer of the model), **and** the order is fully right.
Why 80 %: with the model's own answers, steering worked at 90 % and more agreement and was unclear at 67 to 77 % (E36, E43, E46).
- Main cases: (1) wording 0 alone, (2) wordings 0 + 1, each wording's average subtracted; both 1 to 7 ahead. Each with PCA first (10) and k-means first. That is 4 chances per concept, which is said in the result.
- **More wordings help** = the share for the same questions of wording 0 rises by at least 10 percentage points from (1) to (2).
- Everything else is only a description.

**Expectation:** months work, weekdays don't reach 80 %. PCA first and k-means first give almost the same groups, because the strongest directions dominate the distances anyway.

## Follow-up (written on 2026-12-23 after the first results for weekdays, before this run)
**Which part of the question it answers:** does more data help if we only add wordings on which the model knows the answer? And why do the weekdays fail? If four good wordings don't help either, more wordings are not the way, and we look at the number of groups or at the outputs instead.
1. **Four good wordings:** 0, 1, and from E48 B and E (weekdays, first word right in at least 0.90) or B and G (months, 0.80 and 0.95). Each wording's average subtracted. Same limits as above (+10 percentage points; 80 % to steer).
2. **More groups than names:** k-means with 7 to 28 (12 to 36) groups. **Pure** = share of questions whose group has their answer as its most common one. It rises with the number of groups anyway, so it is compared with random groups of the same sizes.
3. **Guess to test:** one day forms two clumps, "count stays in the week" and "count passes Sunday" (seen on wording 0 on 12-22). Then groups made of day x passed or not (14 groups) must fit the k-means groups with K = 14 clearly better than the days alone: ARI at least 0.10 higher on the four good wordings. Months: passing December.

## Follow-up 2: many small groups and a vote (written on 2026-12-23 after the weekday part of follow-up 1, before this run)
**Seen in follow-up 1:** with 21 groups on four good wordings, every group holds only one day (weekdays).
**Idea (our own; no literature search yet):** make many small groups, name each one by the most frequent own answer of the model in it, and put all groups with the same name together. A single wrong answer is then outvoted by its neighbours. This is where more wordings could really help: questions from wordings the model handles well can outvote mistakes on wording 2.
**Compared with:** grouping by the model's own answers (E36, E43), which works on wordings 0 and 1 but not clearly on wording 2, where only 67 to 77 % are right.
**What speaks against it:** wording 2 may lie differently inside the model, so its points could end up in the wrong groups. And if the model is wrong because it really "thinks" the wrong day, the point lies with the wrong day, and the vote can't help.
**Method:** all nine wordings of E48 together (weekdays 441 points, months 756), each wording's average subtracted, PCA 10 and then k-means with **3 groups per name (21 and 36)**. This number comes from the weekday result above, so the months and the wordings 2, A, C, D, F, G are the real test.
**Criteria:** share of questions with the right name, vote compared with own answers, on the six wordings w2, A, C, D, F, G (average).
- **Helps** = at least 5 percentage points better, for weekdays and for months.
- **Good enough to steer on wording 2** = at least 80 % right on wording 2 and every name appears. Then a GPU run follows.
- Comparison: the same vote in random groups of the same sizes. Other numbers of groups are only a description.

## Step 2: steering with the groups (written on 2026-12-23, before the runs)
**Why:** two cases passed the limits fixed above, and those limits say that a GPU run follows.
1. **Months, wording 0, k-means** (12 groups on the wordings 0, 1, B, G; PCA first): 89 % in the right group, 12 names, order right. **Question:** does the curve through k-means averages beat its own line? This is the supervisors' suggestion, tested to the end.
2. **Months, wording 2, vote** (36 groups on nine wordings): 83 % right (own answers 77 %), 12 names. The vote failed its main criterion (average of six wordings), so this is only a single case. **Question:** is the curve better than with the model's own answers (E36: 0.61)?

**Method:** copy of E36's script. Only the groups of the curve and of the start and target points change; the ruler stays supervised. Run 1: order found by causalab. Run 2: order of the names given for curve and ruler, as in E30 and E36, so the numbers can be compared.

**Criteria**
- Run 1 **works** if the energy of the curve is lower than that of its own line (paired t-test, p < 0.01) **and** at least 90 % of the trips start and end at the right name (same rule as E43). References: supervised curve and line on wording 0 (E11).
- Run 2 **is better than own answers** if its curve has lower energy than the curve of E36 (0.61; same 50 trips, paired t-test, p < 0.01). Curve against its own line is reported, but on wording 2 even the supervised curve hardly beats the line (0.30 against 0.33, E30).

**What limits both:** the ruler uses the correct answers. Run 1 is the one case of several that passed (months: 2 orders x several sets of wordings), so it shows at best that it *can* work. On months, wording 0, the model's own answers are right in 99 % of the questions, so k-means isn't needed there; the run tests the method, not a gain.

## Check after the review (written on 2026-12-23, before this run)
**Which part of the question it answers:** two statements were not supported well enough: "the split is at Sunday" and "more wordings help months". No new idea, only a check of these two.
- **A. Is Sunday special?** Week boundary moved to every other place (weekdays 7, months 12 places), small or large number instead, and random splits of each day with the same sizes. 13 (18) groups. **Sunday (December) is special** if the real boundary fits best of all places in both ways (PCA first, k-means first) and lies above 99 % of the random splits; on the four wordings.
- **B. Do more wordings help?** PCA with 3, 5, 10, 20, 40 directions, 20 seeds. **They help** if the median rises by at least 10 points from one to four wordings in at least 4 of the 5 sizes.

`sbatch run_check_review.sbatch` (CPU)

## Run
`sbatch run.sbatch` (CPU) · follow-up: `sbatch run_more.sbatch` (CPU) · follow-up 2: `sbatch run_vote.sbatch` (CPU) · step 2: `sbatch run_steer_groups.sbatch` (CPU), then `sbatch steer.sbatch 0 months_w0_kmeans` and `sbatch steer.sbatch 2 months_w2_vote` (1 GPU each)

## Results
*(2026-12-23, jobs 145513, 145517, 145518; reviewed on 2026-12-23, corrected)*

**Short answer:** weekdays: no, k-means with 7 groups does not find the seven days, and more wordings don't change that. Months: nearly; the fixed main cases fail, but with four wordings one of the two ways passes all limits. Steering with these groups works (0.57 against 1.38 for the line).

### Main cases (share in the right group; limit 80 %, all names, order right)
| | Wording 0 | Wordings 0 + 1 | Four good wordings | Random groups |
|---|---|---|---|---|
| Weekdays, PCA first | 61 % (6 of 7 names) | 59 % (5) | 57 % (5) | 22 to 32 % |
| Weekdays, k-means first | 57 % (5) | 57 % (5) | 57 % (5) | 22 to 32 % |
| Months, PCA first | 75.0 % (10 of 12 names) | 84.5 % (11) | **89 % (12 names, order right): passes** | 18 to 27 % |
| Months, k-means first | 79.8 % (11) | 83 % (11) | 82 % (11) | 18 to 27 % |

The share is always for the questions of wording 0. Each wording's average is subtracted.

- **The two fixed main cases fail for both concepts.** Months miss a name (one group too few for one month), weekdays are far below 80 %.
- **More wordings (at least 10 points):** weekdays no. Months: the fixed test (wording 0 → 0 + 1) fails (+9.5 and +3.6 points). With four wordings one of two ways gains more than 10 points (75 → 89 %). But the number of PCA directions alone changes the result as much, see "Check after the review: results".
- **A second passing case:** months, wordings 0 + 1 mixed (nothing subtracted), k-means first: 83 %, 12 names, order right. So 2 of 68 settings scored for months pass all limits, and neither is a fixed main case.
- **PCA first or k-means first:** similar groups (agreement 0.7 to 0.95; only 0.41 and 0.59 on wording 2), no clear winner.
- **Are the centres close to the supervised averages?** Months: about 0.2 to 0.3 of a month step away. Weekdays: about 0.7 to 0.8 of a day step, so almost one day off.
- **Without subtracting the wording's average,** the groups follow the wordings when wording 2 and 3 are included (agreement with the wording 0.62 for weekdays, 0.49 for months).
- **More numbers (8 to 14 later)** make it worse for weekdays (61 → 45 % on the same questions), not for months with PCA first (75 → 77 %).
- **Number of groups:** the usual score (silhouette) suggests 13 or more groups for wording 0 and 1, not 7 (we only searched up to 16). So the number 7 must be given.
- **Clustering the outputs instead:** weekdays 94 and 92 %, months 100 and 93 % right, all names, order right. But these groups agree with the model's own answers in 98 to 99 %, so they bring almost nothing new.
- Untrained models: 11 to 16 %.

### Why the weekdays fail (follow-up 1)
- With 21 groups instead of 7, every group holds only one day (100 % pure, random groups 32 %; four wordings). The four wordings ask the same 49 questions, so a fairer number for random groups is 52 % (wording 0 alone).
- With 14 groups they fit "day x count passes Sunday or not" better than the day alone (0.68 against 0.50 with PCA first, 0.73 against 0.54 with k-means first; limit +0.10). **The guess is confirmed by the fixed rule,** and the check below shows that no other place for the split fits as well. "Day x passes Sunday" is the same as the plain sum of start day and number (1 to 13; so 13 classes, not 14), so the model may also just keep the plain sum. These data can't separate the two. Months: +0.11 / +0.11 with 18 groups, +0.08 / +0.10 with 24. Example: "two days after Monday" and "six days after Thursday" are both Wednesday, but the second one passes Sunday, and the two lie in different clumps.
- So one day is several clumps. More points don't help as long as we ask for 7 groups.

### Many small groups and a vote (follow-up 2)
Share with the right name, average of the six wordings w2, A, C, D, F, G:

| | Model's own answers | Vote (3 groups per name) | Vote in random groups |
|---|---|---|---|
| Weekdays | 63 % | 63 % | 20 % |
| Months | 73 % | 69 % | 15 % |

- **Fails:** at least 5 points better was needed. For weekdays 47 wrong answers were corrected and 69 right ones spoiled (all nine wordings; on the six in the table the two cancel out).
- **Wording 2 alone:** weekdays 67 → 69 % (not enough to steer), months 77 → 83 % with all names (passes the limit for a steering run).
- **Seen afterwards, so not proof:** the two unfinished sentences (F, G) got worse, the "Q: … A:" wordings got better. Tested on six new wordings in **E51**: it does not help there either (weekdays 41 → 40 %, months 50 → 42 %). **The vote is dropped.**

### What this does not show
- One layer, one model, two concepts. Given: the number of groups, the list of names and the wording of each question. The correct answers were also used to choose the extra wordings (B, E, G) and to decide which grouping we steer with. So it is not label-free.
- 68 settings were scored for months and 2 pass, so luck is possible.

### Step 2 (steering with k-means groups, months, wording 0; job 145525)
| | Curve | Its line | p | Right start and target |
|---|---|---|---|---|
| **k-means groups** | **0.57** | 1.38 | 3e-12 | 100 % |
| Correct answers (E11) | 0.37 | 1.08 | 5e-18 | – |

- **It works** by both fixed criteria: the curve beats its own line, and all trips start and end at the right month. Order 12 of 12, no trip passes a wrong month. Stricter energy 4.03 / 14.37. Isometry 0.84 / 0.43 (E11: 0.89 / 0.52).
- **Worse than with the correct answers** (0.57 against 0.37). 9 of the 84 questions were in another group. The ruler uses the correct answers and so favours them (E44).
- **What it does not show:** a gain. The model's own answers are right in 99 % here, so k-means isn't needed. It is one of only 2 passing settings out of 68, chosen with the correct answers.
- **Where the loss comes from (pattern, not a proven cause; found by the reviewer):** 20 of the 50 trips are clearly worse than in E11, and all of them touch May, June or July. These three groups took in 8 of the 9 misplaced questions.
- The 50 trips share 12 months, so p looks stronger than it is. The curve is below its line in 48 of 50 trips and equal in the other two.
- **Run 2 (vote, wording 2) was not started,** although its limit was passed: E51 showed afterwards that the vote does not carry over to new wordings, and its rule was "then the vote is dropped". This departs from the rule above ("then a GPU run follows").

### Check after the review: results (job 145537)
**A. The split is at Sunday (December): supported.** Agreement (ARI) of the k-means groups with "day x split", four wordings:

| | Real place | Best other place | Day alone | Small or large number | Random split (99 %) |
|---|---|---|---|---|---|
| Weekdays, PCA first / k-means first | **0.75 / 0.80** | 0.59 / 0.65 | 0.56 / 0.60 | 0.68 / 0.67 | 0.48 / 0.51 |
| Months, PCA first / k-means first | **0.91 / 0.91** | 0.86 / 0.84 | 0.80 / 0.80 | 0.68 / 0.67 | 0.78 / 0.77 |

With one wording the real place is also the best in all four cases.

**B. More wordings help: not shown.** Median share in the right group, 20 seeds, one → four wordings:

| PCA directions | 3 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| Months | 95 → 98 % | 79 → 95 % | 76 → 88 % | 84 → 87 % | 82 → 87 % |
| Weekdays | 57 → 55 % | 57 → 59 % | 61 → 57 % | 59 → 57 % | 59 → 57 % |

Months rise in all five sizes, but only 2 reach the fixed 10 points (4 were needed). Weekdays don't rise. The choice of 10 directions was a weak one for months: 3 directions give 95 % with one wording. Seen afterwards, so not proof.
