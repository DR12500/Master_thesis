# E48 · Other wordings close to wording 2 (thread D027, card B, B28)
**Question:** is there a wording close to wording 2 where the model starts its answer with the day or month, and does the curve win there? Which part of wording 2 causes the trouble?

**Why:** suggestion of the supervisors (meeting 2026-12-23, `~/notes/Questions.md`): a relative wording ("If today is Monday") might get the relative answer "It will be". Their alternatives: "Today is Monday..." and leaving the end open ("If today is Monday, in two days is").

**What speaks against it:** for weekdays, 42 of 49 answers on wording 2 already start with a day (E23), and with "It will be" in the prompt the curve still doesn't win (E31). So another wording may repair the first word and still not the curve.

## Step 1 · Only asking, no steering
Two parts of the question are varied separately, so that we can see which one matters:

| | "what day **will it be** in two days?" | "what day **is it** in two days?" | "what day is two days **later**?" |
|---|---|---|---|
| **"If today is Monday,"** | wording 2 | A | B |
| **"Today is Monday."** | C (supervisors) | D | E |

Plus two unfinished sentences without "Q:" and "A:": F "If today is Monday, in two days is" (supervisors), G "If today is Monday, in two days it will be". Wording 0 as comparison. Months: the same with "it is January now" (as in our wording 2 for months).
1 to 7 ahead, so 49 and 84 questions per wording.

Measured: first word is a name · first word is right · probability on the names · right if only the names are compared · the first 12 words the model writes · inner states at `h29` (= causalab's layer 28; also for E49, more wordings).

## Criteria (fixed on 2026-12-23, before the run)
- **A wording works for step 1** if, for weekdays **and** months, the first word is a name in at least 90 % and right in at least 80 % of the questions.
- **Which one goes to step 2:** the one with the highest average share of right first words. It is chosen before any energy is computed. If two are within 2 percentage points: the one that shares more words with wording 2.
- **No wording works:** step 2 is not run, and that is the result. If one works only for weekdays or only for months, step 2 runs for that concept only.
- **Which part matters:** compare the two rows and the three columns of the table (average share of right first words). A difference of at least 10 percentage points counts.
- **Check:** wording 0 and wording 2 must give the known values (first word right: weekdays 0.92 to 0.94 and 0.59, months 0.99 to 1.00 and 0.08).

**Expectation:** "will it be" causes the "It" for months. Step 1 finds a wording that works for months. For weekdays I'm not sure.

## Step 2 · The full method on the chosen wording
All five steps with causalab's default settings, as in E25 (weekdays + months). **The curve wins** = lower energy than the line, paired t-test p < 0.01. Order of the names along the curve is reported too.

## Run
`sbatch collect.sbatch` (step 1; 1 GPU, limit 20 min) · `sbatch run.sbatch weekdays B` · `sbatch run.sbatch months G` · `sbatch run.sbatch months B` (step 2; 1 GPU each)

## Results step 1 (job 145511, 2026-12-23)
Share of questions (1 to 7 ahead; weekdays n = 49, months n = 84). "In the text" = the first name within 12 words is the right one.

| | Wording (weekday version) | Weekdays: first word is a name / right | in the text | Months: first word is a name / right | in the text |
|---|---|---|---|---|---|
| w0 | What day is two days after Monday? | 1.00 / 0.92 | 0.92 | 1.00 / 0.99 | 0.99 |
| w2 | If today is Monday, what day will it be in two days? | 0.80 / 0.55 | 0.73 | 0.07 / 0.07 | 0.98 |
| A | If today is Monday, what day is it in two days? | 0.63 / 0.57 | 0.80 | 0.32 / 0.32 | 0.96 |
| **B** | **If today is Monday, what day is two days later?** | **0.96 / 0.92** | 0.92 | 0.89 / 0.80 | 0.87 |
| C | Today is Monday. What day will it be in two days? | 0.33 / 0.29 | 0.92 | 0.00 / 0.00 | 1.00 |
| D | Today is Monday. What day is it in two days? | 0.29 / 0.27 | 0.84 | 0.00 / 0.00 | 0.99 |
| E | Today is Monday. What day is two days later? | 1.00 / 0.90 | 0.90 | 0.58 / 0.56 | 0.95 |
| F | If today is Monday, in two days is | 0.82 / 0.47 | 0.57 | 0.17 / 0.17 | 0.25 |
| **G** | If today is Monday, in two days it will be | 1.00 / 0.61 | 0.61 | **0.96 / 0.95** | 0.95 |

- **Check:** wording 0 as known (0.92, 0.99). Wording 2 is slightly off the known values: 27 instead of 29 of 49, and 6 instead of 7 of 84 right. We don't know why (other batches are one possible reason).
- **By the criteria:** no wording works for both concepts. Weekdays: **B** (0.92; E has 0.90). Months: **G** (0.95). B misses both limits for months by one question each (75 of 84 first words are a month, 76 needed; 67 of 84 are right, 68 needed).
- **Which part matters: the end of the question.** Average share of right first words: "will it be" 0.42, "is it" 0.42, "later" 0.91 for weekdays; 0.04, 0.16, 0.68 for months. The start matters, too: "If ..." is better than "Today is ..." (0.68 / 0.48 and 0.40 / 0.19).
- **The supervisors' two examples:** the start "Today is Monday" does not help with "What day will it be ...?" or "is it" (these endings are ours), but with "What day is two days later?" it passes both weekday limits (E: 1.00 / 0.90). "Today is Monday. What day will it be ...?" makes the model start with "It" more often (33 of 49, 84 of 84). "..., in two days is" is not better than wording 2 for weekdays, and for months the model talks about summer and Christmas.
- **Guess, not tested:** a question with "it" gets an answer with "It". The wordings with "later" differ in more than this one word.
- **The model mostly knows the answer, it just says it later:** on wording C, the first name in the text is right in 0.92 (weekdays) and 1.00 (months), but the best name at the first position only in 0.51 and 0.45. So letting the model write (E50) reads the answer better than comparing only the names at the first word (E47).

**Step 2:** full method for weekdays on B and for months on G (by the criteria). In addition months on B, **exploratory**, because it misses the limit by one question and allows a comparison of the same wording on both concepts. No pullback (not a criterion).

## Results step 2 (2026-12-23, jobs 145515, 145516, 145519; order: 145538; reviewed on 2026-12-23, corrected)
Mean energy, lower = better. Months: 50 trips. Weekdays: all 50 trips (21 of them run between two days; those alone: 1.71 / 0.48, p = 1e-4).

| | Model right | Curve | Line | p | Order along the curve | Curve wins? |
|---|---|---|---|---|---|---|
| **Months G** "If it is January now, in two months it will be" | 95 % | **0.16** | 1.22 | 3e-18 | 12 of 12 | **yes** |
| **Weekdays B** "If today is Monday, what day is two days later?" | 90 % | 1.54 | **0.70** | 7e-7 | 2 of 6, no circle | **no, the line is lower** |
| Months B (exploratory) "If it is January now, what month is two months later?" | 80 % | 2.58 | **0.67** | 5e-14 | 2 of 12 | no, the line is lower |

The stricter energy says the same in all three cases (3.48 / 8.41, 8.84 / 2.49, 10.05 / 4.84).

- **A right first word is not enough.** On weekdays B the model is right in 90 % of the questions, almost as often as on wording 0, and the line still wins.
- **What goes wrong on weekdays B:** causalab sees no circle and uses only the strongest direction. The curve then visits Friday, Thursday, Saturday, Wednesday, Sunday, Tuesday, Monday. This looks like a circle pressed flat: days from both sides alternate. 15 of the 21 trips between two days show a wrong day (same rule as in E29 and E47). **Order and count are the same as on wording 2 (E29, E47), so this is the known failure, not a new one.** In the first two directions the days are in the right order (7 of 7, E50), but the oval is too flat for the check (about 0.65, limit 0.45).
- **Months B** has a circle, but the months are in the wrong order on it (2 of 12). 40 of 50 trips show a wrong month. The order is almost the same as on wording 2 (only June and August swapped).
- **Months G** is close in content to wording 2, and the curve wins clearly.
- In these three runs the curve wins exactly where circle and order are right. That fits the earlier runs, but it is no proof of the cause. On weekdays, wording 2, the curve did not win with the right order from a looser circle check (E45), but it did win with the order given, evenly spaced and rescaled (E30). So order alone is not shown to be enough; spacing or scale may matter.
- **The order does not explain all of the energy:** the most expensive weekday trip goes from Thursday to Friday, neighbours on the curve (4.25 against 0.13). The 6 trips without a wrong day average about 1.47 / 0.46 (derived by the reviewer from the order).
- **Isometry** favours the curve in all three runs (0.73 / 0.60, 0.44 / 0.11, 0.17 / 0.02), unlike the energy.
- **Compare curve and line only within a row:** each wording has its own ruler. The trips share 7 or 12 names, so the p-values look stronger than they are. B on weekdays and G on months differ in concept and wording, so this doesn't show that weekdays are harder.

**What this does not show:** whether the curve would win on weekdays B with a loosened circle check (as in E45). Not tested. One model, one layer, one seed.
