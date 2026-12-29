# E55 · One recipe for different shapes: loop, line or neither? (thread D028; backlog B16, B27)
*Plan and criteria written on 2026-12-29, before any run. CPU only, saved data.*

**Question:** can one recipe, with the same settings for every concept and without the correct answers, say whether a concept forms a **loop** (weekdays, months) or a **line** (ages), and put its points in the right order?

**Why:** the goal of the thesis is a method that finds different kinds of shapes (user, chat 2026-12-29; exposé, RQ1). So far the shape was always given: causalab is told "circle" or "line", and E37 was told "closed". E28 only looked at the order. Our loop test (E21) can say "loop" or "no loop", but not "line".

**What depends on it:** if it works, the frozen recipe gets a clean test on letters (never used for a label-free method) and is a candidate for the comparison table. If it fails, we know which part fails (shape or order) and on which concept.

## Where the idea comes from
- **Line test, from a paper:** diffusion maps give new coordinates, strongest first. On a line, the second one only repeats the first (picture: a horseshoe). Meilă & Zhang 2023, Sec. 4.3. Dsilva et al. 2018 (arXiv 1505.06118, Sec. 3.1) measure this: predict the second coordinate from the first; a small error means that it is only a repetition.
- **Loop test, from causalab:** its circle check (how much the distance to the middle varies), here on the label-free coordinates instead of the averages per correct answer.
- **Small groups first:** k-means with many small groups. In E49, 21 groups on four wordings held only one day each. Grouping first and then looking for the shape is common in cell biology (review with 45 methods: Saelens et al. 2019, only the search summary read).
- **Our own part:** the combination, and choosing all settings on artificial shapes. Four web searches on 2026-12-29 (cell trajectories, elastic principal graphs, open or closed curves, shapes in language models without labels): no paper found that decides between loop and line in a language model without labels. "Nothing found" does not mean that it is new. Closest: Tiblias et al. (arXiv 2510.01025) choose between shapes, but with labels.

## What speaks against it
- One day is not one spot: the start day and the number move the points, too (E49). The recipe could honestly say "neither" for weekdays.
- 49 points and 20 groups are few for diffusion maps.
- Artificial shapes may be easier than, or just different from, the real points.
- **Not a clean test:** weekdays, months and ages were all in E28. For the order we already know there: ages 0.98, months 0.98, weekdays 0.76 (diffusion maps, single points, 1 to 7 ahead). New is the decision about the shape and that nothing is set by hand per concept.

## The recipe
1. Subtract the average, keep the strongest directions (PCA).
2. Make small groups with k-means and keep only their centres (or no groups, as a comparison).
3. Diffusion maps on the centres → two coordinates, each scaled to the same spread.
4. **Line?** Error when the second coordinate is predicted from the first (Dsilva et al., 0 = pure repetition, 1 = independent). Below limit 1 → **line**.
5. **Loop?** Otherwise: spread of the distances to the middle / their mean. Below limit 2 → **loop**. Else → **neither**.
6. Place: loop = angle, line = first coordinate. Every question gets the place of its group.

**What it is told:** which questions belong to one concept and one wording, and the three possible verdicts. Not told: answers, number of names, shape.

## Step 1: choose the settings on artificial shapes (`calibrate.py`)
- **Loops:** circle, ellipse, wavy circle. **Lines:** straight, bent, S-shaped. **Neither:** cloud, disk, sheet, ball surface, unordered clumps.
- 49, 84, 150 or 900 points; either spread evenly or in 7 to 12 clumps (loops and lines); noise in 8 other directions with 0.1 to 1 times the variance of the shape.
- Settings to choose: PCA 3, 5 or 10 directions · no groups, 15, 20 or 30 groups · neighbours 3, 5 or 10 · the two limits. Chosen by the average share right over the three classes on one half (seed A). Then frozen in `frozen.json`.
- **Passes** if on new artificial data (seed B), with noise up to 0.5, each of the three classes is right in at least **80 %**. If not: stop, the real data are not touched, and we write down why.

## Step 2: the real concepts, once, with the frozen recipe (`apply.py`)
**Main cases:** weekdays wording 0 (49 questions, 1 to 7 ahead), months wording 0 (84, 1 to 7 ahead), ages (909). Layer 28, last token.

**Criteria**
- **Shape right:** weekdays loop, months loop, ages line, and the same verdict in at least 80 % of 100 random subsets (80 % of the questions each).
- **Order right** (correct answers only here, scores and limits from E28): loop R ≥ 0.80, line |rho| ≥ 0.95.
- **The recipe works** = shape right in all three. **With order** = the order is right in all three as well. Otherwise we report which concept fails at which step. No setting is changed afterwards.
- **Learned, not built in:** the same recipe on 160 untrained models (weekdays, months; saved, E09, E12, E21). At most 5 % of them may give the verdict "loop". For ages no untrained data are saved, so this stays open.

**Only description:** the other wordings (E48), four good wordings together (each wording's average subtracted), and the best version without groups, to see if k-means helps.

**Expectation:** months loop, ages line, weekdays unclear.

## Run
`sbatch calibrate.sbatch`, then `sbatch apply.sbatch` (both CPU)

## Check after step 2: why "neither"? (written on 2026-12-29 after seeing the results of step 2, before this check)
The result of step 2 stays as it is; no setting is changed. This check uses the correct answers and only explains.
**Which part of the question it answers:** is the recipe blind because the questions with the same answer are scattered too widely, or because the averages themselves do not form a round loop (straight line)?
**What depends on it:** scatter → a better way to reduce it comes first (more questions, better directions). Averages → "round loop" is the wrong picture, and the loop test itself must change.
**Method:** every point = average of its answer + its own deviation. We swap one of the two, 100 random draws each, frozen recipe with and without groups:
- **A, perfect shape + real scatter:** averages replaced by an even circle (line for ages) of the same size; the real deviations are dealt out at random.
- **B, real averages + little scatter:** deviations made small (0.1 of the variance of the averages, the lowest level in step 1).
- **C, control:** real averages + real deviations dealt out at random. Must give "neither" like the real data; otherwise the check says nothing for that case.

**Reading (fixed):** "scatter is enough to explain it" = A gives the right shape in at most 20 of 100 draws. "The averages are enough to explain it" = B gives the right shape in at most 20 of 100. Both can be true. 21 to 79 = unclear.
Also reported: scatter / size of the averages (variance), the same number as "noise" in step 1.

`sbatch followup.sbatch` (CPU) · picture: `sbatch picture.sbatch` (CPU)

## Check 2 (written on 2026-12-29 after the review, before this check)
The Reviewer found that two of my explanations were not supported: "not the scatter" for months (test A gave the perfect circle more size than the real one has in its main plane) and "the practice shapes were too simple" (never tested). No setting is changed.
**What depends on it:** whether a second version needs practice shapes that bend through more directions.
- **A2, fairer test of the scatter:** as A, but the perfect circle (line) only gets the variance that the averages have in their two strongest directions. 100 draws.
- **D, bent practice shapes, no real data:** artificial loops and lines whose two strongest directions hold only 30 to 50 % of the variance (real: months 46 %, ages 31 %), noise 0.1 and 0.3; 84 and 900 points; 100 draws each.

**Reading (fixed, same limits as before):** right in at most 20 of 100 = this alone is enough to explain "neither"; at least 80 = this alone is not enough; in between = it plays a role, but how much is open.

`sbatch followup2.sbatch` (CPU)

## Results
*(2026-12-29, jobs 146775 to 146787; reviewed on 2026-12-29: holds with limits, explanations corrected)*

**Short answer:** no. On simple artificial shapes the recipe works, but on all three real concepts it says "neither". The order is right for months only.

### Step 1, artificial shapes: passes
Frozen settings: PCA 10 directions, 20 small groups, 5 neighbours, limits 0.55 (line) and 0.20 (loop). Share right on new shapes (seed B, 2288 cases):

| | Loop | Line | Neither |
|---|---|---|---|
| Noise up to 0.5 (this counts, limit 80 %) | 96 % | 89 % | 90 % |
| Noise 0.5 alone | 89 % | 68 % | 94 % |
| Noise 1.0 | 29 % | 2 % | 97 % |
| Without groups, noise up to 0.5 | 96 % | 95 % | 90 % |

With a lot of noise the recipe says "neither". Unordered clumps are called a line in 27 % of the cases. (A short test, job 146773, had already used a few of the seed B cases; afterwards only the speed was changed, not the settings or limits.)

### Step 2, real concepts: fails
| | Expected | Verdict | Same verdict in 100 subsets | Order: score (limit) | Neighbours right |
|---|---|---|---|---|---|
| Weekdays | loop | neither ✗ | neither 100 | 0.78 (0.80) ✗ | 7 of 7 |
| Months | loop | neither ✗ | neither 100 | 0.98 (0.80) ✓ | 12 of 12 |
| Ages | line | neither ✗ | neither 87, line 12, loop 1 | 0.71 (0.95) ✗ | – |

- **Weekday order is not stable:** the same 49 questions, saved a second time in E48, give 0.66.
- **All other wordings (E48) and four good wordings together:** "neither" in all 22 cases (two of them are wording 0 again).
- **Without the small groups:** ages = line, but only in 65 of 100 subsets (limit 80), order 0.98; weekdays and months "neither" (order 0.76 and 0.98; months miss the loop limit narrowly, 0.212 against 0.20). So the groups make the order of the ages worse and change little for the other two. One exception: four weekday wordings together, order 0.89 with groups and 0.74 without.
- **The version without groups is not specific:** it calls 53 of 160 untrained month models and 17 of 160 untrained weekday models a "line". With groups: 6 and 0. For ages there are no untrained data.
- **The loop control with untrained models says nothing:** the recipe never says "loop" for them, but not for the trained model either. "learned: true" in `results.json` has no meaning.

### Checks: why "neither"?
Share of 100 draws with the right shape, frozen recipe with groups (in brackets: without groups). A and A2 bracket the truth: in A the perfect shape gets the full size of the averages (too mild), in A2 only their size in the two strongest directions (too strict).

| | A: perfect shape, full size + real scatter | A2: smaller size + real scatter | B: real averages + little scatter | Reading |
|---|---|---|---|---|
| Weekdays | 0 (1) | 0 (0) | 94 (100) | the scatter alone is enough to explain it; the averages form a fine loop |
| Months | 100 (100) | 24 (75) | 36 (54) | scatter and the bent averages both play a role; how much is open |
| Ages | 100 (100) | 0 (0) | 5 (60) | with groups, the averages are enough to explain it; the scatter is open (A and A2 disagree) |

- Scatter / averages (variance): weekdays 1.22, months 0.32, ages 0.13; against the main plane only: 1.63, 0.71, 0.40. Step 1 was reliable up to 0.5. The kinds of scatter differ, too: in step 1 almost all of it lies outside the shape's directions, real scatter can also move points along the shape.
- Control C (real averages + real scatter) gives "neither" in at least 94 of 100 with groups, as it should. Without groups, ages give "line" in 65 of 100, like the real data.
- **The averages of months and ages are bent:** only 46 % (months) and 31 % (ages) of their variance, within the 10 PCA directions, lies in their two strongest directions (a flat circle: 100 %).

**D, bent artificial shapes** (30 to 50 % of the variance in the two strongest directions), frozen recipe:

| Right of 100 (without groups) | Noise 0.1 | Noise 0.3 | Simple shapes in step 1, noise up to 0.5 |
|---|---|---|---|
| Loop, 84 points | 39 (38) | 21 (35) | 97 % (97 %) |
| Loop, 900 points | 72 (47) | 53 (57) | 100 % (97 %) |
| Line, 84 points | 37 (55) | 20 (46) | 89 % (96 %) |
| Line, 900 points | 60 (94) | 47 (97) | 100 % (100 %) |

So bending makes the recipe much worse, except for lines with many points and no groups. By the fixed rule it is enough on its own only for lines with 84 points at noise 0.3; elsewhere it plays a role.

![What the recipe sees](what_the_recipe_sees.png)

### What this does not show
- It does not show that there is no loop or line. Our older loop test (E21) finds a loop for months wording 0, but with 132 questions (1 to 11 ahead), and never ran on these 84. For weekdays wording 0 it passed only with the looser limit. E21 asks for a hole **and** for a circle score above 160 untrained models.
- It does not show that the idea "settings from artificial shapes" fails, only that these practice shapes did not cover the real ones.
- One model, one layer, concepts we had looked at before. Letters are still untouched.

### Next (proposal)
Version 2: no small groups, a test for a hole instead of the spread of the radius (which cannot separate a noisy loop from a disk), practice shapes that bend. Known risks: the hole test let through 16 of 30 spheres in E18; the line test needs a control against untrained models; for weekdays the scatter stays.
