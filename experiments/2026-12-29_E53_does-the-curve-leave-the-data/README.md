# E53 · Does the curve leave the data when it loses? (thread D027, extends B24)
**Question:** in the runs where the line wins, does the curve swing far away from the real inner states, so that we steer through places where the model never is?

**Example:** on months, wording D (E52), September and March sit almost on the same spot of the curve, although their averages are different points. The curve must get from one to the other in a very short step, and it swings far out before and after. In causalab's own picture (`manifold_3d.png`) the averages lie near 0 on the third direction, but the curve goes up to about +300 and down to about −150. On wording C it stays within about ±10.

## Why
- **Where it comes from:** the Reviewer's check of E52 (2026-12-29). We had explained the losing curves mainly by a wrong order. The Reviewer found that on D even trips without a wrong month cost more than the line.
- **It could explain older open points:** the most expensive weekday trip in E48 (Thursday to Friday, neighbours on the curve, 4.25 against 0.13); the expensive trips over the big gaps in E45; and why the evenly spaced curve wins in E30.
- **What speaks against it:** in all our runs, a wrong order and uneven spacing come together. So this check can only show a pattern, not which of the two is the cause. Our own idea; no literature search yet.

## What we do (saved runs, CPU, no steering)
For each trip we take the 50 points on the curve that we steered through.
- **Swing of a trip** = the largest distance of these points from the nearest month (or day) average, divided by the size of the circle (mean distance of the averages from their centre). A value around 0.5 is normal: halfway between two neighbours. *(Corrected after the review: the winning runs have 0.6 to 0.8, the line about 0.7.)*
- **Smallest gap** = smallest distance between two neighbours along the curve, divided by the distance they would have with even spacing (1 = perfectly even).

| | Curve wins | Curve does not win |
|---|---|---|
| **Months** | E11 (w0), E25 (w1), E24 (w2 + "It will be"), E48 G, E52 C | E23 (w2), E48 B, E52 D |
| **Weekdays** | E26 (w0), E25 (w1) | E23 (w2), E48 B, E31 (w2 + "It will be") |

Also reported, without a criterion: E45 (order right, curve does not win) and E30 (order given, evenly spaced, curve wins).

## Criteria (fixed on 2026-12-29, before this calculation)
*Known before: the pictures of C and D, the smallest gaps of the months runs (from the review), and all energies.*
1. **Months:** the mean swing in each of the three losing runs is more than twice the largest mean swing of the five winning runs.
2. **Trip by trip:** within each of the three losing months runs, trips with a larger swing cost more (Spearman at least 0.5, p < 0.01).
3. **Weekdays:** as 1, for the three losing runs against the two winning ones.
4. **Not only the order:** of the trips in the three losing months runs that pass *no* wrong month, more than half cost more than the line.

**1 and 2 hold:** we say "likely part of the reason", not "the reason". **1 fails:** the swing is a special feature of D, and we say so. **Next test, if they hold:** a steering run on D that changes only the spacing (order kept wrong, months evenly spaced), and one with the right order and even spacing. That needs GPU runs, so we first talk about this result.

## Run
`sbatch swing.sbatch` (CPU)

## Results (2026-12-29, job 146759; picture 146761; reviewed 2026-12-29: holds with limits, wording corrected below)
**Short answer:** on months, yes. In the three losing runs the curve swings 16 to 24 times as far away from the averages as in any winning run. On weekdays this is only clear on wording B.

![Months: the curve on wording C stays close to the questions, on wording D it swings far away](curve_leaves_the_data.png)

| Run | Smallest gap (1 = even) | Swing, mean over trips | Energy curve / line |
|---|---|---|---|
| **Months, curve wins:** w0 · w1 · w2 + "It will be" · G · C | 0.28 · 0.59 · 0.55 · 0.57 · 0.58 | 0.82 · 0.67 · 0.71 · 0.61 · 0.66 | 0.37 / 1.08 · 0.64 / 1.33 · 0.39 / 1.39 · 0.16 / 1.22 · 0.30 / 1.44 |
| **Months, line wins:** w2 · B · D | 0.009 · 0.020 · 0.019 | **19.5 · 12.9 · 16.7** | 6.40 / 0.34 · 2.58 / 0.67 · 4.85 / 1.47 |
| **Weekdays, curve wins:** w0 · w1 | 0.73 · 0.88 | 0.65 · 0.59 | 0.32 / 0.92 · 0.35 / 0.76 |
| **Weekdays, line wins:** w2 · B · w2 + "It will be" | 0.32 · 0.06 · 0.37 | 1.06 · **4.39** · 1.12 | 0.75 / 0.22 · 1.71 / 0.48 · 1.29 / 0.75 |
| *Extra:* weekdays w2 with looser check (E45) | 0.30 | 0.99 | 0.34 / 0.21 |
| *Extra:* w2 with even spacing and given order (E30): weekdays · months | 1 · 1 | 0.61 · 0.69 | 0.09 / 0.21 · 0.30 / 0.33 |

*Weekdays: only the 21 trips between two days.*

| Criterion | Result | Met? |
|---|---|---|
| 1. Months: swing more than twice the largest of the winning runs | 23.7×, 15.7×, 20.3× | **yes** |
| 2. Within each losing months run, larger swing = higher cost | Spearman 0.91, 0.91, 0.61 (all p < 1e-5) | **yes** |
| 3. Weekdays: as 1 | w2 1.6×, B 6.8×, w2 + "It will be" 1.7× | **no** (only B) |
| 4. Trips without a wrong month: more than half above the line | 22 of 27 (w2 10 of 11, B 9 of 10, D only 3 of 6) | **yes** |

- **By the rule fixed before: the swing is likely part of the reason why the curve loses on months. Not "the reason".**
- **Example, D:** six trips pass no wrong month. On three the curve swings little (0.5 to 0.7) and costs about the same as the line (1.05 / 1.11, 1.66 / 1.68, 1.69 / 1.76). On the other three it swings far (4.8, 4.8, 13.1) and costs much more (5.16 / 1.79, 6.20 / 0.51, 3.55 / 1.81).
- **Seen afterwards, no criterion:** in the three losing months runs, all 137 trips with a swing above 1.31 (the largest in any winning months run) cost more than the line; of the other 13 trips, 6 do.
- **An open point from E48 fits:** weekdays B, Thursday to Friday. They are neighbours on the curve, but it swings 2.7 circle sizes away in between, and the trip costs 4.25 against 0.13.
- **Real questions, not only averages:** on D the curve goes up to 326 units away from the nearest of the 84 questions, on C 13. The questions themselves lie up to 19 units from their nearest average.

### What this does not show
- **Order or spacing?** In our months runs with causalab's defaults, months almost on the same spot and a wrong order come together. E30 fixed both at once. E54 separates them for wording D.
- **Weekdays:** on w2 and w2 + "It will be" the curve swings only a bit more than normal and still loses. Spacing probably matters there, too: with the right order, the curve lost with uneven spacing (E45) and won with even spacing (E30, which also rescales the directions).
- In the winning months runs, a larger swing does not mean a higher cost (Spearman −0.85 to 0.16). In the weekday runs on wording 2 it does, even at small swings (0.91, 0.82 and 0.94; largest swing 1.2 to 1.4).
- Criterion 1 was a weak test: the smallest gaps were known before, and points almost on the same spot can be expected to make such a curve swing.
- Not included: other steering runs, for example E33, E41, E43 and E49.
- The 50 trips share 12 months, so p looks stronger than it is. One model, one layer, one seed.

### Correction during the work
The first calculation (job 146757) multiplied the averages by their standard deviation, although causalab saves them unscaled in its default mode. Fixed before anything was reported (job 146759). The swings changed (months D 15.9 → 16.7), the four verdicts did not.

### Next test: done as E54
On D, with its own ruler, change only the curve: (a) wrong order, even spacing; (b) right order, even spacing. If (a) already wins, the spacing was the problem. If only (b) wins, it was the order.
