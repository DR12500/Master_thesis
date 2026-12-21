# E46 · Own groups on wording 1 with both rulers, real name pairs only (goal card D, thread D025)
*Plan and criteria written on 2026-12-21, before the run. Follows from the review of E42 to E44. CPU only, saved outputs of E25, E26, E30, E36, E43.*

**Question:** does the own-groups curve beat its own line on wording 1 with **both** rulers (rule of E44), and does this hold when only paths between two real names count?

**Why:** E43 was scored with the correct ruler only. Its weekday test used 50 paths, but only 21 run between two names; the other 29 run between in-between points. The Reviewer estimated by hand that the effect is smaller on the 21 (p about 0.005) and that the curve loses between neighbouring days.

**Method:** `rescore.py` from E44, with the two wording 1 cases added. New: every test also on the name pairs alone, split into neighbours (Monday → Tuesday) and others.

## Criteria (fixed before the run)
- **Sanity:** the rebuilt correct ruler reproduces the saved scores (largest difference < 0.01), otherwise stop. For the three E44 cases the old numbers must come out again.
- **Own groups win for sure in a case** = curve lower than the own line, normal energy, name pairs only, paired t-test p < 0.01, with **both** rulers.
- Only with one ruler, or 0.01 ≤ p: "not for sure".
- Neighbours and others are reported, not used for the decision. Stricter energy: reported.

**Known before:** the E43 results and the Reviewer's estimate, so the correct-ruler half is not a blind test. The pairs share names, so p-values are a rough guide.

Run: `sbatch run.sbatch` → `results.json`

## Results (job 144916, 2026-12-21; reviewed 2026-12-22, corrections included)
Sanity passed in all 5 cases (largest difference 0.003); the three E44 cases give the old numbers again.

**Own groups, normal energy, name pairs only** (curve / own line, lower = better):

| Case | Pairs | Correct ruler | Own ruler | Verdict by the rule |
|---|---|---|---|---|
| weekdays w1 | 21 | 0.53 / 0.86 (p = 0.007) | 0.39 / 0.79 (p = 7e-4) | **for sure**, but close to the limit with the correct ruler |
| months w1 | 50 | 0.90 / 1.53 (p = 1e-12) | 0.76 / 1.35 (p = 3e-13) | **for sure** |
| weekdays w0 | 21 | 0.61 / 1.16 (p = 8e-4) | 0.30 / 0.92 (p = 3e-5) | **for sure** |
| weekdays w2 | 21 | 0.33 / 0.33 (p = 0.99) | 0.11 / 0.25 (p = 3e-4) | not for sure |
| months w2 | 50 | 0.61 / 0.55 (p = 0.14) | 0.25 / 0.33 (p = 4e-12) | not for sure |

**Neighbours:** on weekdays w0 and w1 the own-groups curve is worse than the line between neighbouring days (0 of 7 or 1 of 7 pairs better, both rulers); the supervised curve too. On months w1 there is no clear difference between neighbours on the normal energy; on the stricter energy (correct ruler) the curve is worse there (own groups 1.20 / 1.06, p = 0.005; supervised 1.09 / 0.94, p = 4e-4). The advantage of the curve comes from names further apart.

**Correction to E44:** there, the method that shares its groups with the ruler always had the lower mean. Not on wording 1 (50 paths, normal energy):

| Case | Correct ruler, own / supervised | Own ruler, own / supervised |
|---|---|---|
| weekdays w1 | 0.54 / 0.35 (p = 1e-9) | 0.39 / 0.30 (p = 1e-6) |
| months w1 | 0.90 / 0.64 (p = 6e-9) | 0.76 / 0.76 (p = 0.82) |

So on weekdays w1 the supervised curve is better with **both** rulers (normal energy; on the stricter energy with the own ruler it is not clear, p = 0.025). "The energy cannot rank the two" holds for the three E44 cases, not in general.

**Limits:** both runs are scored with the rulers of the supervised run, so weekdays w1 differs slightly from the E43 README (0.54 instead of 0.52, price 23 % instead of 21 %). The pairs share names, so p-values are a rough guide. One seed, layer and model.

## How to read this (from the review, 2026-12-22)
- **"For sure" is only the name of our rule**, not a statement for the thesis. Weekdays are weaker than it sounds: with the correct ruler the curve is lower in only 13 of 21 pairs (wordings 0 and 1), and the average comes from days further apart. The pairs are made from only 7 names, and we made ten tests without a correction. Months w1 is solid (45 of 50 pairs).
- **For own groups, the correct ruler is the hard test.** The own ruler is built from the same groups as the curve, so it helps own groups: they win on it in 5 of 5 cases. "Both rulers" is not two independent confirmations.
- **The own ruler is our own robustness check,** we know of no earlier work that uses it. It has no sanity check of its own here.
- **Own and correct groups are nearly the same where it works:** they agree for 92 % (weekdays w0), 90 % (weekdays w1) and 90 % (months w1) of the prompts. On wording 2 (67 % and 77 %) the advantage on the normal energy is gone with the correct ruler. So this shows that about 10 % different labels do little harm, not that steering works without correct answers in general.
