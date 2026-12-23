# E50 · Let the model write until the day or month appears (thread D027, card A, B26)
**Question:** if we read the model right before it writes the name, instead of at the ":", do the points form the circle in the right order also on wording 2?

**Why:** suggestion of the supervisors (meeting 2026-12-23, `~/notes/Questions.md`): let the model generate until a weekday or month appears. E48 showed why this is promising: on several wordings the first word is almost never the right name, but the name in the text is right (months N3 in E51: 0 % and 96 %). Reading only the names at the first word (E47) did not help.

**Example:** "Q: If it is January now, what month will it be in two months?\nA:" → the model writes " It will be March". Before: we read after "A:". Now: after "It will be", so the next word is the month.

**What speaks against it**
- E31 did this with a fixed text ("It will be") for weekdays, wording 2: the model was right in 88 %, but no circle, wrong order, and the line won. For months (E24) it worked.
- The text before the name differs between questions ("It will be", "The answer is", nothing). Each text may form its own clump, like the wordings do.
- For weekdays, wording 2, the model mostly starts with the name directly (42 of 49), so little changes there.

## Step 1: reading only (short GPU job)
Prompts: all wordings of E48 and E51, 1 to 7 ahead. Greedy writing, up to 20 tokens. We take the inner state `h29` (causalab's layer 28) and the probabilities at the last token before the first name.

**Criteria (fixed on 2026-12-23, before the run).** A wording is **ready to steer** if
1. the first name in the text is right in at least 80 %,
2. on average at least 70 % of the probability is on the names at that place (limit from E31),
3. causalab's check sees a circle, and
4. the order of the averages (correct answers) is fully right in the plane that causalab uses.

**Then:** if wording 2 is ready for a concept, the full supervised run follows (step 2). If not, we say which of the four points fails. Everything else is a description: the same four numbers at the ":" (from E48 and E51), and the averages by the model's own written name.

**Expectation:** months ready, weekdays not (order).

## Run
`sbatch run.sbatch` (1 GPU, limit 25 min)

## Results step 1 (2026-12-23, job 145526; reviewed on 2026-12-23, corrected)
**Wording 2 is not ready to steer, for either concept. By the fixed rule there is no full run on it.**

| Wording 2 | Name in the text right (≥ 80 %) | Probability on names (≥ 70 %) | Circle check (< 0.45) | Order | Ready? |
|---|---|---|---|---|---|
| Weekdays | 71 % ✗ | 44 % ✗ | 0.54 ✗ | 7 of 7 ✓ | no |
| Months | 98 % ✓ | 82 % ✓ | 0.50 ✗ | 9 of 12 ✗ | no |

- **Weekdays:** the model mostly starts with the day anyway (40 of 49), so waiting changes little. It is simply wrong more often on this wording.
- **Months:** waiting repairs the *answers* (first word right 7 %, name in the text right 98 %), and the order gets much better (1 → 9 of 12 neighbours right), but it is not complete. The circle check fails narrowly (0.50, limit 0.45); this number moves a lot with small changes.
- **Ready are:** weekdays wording 0; months C, G and N3. Months wording 0 misses the 70 % limit by one point although the curve wins there (E11), so "not ready" does not mean that steering fails.
- **Best case, months, wording C** ("It is January now. What month will it be in two months?"; the start is from the supervisors, the ending is ours): the first word is never the right month, but the model writes " It will be" and then the right month in all 84 questions. Circle yes (0.14), order 12 of 12. N3 behaves the same way (96 % right).

**A guess (tested below, not supported):** on wording 2 the texts before the month differ (69 x " It will be", 6 x " In one month it will be", 6 x nothing, …), and that may break the circle. For it: with the fixed text "It will be" for all questions, the curve won on wording 2 (E24), and C and N3 have the same text everywhere. Against it as the only reason: on wording D all 84 answers start with " It is", and the order is still wrong (1 of 12).

**Known weakness:** we take the first name, also when the model only repeats the question ("If today is Friday …"): 2 of 49 questions on weekdays B, 2 of 84 on months, wording 2.

**What this does not show:** nothing was steered here, so we don't know the energies on C and N3. One model, one layer. 30 cases were looked at, so single good ones can be luck.

**Next (proposal):** the full method on months, wording C, with the text " It will be".

## Check after the review (written on 2026-12-23, before this run)
**Question:** is it the different texts before the name that break the order on months, wording 2? We keep only the 69 questions with the text " It will be". **Supported** if circle and order (12 of 12) are then right, and this happens in less than 5 % of the cases when we leave out 15 random questions instead. Known problem: 12 of the 15 questions left out are exactly the "one month" questions, so the number could also be the reason. `sbatch run_same_text.sbatch` (CPU)

**Result (job 145539): not supported.** With the 69 " It will be" questions the circle check passes (0.13), but the order stays at 9 of 12. So the different texts are not the (only) reason for the wrong order.

**Seen on the way, not proof:** for weekdays, on the four wordings where the model writes a text before the day (C, D, N5, N6), circle and order are right (7 of 7) if we keep only the questions with the same text. When we leave out random questions instead, this happens in 0 to 4 % of the cases. But the questions left out on C and D are mostly "one day" and "two days", so the number can be the reason. On N3 every answer starts with " It will be", and there is still no circle (0.67).
