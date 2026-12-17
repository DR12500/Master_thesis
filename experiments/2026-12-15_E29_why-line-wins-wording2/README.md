# E29 · Why does the line get the lower energy on wording 2? (diagnostic on saved E23/E24/E26 outputs)
**Question:** does the straight line really steer better on wording 2, or is the energy low for another reason?
**Method (exploratory, no new model run):** read the saved output distributions of every steering path and check
1. probability on day/month names along the path (the rest is "other");
2. does the path end on the target, i.e. is the target the most likely name at the end (share of pairs)? how likely is it?
3. how many names between start and target become the most likely one on the way;
4. how distinct the natural outputs are (mean Hellinger distance between the class averages), and the energy of **not steering**: the average natural output held for all 50 steps, distance to the nearest class average.
Number 4 is an approximation: the real energy uses the nearest point on the fitted curve, not the nearest class average.

Files: `analyze.py` → `results.json` (job 143021), `order.py` → `results_order.json` (143022), `pos.py` (curve position of each class, log). All CPU, < 1 min.

## Results (2026-12-15)
| | weekdays w0 | **weekdays w2** | months w0 | **months w2** | months w2 + prefix |
|---|---|---|---|---|---|
| Energy curve / line (E23, E24, E26) | 0.32 / 1.40 | **0.92 / 0.32** | 0.33 / 1.08 | **6.40 / 0.34** | 0.39 / 1.39 |
| Right neighbours along the fitted activation curve | 7/7 | **2/6, open line** | 12/12 | **2/12** | 12/12 |
| Curve paths that pass a wrong name | 0 % | **71 %** | 0 % | **72 %** | 0 % |
| Line paths: other names on the way (mean) | 0.05 | 0.29 | 0.04 | 0.26 | 0.00 |
| Natural probability on the names | 0.74 | **0.37** | 0.69 | **0.22** | 0.86 |
| Distance between the class averages (Hellinger) | 0.64 | **0.27** | 0.73 | **0.24** | 0.77 |
| Energy of not steering (approx.) | 9.9 | **1.4** | 12.8 | **1.1** | 17.9 |
| Target is the top name at the end, curve and line | 100 % | 100 % | 100 % | 100 % | 100 % |

Weekdays rows 3–4 and 8 use the 21 centroid pairs.

Curve order on wording 2: weekdays Fri, Thu, Sat, Wed, Sun, Tue, Mon · months Dec, Feb, Oct, Apr, Jun, Aug, Jul, May, Sep, Mar, Jan, Nov.

## Reading
1. **The curve is wrong.** causalab's default takes the order from the top components of the group averages. On wording 2 the circle is not there (E22 found it in other components). For weekdays no circle was detected at all, so the pipeline fitted an open line.
2. **The line's low energy means little.** On wording 2 the natural outputs are so alike that even not steering costs only 1.1–1.4 (wording 0: 10–13).
3. The line still jumps from start to target without passing the names in between, as on wording 0.

## Caveats
- That the wrong order **causes** the high curve energy is likely, not proven. Paths without a wrong name also favour the line (weekdays 0.48 vs. 0.19, 6 pairs; months 5.65 vs. 0.33, 14 pairs).
- The prefix (E24) repairs the order and the outputs at once, so it does not separate the two.
- "Not steering" uses the nearest class average, not the fitted curve: an approximation.
- **Decisive test:** wording 2 again with the correct order given from the labels (`intrinsic_mode=parameter`), 2 GPU jobs.

## Correction (2026-12-17)
Reading 1 is wrong for **weekdays**: on wording 2 the days are in the right order (7/7) in the top two directions. causalab's circle check rejects them because the oval is too flat (E36, and the E23 log), and the pipeline then uses only the first direction. For **months** it stays as written: the order in the top two directions is wrong (2/12).
