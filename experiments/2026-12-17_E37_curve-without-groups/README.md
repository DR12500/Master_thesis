# E37 · A curve through all points, without any groups (goal card D, step 2, thread D025)
*Plan and criteria written on 2026-12-17, before the run. CPU only, saved activations (E09). Started by the user in the chat.*

**Question:** can we draw a closed curve through the single points that passes all days (months) in the right order, without knowing any answer?

**What depends on it:** if it works for a case, the last GPU job of card D steers along this curve. If not, we know which part fails (the order or the curve).

**Difference to E28:** E28 only asked for the order of the single points. Here we build the curve itself.

**Data:** trained Llama 3.1 8B, hidden state 29 (causalab layer 28), last token, 1–7 ahead, wordings 0, 1, 2. Weekdays 49, months 84 prompts each. Same input as E28: centred, PCA to 10 dimensions.

**Method (no answers used):**
1. Starting order of the points: angle from PCA, or from diffusion maps (k = 10), as in E28.
2. Closed principal curve: smooth all points along this order (circular kernel, width fixed at kappa = 5), move each point to its nearest place on the curve, repeat 20 times.
3. What the method is told: **that the shape is closed**, and the settings above. Nothing else. kappa = 2.5 and 10 are reported as a sensitivity check, never picked by their score.

**Scores (correct answers only here):**
- **Walk:** walk once along the curve and note the nearest group average at each place. Right = every day exactly once and in the right order.
- **Distance:** mean distance from the group averages to the curve, divided by their mean distance to the centre. 0 = the curve passes through them, 1 = no better than a single point in the middle.
- **R** as in E28 (agreement of the single points' places with their answers; 1 = best).

**Controls:** the same method on 5 untrained models; the same curve method started from the **correct** order (upper limit).

**"Works" (fixed):** walk right, distance <= 0.5, and none of the 5 untrained models also has a right walk.

**Caveats:** one layer; months: averages of untrained models are partly in order by construction (E35), therefore the untrained control counts; no steering here.

Run: `sbatch run.sbatch` → `results.json`

## Results (job 143943, 2026-12-17)
| Case | Walk right? | Distance (limit 0.5) | R | Untrained with a right walk | Works? | Right walk at kappa 2.5 / 10 |
|---|---|---|---|---|---|---|
| weekdays w0 | yes, 7/7 | 0.56 | 0.74 | 0 of 5 | **no, distance just missed** | yes / no |
| weekdays w1 | yes, 7/7 | 0.54 | 0.74 | 0 of 5 | **no, distance just missed** | yes / no |
| weekdays w2 | no, 6 of 7 visited | 0.72 | 0.45 | 0 of 5 | no | no / no |
| months w0 | yes, 12/12 | 0.49 | 0.98 | 0 of 5 | **yes** | no / no |
| months w1 | yes, 12/12 | 0.44 | 0.97 | 0 of 5 | **yes** | yes / no |
| months w2 | no, 7 of 12 visited | 0.66 | 0.35 | 0 of 5 | no | no / no |

PCA and diffusion maps as the start give the same result in every case.

**Reading**
- Wordings 0 and 1: a closed curve through the single points passes all days and months in the right order, without any answer.
- **The smoothing width matters a lot:** kappa = 10 fails everywhere; months w0 works only at kappa = 5. A label-free way to choose it is missing.
- Even when started from the correct order (upper limit), the smoothed curve has a distance of 0.49–0.57 for months. So the 0.5 limit is strict for months; smoothing pulls the curve inwards. For weekdays the limit would be 0.15–0.17, but after the 20 steps even the correct start gives 0.35–0.59, so the steps themselves pull the curve away.
- Wording 2 fails, as with own groups (E36).

**Not shown:** steering along this curve. One layer, one model, months not a clean test set.
