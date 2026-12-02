# E15 · Is the mid-layer loop the start value's circle? (D007_2_3)

- `analyze.py` / `analyze.sbatch`: CPU job 128061 (1 min 53 s, 0.97 GB). E09 data (trained model, 17 layers). Per concept × phrasing × layer: best loop's θ and the Isomap angle;
  order along them of the start value (entity) and of the answer (result) → `results.json`.

Results: the guess is NOT supported.
- Layers 14–20 (where the loop test already passes for phrasings 0/1): the start values are not in order along the loop or the Isomap angle.
  Mostly 2–4 of 7 / 1–7 of 12, near chance (≈ 2.3 for random order); single exceptions (months t1, Isomap: 10/12 at h14, 7/12 at h16–18).
- The answers line up only from h22–26 on (Isomap), as in E05/E09. The loop's own circle coordinate orders the weekday answers poorly (1–4/7 at
  h24–32 although Isomap gives 7/7), as already seen in E07.
→ The mid-layer loop is learned (beats 20 untrained models) but ordered neither by start value nor by answer; what it encodes is open.
