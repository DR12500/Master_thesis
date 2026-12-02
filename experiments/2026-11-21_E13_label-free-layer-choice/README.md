# E13 · Label-free layer choice: does the loop persist across layers? (D007_2_3)

- `analyze.py` / `analyze.sbatch`: CPU job 128057 (2 min, 3.0 GB; after E12's GPU job 128055). Data: E09 + E12 (trained + 20 random models, 17 layers).
  Per concept × phrasing × layer: loop test with 20 random models; persistence of the loop coordinate to the next layer (phase-locking value).
  Rules R1 (test passes from here to the last layer) and R2 (R1 + persistence ≥ 0.7), scored against the layer where the answer order appears.

Results: neither rule works.
- Persistence (PLV to the next layer) is high almost everywhere (mostly 0.7–1.0), also on early layers without any circle: consecutive layers share the
  residual stream, so any loop carries over. It doesn't discriminate.
- R1 picks layer 14 (weekdays t0, t1) and 16 (months t0), while the answer order appears at 24 / 26 / 24; months t1: R1 = none (the test fails at h28, h32).
- The test passes from layer ~14 on for phrasings 0/1, about 8–10 layers before the answers are ordered along the loop → a learned loop exists in the
  middle layers that is not (yet) the answer circle. Hypothesis to test: it orders the START day/month (the input), not the answer.
