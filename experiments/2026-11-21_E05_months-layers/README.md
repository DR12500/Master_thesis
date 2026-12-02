# E05 · Months circle across layers (D007_1_2)

- `collect.py` / `collect.sbatch`: GPU job 128009 (2026-11-21, 1 min 28 s, 18 GB RAM, ampere): 528 months prompts (E02), trained Llama-3.1-8B,
  last-token hidden_states 2, 4, …, 32 and 29 → `data/months_layers.*` (147 MB, git-ignored). (First attempt 128006 failed: no `/usr/bin/time` on the GPU node.)
- `analyze.py` / `analyze.sbatch`: CPU job 128010 (21.5 min, 1.06 GB, 4 cores). Per layer × template: Isomap (k=10) order of the 12 months, spread, top H1 bar with the E04 nulls.
- Outputs: `results.json`, `figure.png`.

Order of the 12 months (of 12) / spread (0 = tight), per template:

| hidden_states | t0 (causalab's) | t1 | t2 | t3 |
|---|---|---|---|---|
| 2–18 | ≤ 6, 0.73–0.95 | ≤ 5 | ≤ 6 | ≤ 5 |
| 20 | 4, 0.55 | 7, 0.69 | 1 | 2 |
| 22 | 5, 0.41 | **12, 0.09** | 5, 0.48 | 5 |
| 24 | **12, 0.12** | **12, 0.09** | 4, 0.46 | 6 |
| 26 / 28 / 29 | **12, 0.10–0.11** | **12, 0.10–0.12** | 2–4 | 6–7 |
| 30 | 10, 0.12 | 12, 0.12 | 0 | 9 |
| 32 | 12, 0.12 | 12, 0.15 | 4 | 4 |

The circle appears abruptly between layers 20 and 24 and stays to the last layer; templates 2/3 never form it.
Loop p-values (E04 nulls) are in `results.json` but not reliable as a test (see D007_1_1 / E04, E07).
