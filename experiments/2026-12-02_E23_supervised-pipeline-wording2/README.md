# E23 · causalab's supervised pipeline on wording 2 (D012, option a)

**Question:** E22 found (with labels) a learned answer circle for wording 2 ("If today is X, what day will it be in n days?") that the label-free method misses. Does the paper's full supervised pipeline (fit + steering + naturalness E_BC) work on this wording, and how do the numbers compare with wording 0 (D003 weekdays, E11 months)?

**How:** causalab's NaturalDomainConfig fills `template` from its preset and ignores a template given in the config, so `run_exp.sh` cannot change the wording. `run_wording.py` changes the preset inside the Python process only (causalab's files are untouched, commit `1b6f43a`) and then calls causalab's runner exactly like `run_exp.sh` does inline. It runs as our own Slurm job (`run.sbatch`, ampere, 1 GPU, 48 GB, 2 h), so it still never runs on the login node.

| Domain | Runner (unchanged) | Template | Job |
|---|---|---|---|
| weekdays | `runners/weekdays/weekdays_8b_pipeline` | `Q: If today is {entity}, what day will it be in {number} days?\nA:` | 135665 → 135680 → 135684 |
| months | `runners/months/months_8b_pipeline` | `Q: If it is {entity} now, what month will it be in {number} months?\nA:` | 135666 → 135681 → 135685 |

Outputs: `artifacts/<domain>/` (large files stay local; small `.json`/`.yaml` are kept, see `../REPRODUCE.md`).

## Results

Jobs 135684 (weekdays, 1 h 48 min, 19.0 GB) and 135685 (months, 40 min, 18.9 GB), both COMPLETED (after two failed starts, see D012: the wrapper first imported causalab's runner instead of running it as `__main__`).

| | Weekdays w0 (D003) | **Weekdays w2** | Months w0 (E11) | **Months w2** |
|---|---|---|---|---|
| Baseline accuracy (top-1 token = correct value) | 0.92 | **0.59** (29/49) | 0.99 | **0.08** (7/84, chance) |
| Top-1 token is a day/month at all | – | 42/49 | – | **7/84** (70× " It") |
| E_BC along the curve (mean ± SE, 50 pairs) | 0.33 ± 0.02 | **0.92 ± 0.09** | 0.37 ± 0.01 | **6.40 ± 1.19** (median 1.29) |
| E_BC straight line | 1.40* | **0.32 ± 0.03** | 1.08 ± 0.05 | **0.34 ± 0.01** |
| Paired t-test | curve better | **line better** (t = 7.4, p = 1e-9) | curve better | **line better** (t = 5.1, p = 6e-6) |
| Isometry r, curve / line | 0.99 / 0.89 | **0.53 / 0.23** | 0.89 / 0.52 | **0.07 / 0.01** |
| Pullback R², optimised / line | 0.72 / 0.42 | **0.44 / 0.43** (no difference, p = 0.81) | 0.72 / 0.32 (E17) | not run (shipped months config) |

\* weekdays runner adds 29 extra non-centroid pairs (D003); E23 weekdays used the same runner, so the comparison is like for like.

**Reading:**
- On wording 2 the paper's result **reverses**: steering along the labelled curve is less natural than the straight line, for both concepts; isometry and pullback lose their advantage.
- **Main cause (months, clearly):** the pipeline reads only the model's **first output token**. With this wording Llama starts its answer with " It" (" It will be …") in 70 of 84 prompts, so the "behaviour manifold" is built on outputs that are mostly not months. E02's accuracy of 0.56 for this wording counted the best *month* token, not the top token. So months w2 tests the pipeline's first-token assumption, not the concept geometry.
- **Weekdays** is less extreme (42/49 first tokens are days, accuracy 0.59), but the curve still loses (0.92 vs. 0.32), isometry is weak (0.53) and the pullback no longer prefers the curve. E22 showed the answer circle exists in the activations (10 % of the variance), so the labelled circle is there but weak, and steering along it does not produce natural answers.
- **Caveat:** a lower straight-line E_BC here does not mean linear steering "works": E_BC measures distance from the model's own (mostly non-answer) output distribution, which is easy to stay close to when the outputs are mostly " It"/" If".
