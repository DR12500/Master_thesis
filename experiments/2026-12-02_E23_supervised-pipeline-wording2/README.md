# E23 · causalab's supervised pipeline on wording 2 (D012, option a)

**Question:** E22 found (with labels) a learned answer circle for wording 2 ("If today is X, what day will it be in n days?") that the label-free method misses. Does the paper's full supervised pipeline (fit + steering + naturalness E_BC) work on this wording, and how do the numbers compare with wording 0 (D003 weekdays, E11 months)?

**How:** causalab's NaturalDomainConfig fills `template` from its preset and ignores a template given in the config, so `run_exp.sh` cannot change the wording. `run_wording.py` changes the preset inside the Python process only (causalab's files are untouched, commit `1b6f43a`) and then calls causalab's runner exactly like `run_exp.sh` does inline. It runs as our own Slurm job (`run.sbatch`, ampere, 1 GPU, 48 GB, 2 h), so it still never runs on the login node.

| Domain | Runner (unchanged) | Template | Job |
|---|---|---|---|
| weekdays | `runners/weekdays/weekdays_8b_pipeline` | `Q: If today is {entity}, what day will it be in {number} days?\nA:` | 135665 |
| months | `runners/months/months_8b_pipeline` | `Q: If it is {entity} now, what month will it be in {number} months?\nA:` | 135666 |

Outputs: `artifacts/<domain>/` (large files stay local; small `.json`/`.yaml` are kept, see `../REPRODUCE.md`).

## Results

(pending)
