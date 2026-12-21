#!/bin/bash
#SBATCH --job-name=e42_selftest
#SBATCH --partition=volta
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E42_free-curve-other-cases/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E42_free-curve-other-cases/%x_%j.err
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E42_free-curve-other-cases
cd /home/dominik.rittner/Master_thesis/causalab
P=.venv/bin/python
if [ $# -gt 0 ]; then CASES=("$@"); else CASES=("months 1" "weekdays 0" "weekdays 1" "months 0"); fi
for c in "${CASES[@]}"; do
  echo "=== $c"
  $P -u $E/run_case.py selftest $c 2>&1 | grep -v "^\['/"
done
[ $# -gt 0 ] && exit 0  # configs were checked in job 144330
for c in "weekdays 0" "weekdays 1" "months 0"; do
  echo "=== config $c"
  $P -u $E/run_case.py run $c /tmp/e42_unused --cfg job 2>&1 | grep -E "^\[E42\]|intrinsic_mode|^pullback|Error|error"
done
