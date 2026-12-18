#!/bin/bash
#SBATCH --job-name=e36_precheck
#SBATCH --partition=volta
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E36_group-by-model-answer/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E36_group-by-model-answer/%x_%j.err
# CPU only: imports, patches and composes the configs (--cfg job); loads no model.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E36_group-by-model-answer
cd /home/dominik.rittner/Master_thesis/causalab
for a in "weekdays 0" "months 2"; do
  echo "=== $a"
  .venv/bin/python -u $E/run_own_groups.py $a /tmp/e36_unused --cfg job | grep -E "^[a-z_]+:|_name_|^\[E36\]|intrinsic_mode"
done
