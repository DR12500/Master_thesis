#!/bin/bash
#SBATCH --job-name=e40_selftest
#SBATCH --partition=volta
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E40_free-curve-names-or-smoothing/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E40_free-curve-names-or-smoothing/%x_%j.err
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E40_free-curve-names-or-smoothing
cd /home/dominik.rittner/Master_thesis/causalab
for v in E38 A_less_smoothing B_other_names; do
  E40_VARIANT=$v .venv/bin/python -u $E/run_variant.py selftest > $E/selftest_$v.txt 2>&1 &
done
wait
for v in E38 A_less_smoothing B_other_names; do echo "=== $v"; grep -v "^\['/" $E/selftest_$v.txt; done
