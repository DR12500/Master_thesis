#!/bin/bash
#SBATCH --job-name=e38_selftest
#SBATCH --partition=volta
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E38_steer-along-free-curve/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E38_steer-along-free-curve/%x_%j.err
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E38_steer-along-free-curve
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u $E/run_free_curve.py selftest
.venv/bin/python -u $E/run_free_curve.py run /tmp/e38_unused --cfg job | grep -E "_name_|^\[E38\]|intrinsic_mode|standardize"
