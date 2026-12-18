#!/bin/bash
#SBATCH --job-name=e38_free
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E38_steer-along-free-curve/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E38_steer-along-free-curve/%x_%j.err
# Months, wording 1. E25 months took 33 min.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E38_steer-along-free-curve
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u $E/run_free_curve.py run $E/artifacts/months_w1
echo "end: $(date)"
