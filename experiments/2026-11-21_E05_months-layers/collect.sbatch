#!/bin/bash
#SBATCH --job-name=e05_collect
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E05_months-layers/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E05_months-layers/logs/%x_%j.err
# GPU collection (D007_1_2). E02's identical collection used 17.7 GB RAM, 1.5 min.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-21_E05_months-layers
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
set -e
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u collect.py
echo "end: $(date)"
