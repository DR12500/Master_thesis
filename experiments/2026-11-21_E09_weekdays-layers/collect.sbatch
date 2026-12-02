#!/bin/bash
#SBATCH --job-name=e09_collect
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E09_weekdays-layers/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E09_weekdays-layers/logs/%x_%j.err
# GPU collection (D007_1_2, D007_1_3). E08 (1 + 5 models, 1936 prompts, 1 layer) used 17.9 GB RAM, 1.5 min; here 920 prompts x 17 layers.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-21_E09_weekdays-layers
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
set -e
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u collect.py
echo "end: $(date)"
