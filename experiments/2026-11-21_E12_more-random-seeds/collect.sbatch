#!/bin/bash
#SBATCH --job-name=e12_collect
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E12_more-random-seeds/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E12_more-random-seeds/logs/%x_%j.err
# GPU collection (D007_2_2, D007_2_3): 15 random-init models. E09 (trained + 5 random, same prompts and layers): 18.4 GB RAM, 2 min.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-21_E12_more-random-seeds
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
set -e
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u collect.py
echo "end: $(date)"
