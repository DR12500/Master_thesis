#!/bin/bash
#SBATCH --job-name=e08_collect
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E08_circle-r2-vs-random-model/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E08_circle-r2-vs-random-model/logs/%x_%j.err
# GPU collection (D007_1_1). E02 (1 trained + 1 random model) used 17.7 GB RAM, 1.5 min; here 1 + 5 models, ~4x the prompts.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-21_E08_circle-r2-vs-random-model
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
set -e
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u collect.py
echo "end: $(date)"
