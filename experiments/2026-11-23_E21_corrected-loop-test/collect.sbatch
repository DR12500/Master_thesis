#!/bin/bash
#SBATCH --job-name=e21_collect
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-23_E21_corrected-loop-test/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-23_E21_corrected-loop-test/logs/%x_%j.err
# GPU collection (D007_2_4): 140 random-init models, h29 only. E12: 15 models (17 layers) in 76 s, so ~12 min expected; 32 GB cap as E12.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-23_E21_corrected-loop-test
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
set -e
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u collect.py
echo "end: $(date)"
