#!/bin/bash
#SBATCH --job-name=e10_analyze
#SBATCH --partition=pascal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E10_early-layer-phrasing-groups/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E10_early-layer-phrasing-groups/logs/%x_%j.err
# CPU-only analysis (D007_1_3). E08 analysis: 0.58 GB, 2 min. Runs on a compute node, never on the login node:
# running it on the login node twice coincided with OOM kills there.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-21_E10_early-layer-phrasing-groups
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
set -e
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u analyze.py
echo "end: $(date)"
