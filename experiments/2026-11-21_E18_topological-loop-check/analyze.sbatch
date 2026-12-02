#!/bin/bash
#SBATCH --job-name=e18_analyze
#SBATCH --partition=pascal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E18_topological-loop-check/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E18_topological-loop-check/logs/%x_%j.err
# CPU-only analysis (D007_2_4 a); 4 worker processes x 1 thread. E16 (same synthetic data, same number of fits): 1.4 GB, 2.7 min.
# running it on the login node twice coincided with OOM kills there.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-21_E18_topological-loop-check
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
set -e
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u analyze.py
echo "end: $(date)"
