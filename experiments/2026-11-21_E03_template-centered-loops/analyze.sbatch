#!/bin/bash
#SBATCH --job-name=e03_analyze
#SBATCH --partition=pascal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E03_template-centered-loops/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E03_template-centered-loops/logs/%x_%j.err
# CPU-only analysis (D007). Runs on a compute node, never on the login node:
# running it on the login node twice coincided with OOM kills there.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-21_E03_template-centered-loops
/usr/bin/time -v /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u analyze.py
echo "end: $(date)"
