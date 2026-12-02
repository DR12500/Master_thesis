#!/bin/bash
#SBATCH --job-name=e20_analyze
#SBATCH --partition=pascal
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-23_E20_two-null-loop-test/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-23_E20_two-null-loop-test/logs/%x_%j.err
# CPU-only analysis (D007_2_4 a); 4 worker processes x 1 thread. E18 (similar size): 1.7 GB, 2.5 min; here ~10x more ripser fits on Llama only.
# running it on the login node twice coincided with OOM kills there.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-23_E20_two-null-loop-test
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
set -e
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u analyze.py
echo "end: $(date)"
