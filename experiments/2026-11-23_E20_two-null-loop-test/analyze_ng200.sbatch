#!/bin/bash
#SBATCH --job-name=e20_ng200
#SBATCH --partition=pascal
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-23_E20_two-null-loop-test/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-23_E20_two-null-loop-test/logs/%x_%j.err
# D007_2_4 (b): HOLE with 200 Gaussian clouds; 8 workers x 1 thread. 20 clouds took 3 min, 1.7 GB on 4 cores; ~10x the fits here.
# running it on the login node twice coincided with OOM kills there.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NG=200
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-23_E20_two-null-loop-test
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
set -e
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u analyze.py
echo "end: $(date)"
