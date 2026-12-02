#!/bin/bash
#SBATCH --job-name=e21_analyze
#SBATCH --partition=pascal
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-23_E21_corrected-loop-test/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-23_E21_corrected-loop-test/logs/%x_%j.err
# D007_2_4 (a+b): 161 models + 200 Gaussian clouds per phrasing. E20 ng200 (21 models x 201 clouds + 200 clouds): 10 min, 1.7 GB on 8 cores; here fewer fits.
# running it on the login node twice coincided with OOM kills there.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-23_E21_corrected-loop-test
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
set -e
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u analyze.py
echo "end: $(date)"
