#!/bin/bash
#SBATCH --job-name=e41_limit
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E41_circle-check-limit/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E41_circle-check-limit/%x_%j.err
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E41_circle-check-limit
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u $E/run_limit.py $E/artifacts/L26_limit075/weekdays
echo "end: $(date)"
