#!/bin/bash
#SBATCH --job-name=e52_full
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-28_E52_read-before-the-month/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-28_E52_read-before-the-month/logs/%x_%j.err
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
echo "node: $SLURMD_NODENAME  start: $(date)  $1"
cp /home/dominik.rittner/Master_thesis/experiments/2026-12-28_E52_read-before-the-month/README.md /home/dominik.rittner/Master_thesis/experiments/2026-12-28_E52_read-before-the-month/logs/README_at_start_$SLURM_JOB_ID.md
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u /home/dominik.rittner/Master_thesis/experiments/2026-12-28_E52_read-before-the-month/run_wording.py "$1" "/home/dominik.rittner/Master_thesis/experiments/2026-12-28_E52_read-before-the-month/artifacts/months_$1"
echo "end: $(date)"
