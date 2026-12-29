#!/bin/bash
#SBATCH --job-name=e54_run
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-29_E54_order-or-spacing/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-29_E54_order-or-spacing/logs/%x_%j.err
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
echo "node: $SLURMD_NODENAME  start: $(date)  run $1"
cp /home/dominik.rittner/Master_thesis/experiments/2026-12-29_E54_order-or-spacing/README.md /home/dominik.rittner/Master_thesis/experiments/2026-12-29_E54_order-or-spacing/logs/README_at_start_$SLURM_JOB_ID.md
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u /home/dominik.rittner/Master_thesis/experiments/2026-12-29_E54_order-or-spacing/run_curve.py "$1" "/home/dominik.rittner/Master_thesis/experiments/2026-12-29_E54_order-or-spacing/artifacts/$1"
echo "end: $(date)"
