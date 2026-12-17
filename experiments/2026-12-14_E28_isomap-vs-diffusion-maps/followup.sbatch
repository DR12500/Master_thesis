#!/bin/bash
#SBATCH --job-name=e28_follow
#SBATCH --partition=volta
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-14_E28_isomap-vs-diffusion-maps/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-14_E28_isomap-vs-diffusion-maps/logs/%x_%j.err
# 4 worker processes, 1 thread each = 4 cores
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /home/dominik.rittner/Master_thesis/experiments/2026-12-14_E28_isomap-vs-diffusion-maps; T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u followup.py
