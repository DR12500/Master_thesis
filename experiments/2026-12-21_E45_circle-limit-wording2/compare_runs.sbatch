#!/bin/bash
#SBATCH --job-name=e45_compare
#SBATCH --partition=volta
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-21_E45_circle-limit-wording2/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-21_E45_circle-limit-wording2/%x_%j.err
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u /home/dominik.rittner/Master_thesis/experiments/2026-12-21_E45_circle-limit-wording2/compare_runs.py
