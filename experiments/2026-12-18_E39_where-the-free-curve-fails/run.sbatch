#!/bin/bash
#SBATCH --job-name=e39_where
#SBATCH --partition=volta
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E39_where-the-free-curve-fails/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E39_where-the-free-curve-fails/%x_%j.err
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u /home/dominik.rittner/Master_thesis/experiments/2026-12-18_E39_where-the-free-curve-fails/where.py
