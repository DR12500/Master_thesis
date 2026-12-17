#!/bin/bash
#SBATCH --job-name=e37_curve
#SBATCH --partition=volta
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E37_curve-without-groups/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E37_curve-without-groups/%x_%j.err
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u /home/dominik.rittner/Master_thesis/experiments/2026-12-17_E37_curve-without-groups/curve.py
