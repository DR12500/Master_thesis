#!/bin/bash
#SBATCH --job-name=e50_text
#SBATCH --partition=volta
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-23_E50_let-it-write/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-23_E50_let-it-write/logs/%x_%j.err
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /home/dominik.rittner/Master_thesis/experiments/2026-12-23_E50_let-it-write; /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u same_text.py
