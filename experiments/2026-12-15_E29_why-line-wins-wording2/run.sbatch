#!/bin/bash
#SBATCH --job-name=e29_diag
#SBATCH --partition=volta
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-15_E29_why-line-wins-wording2/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-15_E29_why-line-wins-wording2/logs/%x_%j.err
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /home/dominik.rittner/Master_thesis/experiments/2026-12-15_E29_why-line-wins-wording2; /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u analyze.py
