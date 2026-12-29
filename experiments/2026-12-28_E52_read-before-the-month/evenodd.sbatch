#!/bin/bash
#SBATCH --job-name=e52_evenodd
#SBATCH --partition=volta
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-28_E52_read-before-the-month/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-28_E52_read-before-the-month/logs/%x_%j.err
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /home/dominik.rittner/Master_thesis/experiments/2026-12-28_E52_read-before-the-month; /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u evenodd.py
