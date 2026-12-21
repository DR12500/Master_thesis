#!/bin/bash
#SBATCH --job-name=e44_ruler
#SBATCH --partition=volta
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-19_E44_own-answer-ruler/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-19_E44_own-answer-ruler/%x_%j.err
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u /home/dominik.rittner/Master_thesis/experiments/2026-12-19_E44_own-answer-ruler/rescore.py
