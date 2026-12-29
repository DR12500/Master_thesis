#!/bin/bash
#SBATCH --job-name=e55_followup2
#SBATCH --partition=volta
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-29_E55_one-recipe-for-shapes/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-29_E55_one-recipe-for-shapes/logs/%x_%j.err
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cp /home/dominik.rittner/Master_thesis/experiments/2026-12-29_E55_one-recipe-for-shapes/README.md /home/dominik.rittner/Master_thesis/experiments/2026-12-29_E55_one-recipe-for-shapes/logs/README_at_start_$SLURM_JOB_ID.md
cd /home/dominik.rittner/Master_thesis/experiments/2026-12-29_E55_one-recipe-for-shapes; /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u followup2.py
