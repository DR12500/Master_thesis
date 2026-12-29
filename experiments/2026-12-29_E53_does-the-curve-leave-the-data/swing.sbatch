#!/bin/bash
#SBATCH --job-name=e53_swing
#SBATCH --partition=volta
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-29_E53_does-the-curve-leave-the-data/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-29_E53_does-the-curve-leave-the-data/logs/%x_%j.err
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cp /home/dominik.rittner/Master_thesis/experiments/2026-12-29_E53_does-the-curve-leave-the-data/README.md /home/dominik.rittner/Master_thesis/experiments/2026-12-29_E53_does-the-curve-leave-the-data/logs/README_at_start_$SLURM_JOB_ID.md
cd /home/dominik.rittner/Master_thesis/experiments/2026-12-29_E53_does-the-curve-leave-the-data; /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u swing.py
