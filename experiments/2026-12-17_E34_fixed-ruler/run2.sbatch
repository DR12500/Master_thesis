#!/bin/bash
#SBATCH --job-name=e34_timing
#SBATCH --partition=volta
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E34_fixed-ruler/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E34_fixed-ruler/%x_%j.err
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source /home/dominik.rittner/Master_thesis/experiments/2026-12-17_E34_fixed-ruler/run2.sh
