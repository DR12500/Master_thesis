#!/bin/bash
#SBATCH --job-name=e32_scan
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E32_layer-scan/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E32_layer-scan/logs/%x_%j.err
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "node: $SLURMD_NODENAME  start: $(date)"
EXTRA=""
source /home/dominik.rittner/Master_thesis/experiments/2026-12-17_E32_layer-scan/scans.sh
echo "end: $(date)"
