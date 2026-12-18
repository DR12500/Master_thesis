#!/bin/bash
#SBATCH --job-name=e32_precheck
#SBATCH --partition=volta
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E32_layer-scan/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E32_layer-scan/logs/%x_%j.err
# CPU only: composes the eight configs (--cfg job), loads no model.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "node: $SLURMD_NODENAME  start: $(date)"
EXTRA="--cfg job"
source /home/dominik.rittner/Master_thesis/experiments/2026-12-17_E32_layer-scan/scans.sh
echo "end: $(date)"
