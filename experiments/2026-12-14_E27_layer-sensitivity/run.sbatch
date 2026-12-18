#!/bin/bash
#SBATCH --job-name=e27_layer
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-14_E27_layer-sensitivity/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-14_E27_layer-sensitivity/logs/%x_%j.err
# Usage: sbatch run.sbatch <layer>   (E26 weekdays took ~1 h 50 min, 18 GB RSS)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
L=$1
X=/home/dominik.rittner/Master_thesis/experiments
echo "node: $SLURMD_NODENAME  start: $(date)  layer=$L"
cd /home/dominik.rittner/Master_thesis/causalab
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
$T .venv/bin/python -u $X/2026-12-09_E26_step-swappable-pipeline/run_pipeline.py \
  weekdays runners/weekdays/weekdays_8b_pipeline $X/2026-12-14_E27_layer-sensitivity/artifacts/L$L \
  "locate.layers=[$L]" "subspace.layers=[$L]" "activation_manifold.layers=[$L]"
echo "end: $(date)"
