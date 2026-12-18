#!/bin/bash
#SBATCH --job-name=e33_layer
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E33_layers-18-26-steering/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E33_layers-18-26-steering/logs/%x_%j.err
# Usage: sbatch run.sbatch L26_order|L18
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
R=$1
case "$R" in
  L26_order) L=26; MODE="activation_manifold.intrinsic_mode=parameter output_manifold.intrinsic_mode=parameter" ;;
  L18) L=18; MODE="" ;;
  *) echo "unknown run: $R"; exit 1 ;;
esac
X=/home/dominik.rittner/Master_thesis/experiments
echo "node: $SLURMD_NODENAME  start: $(date)  run=$R layer=$L mode=$MODE"
cd /home/dominik.rittner/Master_thesis/causalab
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
$T .venv/bin/python -u $X/2026-12-09_E26_step-swappable-pipeline/run_pipeline.py \
  weekdays runners/weekdays/weekdays_8b_pipeline $X/2026-12-17_E33_layers-18-26-steering/artifacts/$R \
  "locate.layers=[$L]" "subspace.layers=[$L]" "activation_manifold.layers=[$L]" $MODE
echo "end: $(date)"
