#!/bin/bash
#SBATCH --job-name=e49_steer
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-23_E49_clustering/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-23_E49_clustering/logs/%x_%j.err
# Usage: sbatch steer.sbatch <0|2> <groups key>
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
W=$1; KEY=$2; E=/home/dominik.rittner/Master_thesis/experiments/2026-12-23_E49_clustering
MODE=""; [ "$W" = 2 ] && MODE="activation_manifold.intrinsic_mode=parameter output_manifold.intrinsic_mode=parameter"
echo "node: $SLURMD_NODENAME  start: $(date)  $KEY mode: $MODE"
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u $E/run_groups.py months "$W" "$E/artifacts/$KEY" "$KEY" $MODE
.venv/bin/python -u $E/check_names.py months "$E/artifacts/$KEY"
echo "end: $(date)"
