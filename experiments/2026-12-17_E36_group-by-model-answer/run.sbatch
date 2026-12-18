#!/bin/bash
#SBATCH --job-name=e36_own
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E36_group-by-model-answer/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E36_group-by-model-answer/%x_%j.err
# Usage: sbatch run.sbatch <weekdays|months> <0|2>
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
D=$1; W=$2; E=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E36_group-by-model-answer
MODE=""; [ "$W" = 2 ] && MODE="activation_manifold.intrinsic_mode=parameter output_manifold.intrinsic_mode=parameter"
echo "node: $SLURMD_NODENAME  start: $(date)  $D wording $W mode: $MODE"
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u $E/run_own_groups.py "$D" "$W" "$E/artifacts/${D}_w$W" $MODE
echo "end: $(date)"
