#!/bin/bash
#SBATCH --job-name=e40_variant
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E40_free-curve-names-or-smoothing/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E40_free-curve-names-or-smoothing/%x_%j.err
# Usage: sbatch run.sbatch A_less_smoothing|B_other_names   (E38 took 33 min, 18.5 GB)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
export E40_VARIANT=$1
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E40_free-curve-names-or-smoothing
echo "node: $SLURMD_NODENAME  start: $(date)  variant: $E40_VARIANT"
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u $E/run_variant.py run $E/artifacts/$E40_VARIANT
echo "end: $(date)"
