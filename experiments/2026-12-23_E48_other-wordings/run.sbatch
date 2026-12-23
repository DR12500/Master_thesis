#!/bin/bash
#SBATCH --job-name=e48_full
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-23_E48_other-wordings/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-23_E48_other-wordings/logs/%x_%j.err
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
echo "node: $SLURMD_NODENAME  start: $(date)  $1 $2"
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u /home/dominik.rittner/Master_thesis/experiments/2026-12-23_E48_other-wordings/run_wording.py "$1" "$2" "/home/dominik.rittner/Master_thesis/experiments/2026-12-23_E48_other-wordings/artifacts/$1_$2"
echo "end: $(date)"
