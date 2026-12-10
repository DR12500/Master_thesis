#!/bin/bash
#SBATCH --job-name=e26_steps
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-09_E26_step-swappable-pipeline/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-09_E26_step-swappable-pipeline/logs/%x_%j.err
# GPU job, same resources as E23 (months ~35 min, weekdays ~1 h 15 min, ~7 GB RSS).
# Usage: sbatch run.sbatch <domain> <runner> <run_name> [--swap step=variant ...]
#   sbatch run.sbatch weekdays runners/weekdays/weekdays_8b_pipeline weekdays_supervised
#   sbatch run.sbatch months   runners/months/months_8b_pipeline     months_supervised
#   sbatch run.sbatch weekdays runners/weekdays/weekdays_8b_pipeline weekdays_order-shuffled --swap order=shuffled
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
DOMAIN=$1; RUNNER=$2; NAME=$3; shift 3
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-09_E26_step-swappable-pipeline
echo "node: $SLURMD_NODENAME  start: $(date)  domain=$DOMAIN runner=$RUNNER name=$NAME args=$*"
cd /home/dominik.rittner/Master_thesis/causalab
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u $E/run_pipeline.py "$DOMAIN" "$RUNNER" "$E/artifacts/$NAME" "$@"
echo "end: $(date)"
