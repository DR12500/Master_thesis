#!/bin/bash
#SBATCH --job-name=e24
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-03_E24_months-wording2-answer-prefix/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-03_E24_months-wording2-answer-prefix/logs/%x_%j.err
# GPU job (D012_1_1). Same resources as E11 (months pipeline: 33 min, 19.4 GB on ampere, 48 GB cap).
# Usage: sbatch run.sbatch weekdays runners/weekdays/weekdays_8b_pipeline
#        sbatch run.sbatch months   runners/months/months_8b_pipeline
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
DOMAIN=$1; RUNNER=$2
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-03_E24_months-wording2-answer-prefix
echo "node: $SLURMD_NODENAME  start: $(date)  domain=$DOMAIN runner=$RUNNER"
cd /home/dominik.rittner/Master_thesis/causalab
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u $E/run_wording.py "$DOMAIN" "$RUNNER" "$E/artifacts/$DOMAIN"
echo "end: $(date)"
