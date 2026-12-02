#!/bin/bash
#SBATCH --job-name=e23_wording2
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-02_E23_supervised-pipeline-wording2/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-02_E23_supervised-pipeline-wording2/logs/%x_%j.err
# GPU job (D012 option a). Same resources as E11 (months pipeline: 33 min, 19.4 GB on ampere, 48 GB cap).
# Usage: sbatch run.sbatch weekdays runners/weekdays/weekdays_8b_pipeline
#        sbatch run.sbatch months   runners/months/months_8b_pipeline
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
DOMAIN=$1; RUNNER=$2
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-02_E23_supervised-pipeline-wording2
echo "node: $SLURMD_NODENAME  start: $(date)  domain=$DOMAIN runner=$RUNNER"
cd /home/dominik.rittner/Master_thesis/causalab
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
$T /home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u $E/run_wording.py "$DOMAIN" "$RUNNER" "$E/artifacts/$DOMAIN"
echo "end: $(date)"
