#!/bin/bash
#SBATCH --job-name=e31_w2_prefix
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-15_E31_weekdays-wording2-answer-prefix/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-15_E31_weekdays-wording2-answer-prefix/logs/%x_%j.err
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
E=/home/dominik.rittner/Master_thesis/experiments/2026-12-15_E31_weekdays-wording2-answer-prefix
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/causalab
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
$T .venv/bin/python -u $E/run_wording.py weekdays runners/weekdays/weekdays_8b_pipeline "$E/artifacts/weekdays"
echo "end: $(date)"
