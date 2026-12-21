#!/bin/bash
#SBATCH --job-name=e43_own
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E43_own-groups-wording1/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E43_own-groups-wording1/%x_%j.err
# Usage: sbatch run.sbatch <weekdays|months> 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
D=$1; W=$2; E=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E43_own-groups-wording1
echo "node: $SLURMD_NODENAME  start: $(date)  $D wording $W"
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u $E/run_own_groups.py "$D" "$W" "$E/artifacts/${D}_w$W"
.venv/bin/python -u $E/check_names.py "$D" "$E/artifacts/${D}_w$W"
echo "end: $(date)"
