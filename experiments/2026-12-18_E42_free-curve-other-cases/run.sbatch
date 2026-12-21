#!/bin/bash
#SBATCH --job-name=e42_case
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E42_free-curve-other-cases/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E42_free-curve-other-cases/%x_%j.err
# Usage: sbatch run.sbatch <weekdays|months> <0|1>   (E40 took 39 min)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
D=$1; W=$2; E=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E42_free-curve-other-cases
echo "node: $SLURMD_NODENAME  start: $(date)  $D wording $W"
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u $E/run_case.py run "$D" "$W" "$E/artifacts/${D}_w$W"
# scores as text
cd $E/artifacts/${D}_w$W/$D/path_steering
cd $(ls -d */*/*/result/criteria | head -1)
{ for k in geometric linear; do
  echo "$k $(tr -d '\n ' < distance_from_behavior_manifold/$k/metrics.json) $(grep -m1 pearson isometry/$k/metrics.json)"
done
grep -E "mean_diff|p_value" distance_from_behavior_manifold/paired_ttest*.json; } > $E/scores_${D}_w$W.txt
echo "end: $(date)"
