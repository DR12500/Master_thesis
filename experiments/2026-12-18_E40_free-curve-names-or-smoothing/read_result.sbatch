#!/bin/bash
#SBATCH --job-name=e40_read
#SBATCH --partition=volta
#SBATCH --cpus-per-task=1
#SBATCH --mem=500M
#SBATCH --time=00:02:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-18_E40_free-curve-names-or-smoothing/read_result.txt
# Collects E40's scores after the GPU job has ended (text only).
cd /home/dominik.rittner/Master_thesis/experiments/2026-12-18_E40_free-curve-names-or-smoothing/artifacts/A_less_smoothing/months/path_steering
cd $(ls -d */*/*/result/criteria | head -1)
for k in geometric linear; do
  echo "$k $(tr -d '\n ' < distance_from_behavior_manifold/$k/metrics.json) $(grep -m1 pearson isometry/$k/metrics.json)"
done
grep -E "mean_diff|p_value" distance_from_behavior_manifold/paired_ttest*.json
