#!/bin/bash
#SBATCH --job-name=e30_w2_order
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-15_E30_wording2-correct-order/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-15_E30_wording2-correct-order/logs/%x_%j.err
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
D=$1; E=/home/dominik.rittner/Master_thesis/experiments/2026-12-15_E30_wording2-correct-order
echo "node: $SLURMD_NODENAME  start: $(date)  domain=$D"
cd /home/dominik.rittner/Master_thesis/causalab
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
$T .venv/bin/python -u /home/dominik.rittner/Master_thesis/experiments/2026-12-02_E23_supervised-pipeline-wording2/run_wording.py \
  "$D" "runners/$D/${D}_8b_pipeline" "$E/artifacts/$D" activation_manifold.intrinsic_mode=parameter output_manifold.intrinsic_mode=parameter
echo "end: $(date)"
