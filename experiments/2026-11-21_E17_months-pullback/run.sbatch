#!/bin/bash
#SBATCH --job-name=e17_months_pullback
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E17_months-pullback/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E17_months-pullback/logs/%x_%j.err
# Submit FROM ~/Master_thesis/causalab: run_exp.sh takes SLURM_SUBMIT_DIR as its repo root (128073/128077 failed when submitted elsewhere).
# D007_2_1_1. causalab's run_exp.sh, run INLINE inside this Slurm job (on the compute node): its own --slurm mode does not forward
# --experiment-root into the job (job 128059 failed on that); runner found via causalab's session mechanism (128073 failed with --config-dir), and this way the limits are explicit.
# E11's full months pipeline (incl. weekdays-sized pullback in D003: 1 h 20 min total, 19.3 GB) → 48 GB cap.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/causalab
set -e
export CAUSALAB_SESSION_CODE=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E17_months-pullback   # runner lives in code/configs/runners/ here
./scripts/run_exp.sh months_8b_pullback \
  experiment_root=/home/dominik.rittner/Master_thesis/experiments/2026-11-21_E11_months-supervised-reproduction/artifacts
echo "end: $(date)"
