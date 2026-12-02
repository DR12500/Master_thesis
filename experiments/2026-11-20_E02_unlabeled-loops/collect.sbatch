#!/bin/bash
#SBATCH --job-name=e02_unlabeled_loops
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-11-20_E02_unlabeled-loops/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-11-20_E02_unlabeled-loops/logs/%x_%j.err
echo "node: $SLURMD_NODENAME  start: $(date)"
cd /home/dominik.rittner/Master_thesis/experiments/2026-11-20_E02_unlabeled-loops
/home/dominik.rittner/Master_thesis/causalab/.venv/bin/python -u collect.py
echo "end: $(date)"
