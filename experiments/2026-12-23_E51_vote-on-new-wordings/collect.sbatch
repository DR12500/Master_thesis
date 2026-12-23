#!/bin/bash
#SBATCH --job-name=e51_ask
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-23_E51_vote-on-new-wordings/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/experiments/2026-12-23_E51_vote-on-new-wordings/logs/%x_%j.err
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /home/dominik.rittner/Master_thesis/causalab
.venv/bin/python -u /home/dominik.rittner/Master_thesis/experiments/2026-12-23_E51_vote-on-new-wordings/collect.py
