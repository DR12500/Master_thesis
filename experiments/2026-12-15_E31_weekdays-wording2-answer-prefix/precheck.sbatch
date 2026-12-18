#!/bin/bash
#SBATCH --job-name=precheck
#SBATCH --partition=volta
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/experiments/2026-12-15_E31_weekdays-wording2-answer-prefix/logs/%x_%j.out
# Prints the resolved settings of each queued run (Hydra --cfg job); no model is loaded, no experiment runs.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
X=/home/dominik.rittner/Master_thesis/experiments
cd /home/dominik.rittner/Master_thesis/causalab
P=.venv/bin/python; O=$X/2026-12-15_E31_weekdays-wording2-answer-prefix/logs/unused
F='^\[E|intrinsic_mode|^experiment_root|Error|error|not found|locate:|layers|^  - [0-9]+'
W=runners/weekdays/weekdays_8b_pipeline; M=runners/months/months_8b_pipeline
I="activation_manifold.intrinsic_mode=parameter output_manifold.intrinsic_mode=parameter"
t() { n=$1; shift; out=$("$@" 2>&1); c=$?; echo "== $n exit=$c"; if [ $c = 0 ]; then echo "$out" | grep -E "$F"; else echo "$out" | tail -15; fi; }
echo "node $(hostname)"
t import $P -c "import torch, transformers, pyvene, causalab; print(torch.__version__)"
t E30-weekdays $P $X/2026-12-02_E23_supervised-pipeline-wording2/run_wording.py weekdays $W $O $I --cfg job
t E30-months $P $X/2026-12-02_E23_supervised-pipeline-wording2/run_wording.py months $M $O $I --cfg job
t E31-weekdays $P $X/2026-12-15_E31_weekdays-wording2-answer-prefix/run_wording.py weekdays $W $O --cfg job
for l in 26 30 24; do t E27-L$l $P $X/2026-12-09_E26_step-swappable-pipeline/run_pipeline.py weekdays $W $O "locate.layers=[$l]" "subspace.layers=[$l]" "activation_manifold.layers=[$l]" --cfg job; done
