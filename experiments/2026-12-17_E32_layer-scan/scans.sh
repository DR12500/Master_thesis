# Sourced by precheck.sbatch and run.sbatch inside a Slurm job. $EXTRA = extra runner flags.
cd /home/dominik.rittner/Master_thesis/causalab
H=/home/dominik.rittner/Master_thesis/experiments/2026-12-17_E32_layer-scan
for D in weekdays months; do for M in pairwise centroid; do for S in string_match kl; do
  R=all; [ "$M" = pairwise ] && R=entity
  echo "=== $D $M $S $(date +%T)"
  .venv/bin/python -u -m causalab.runner.run_exp --config-name runners/demos/weekdays_locate_demo $EXTRA \
    task=natural_domains_arithmetic_$D task.enumerate_all=true task.target_variable=result \
    task.resample_variable=$R task.intervention_metric=$S \
    locate.mode=$M locate.layers=null locate.n_steer=16 locate.visualization.single_pair_trace=false \
    experiment_root=$H/artifacts/${D}_${M}_${S} || echo "FAILED $D $M $S"
done; done; done
