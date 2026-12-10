"""E26 · Run causalab's supervised manifold-steering pipeline with swappable label-dependent steps.

Runs causalab's own Hydra runner unchanged (as `python -m causalab.runner.run_exp` would, see E23's
run_wording.py), after installing the chosen step variants from steps.py in this process.
No swaps = causalab's default pipeline (paper wording), exactly.

Usage (inside a Slurm job, from ~/Master_thesis/causalab):
  python run_pipeline.py <domain> <runner> <out_root> [--swap step=variant ...] [hydra overrides...]
  e.g. python run_pipeline.py weekdays runners/weekdays/weekdays_8b_pipeline artifacts/weekdays_shuffled \
           --swap order=shuffled
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
domain, runner, root, *rest = sys.argv[1:]
swaps, extra = {}, []
while rest:
    a = rest.pop(0)
    if a == "--swap":
        step, variant = rest.pop(0).split("=", 1)
        swaps[step] = variant
    else:
        extra.append(a)

# Import causalab from the repo (like `python -m` from the repo root), and steps.py from here.
sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
sys.path.insert(1, HERE)
from steps import Ctx, apply_swaps  # noqa: E402

chosen = apply_swaps(Ctx(domain=domain), swaps)
print(f"[E26] {domain} {runner} -> {root}; steps: {chosen}; hydra extra: {extra}", flush=True)
os.makedirs(root, exist_ok=True)
with open(os.path.join(root, "e26_steps.json"), "w") as f:
    json.dump({"domain": domain, "runner": runner, "steps": chosen, "hydra_extra": extra}, f, indent=2)

# Start causalab's runner as __main__ so Hydra finds its config folder (importing run_exp and calling
# main() fails with "Primary config module 'causalab.configs' not found", E23 jobs 135680/135681).
import runpy  # noqa: E402
sys.argv = ["run_exp", "--config-name", runner, f"experiment_root={root}", *extra]
runpy.run_module("causalab.runner.run_exp", run_name="__main__", alter_sys=True)
