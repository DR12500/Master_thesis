"""E24 · causalab's supervised manifold-steering pipeline with a different prompt wording (D012_1_1: months wording 2 with the answer prefix ' It will be' (separates the first-token problem from the geometry)). Copied from E23.

causalab's NaturalDomainConfig fills `template` from DOMAIN_PRESETS and ignores a template set in the
config, so the wording cannot be changed with a Hydra override. This wrapper changes the preset inside
this Python process only (causalab's files stay untouched) and then runs causalab's own runner,
exactly as `scripts/run_exp.sh` does inline (`python -m causalab.runner.run_exp --config-name <runner> ...`).

Usage (inside a Slurm job, from ~/Master_thesis/causalab):
  python run_wording.py <domain> <runner> <experiment_root> [hydra overrides...]
"""
import sys

WORDING2 = {  # E02's phrasing 2 + the answer start " It will be", so the next (first generated) token is the month (D012_1_1)
    "months": "Q: If it is {entity} now, what month will it be in {number} months?\nA: It will be",
}

domain, runner, root, *extra = sys.argv[1:]
# Import causalab from the repo (like `python -m` from the repo root does), not from the installed package:
# (first try, jobs 135665/135666, failed with "causalab.configs not found"; the real cause is fixed below).
sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.tasks.natural_domains_arithmetic import config as C  # noqa: E402
old = C.DOMAIN_PRESETS[domain]["template"]
C.DOMAIN_PRESETS[domain]["template"] = WORDING2[domain]
print(f"[E24] {domain}: template {old!r} -> {WORDING2[domain]!r}", flush=True)

# Start causalab's runner exactly like `python -m causalab.runner.run_exp`: as __main__, so Hydra finds its
# config folder via the file path (configs/ has no __init__.py, so importing run_exp and calling main() fails:
# second try, jobs 135680/135681). The patched preset stays in effect (same process, same sys.modules).
import runpy  # noqa: E402
sys.argv = ["run_exp", "--config-name", runner, f"experiment_root={root}", *extra]
runpy.run_module("causalab.runner.run_exp", run_name="__main__", alter_sys=True)
