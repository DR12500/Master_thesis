"""E23 · causalab's supervised manifold-steering pipeline with a different prompt wording (D012, option a).

causalab's NaturalDomainConfig fills `template` from DOMAIN_PRESETS and ignores a template set in the
config, so the wording cannot be changed with a Hydra override. This wrapper changes the preset inside
this Python process only (causalab's files stay untouched) and then runs causalab's own runner,
exactly as `scripts/run_exp.sh` does inline (`python -m causalab.runner.run_exp --config-name <runner> ...`).

Usage (inside a Slurm job, from ~/Master_thesis/causalab):
  python run_wording.py <domain> <runner> <experiment_root> [hydra overrides...]
"""
import sys

WORDING2 = {  # E02's phrasing 2 (collect.py T_DAYS[2] / T_MONTHS[2]), with causalab's placeholder names
    "weekdays": "Q: If today is {entity}, what day will it be in {number} days?\nA:",
    "months": "Q: If it is {entity} now, what month will it be in {number} months?\nA:",
}

domain, runner, root, *extra = sys.argv[1:]
from causalab.tasks.natural_domains_arithmetic import config as C  # noqa: E402
old = C.DOMAIN_PRESETS[domain]["template"]
C.DOMAIN_PRESETS[domain]["template"] = WORDING2[domain]
print(f"[E23] {domain}: template {old!r} -> {WORDING2[domain]!r}", flush=True)

from causalab.runner import run_exp  # noqa: E402
sys.argv = ["run_exp", "--config-name", runner, f"experiment_root={root}", *extra]
run_exp.main()
