"""E48 step 2 · causalab's supervised pipeline on another wording (only the prompt template changes; wrapper as in E24).
Usage (Slurm only, from ~/Master_thesis/causalab): run_wording.py <weekdays|months> <B|G> <experiment_root> [hydra overrides...]"""
import runpy
import sys

W = {("weekdays", "B"): "Q: If today is {entity}, what day is {number} days later?\nA:",
     ("months", "B"): "Q: If it is {entity} now, what month is {number} months later?\nA:",
     ("months", "G"): "If it is {entity} now, in {number} months it will be"}
domain, key, root, *extra = sys.argv[1:]
sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.tasks.natural_domains_arithmetic import config as C  # noqa: E402

print(f"[E48] {domain}: {C.DOMAIN_PRESETS[domain]['template']!r} -> {W[domain, key]!r}", flush=True)
C.DOMAIN_PRESETS[domain]["template"] = W[domain, key]
drop = ["~pullback"] if domain == "weekdays" else []
sys.argv = ["run_exp", "--config-name", f"runners/{domain}/{domain}_8b_pipeline", f"experiment_root={root}", *drop, *extra]
runpy.run_module("causalab.runner.run_exp", run_name="__main__", alter_sys=True)
