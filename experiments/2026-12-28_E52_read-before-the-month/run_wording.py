"""E52 · causalab's supervised pipeline, months, read right before the month (only the prompt template changes; wrapper as in E24 and E48).
Usage (Slurm only, from ~/Master_thesis/causalab): run_wording.py <C|D> <experiment_root>"""
import runpy
import sys

W = {"C": "Q: It is {entity} now. What month will it be in {number} months?\nA: It will be",
     "D": "Q: It is {entity} now. What month is it in {number} months?\nA: It is"}
key, root = sys.argv[1:]
sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.tasks.natural_domains_arithmetic import config as C  # noqa: E402

print(f"[E52] {key}: {C.DOMAIN_PRESETS['months']['template']!r} -> {W[key]!r}", flush=True)
C.DOMAIN_PRESETS["months"]["template"] = W[key]
sys.argv = ["run_exp", "--config-name", "runners/months/months_8b_pipeline", f"experiment_root={root}"]
runpy.run_module("causalab.runner.run_exp", run_name="__main__", alter_sys=True)
