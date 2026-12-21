"""E43 (= E36 part 2, wording 1 added) · causalab's pipeline with ONE swap: the curve's groups come from the model's own answer.

Swapped (only while activation_manifold and path_steering run):
  1. the class of each prompt when the curve's group averages are built (methods/spline/train.py);
  2. the class of each prompt for the start/target averages (path_steering/main.py, task.intervention_value_index).
Not swapped: the output manifold (= the ruler) keeps the correct answers, so it equals the supervised run's ruler.
causalab's files stay untouched; everything is patched inside this process.

Model's own answer = most likely name among the 7 (12) names, from E09 (same prompts, same model).

Usage (Slurm only): run_own_groups.py <weekdays|months> <wording 1> <experiment_root> [hydra overrides...]
"""
import functools
import json
import os
import runpy
import sys

import torch

X = "/home/dominik.rittner/Master_thesis/experiments"
WORDING1 = {  # as in E25
    "weekdays": "Q: What day comes {number} days after {entity}?\nA:",
    "months": "Q: What month comes {number} months after {entity}?\nA:",
}
domain, wording, root, *extra = sys.argv[1:]
sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.analyses.activation_manifold import main as AM  # noqa: E402
from causalab.analyses.path_steering import main as PS  # noqa: E402
from causalab.methods.spline import train as T  # noqa: E402
from causalab.tasks import loader as TL  # noqa: E402
from causalab.tasks.natural_domains_arithmetic import config as C  # noqa: E402

assert wording == "1"
if wording == "1":
    C.DOMAIN_PRESETS[domain]["template"] = WORDING1[domain]
rows = json.load(open(f"{X}/2026-11-21_E09_weekdays-layers/data/{domain}.json"))
OWN = {r["prompt"]: r["pred_among_values"] for r in rows if r["template"] == int(wording)}
K = {"weekdays": 7, "months": 12}[domain]
state = {"on": False, "used_fit": 0, "used_ends": 0, "differs": 0}


def own(ex):
    return OWN[ex["input"]["raw_input"]]  # KeyError = other prompts than in E09: stop


orig_extract = T.extract_parameters_from_dataset
orig_index = TL.Task.intervention_value_index


def extract(dataset, *a, **k):
    out = orig_extract(dataset, *a, **k)
    if not state["on"]:
        return out
    assert list(out) == ["result"], list(out)
    emb = (k.get("embeddings") or k["causal_model"].embeddings)["result"]
    values = list(k["causal_model"].values["result"])
    assert len(values) == K
    new = torch.tensor([float(emb(values[own(ex)])[0]) for ex in dataset])
    assert new.shape == out["result"].shape
    state["used_fit"] += 1
    state["differs"] = int((new != out["result"]).sum())
    print(f"[E43] curve groups from the model's own answer: {state['differs']} of {len(new)} prompts change group", flush=True)
    return {"result": new}


def index(self, ex):
    if not state["on"]:
        return orig_index(self, ex)
    state["used_ends"] += 1
    return own(ex)


def switched(fn, name):
    @functools.wraps(fn)
    def run(cfg):
        state["on"] = True
        print(f"[E43] own groups ON for {name}", flush=True)
        try:
            return fn(cfg)
        finally:
            state["on"] = False
    return run


T.extract_parameters_from_dataset = extract
TL.Task.intervention_value_index = index
AM.main = switched(AM.main, "activation_manifold")
PS.main = switched(PS.main, "path_steering")

# The pullback is not part of E43's criteria; leaving it out halves the GPU time.
drop = ["~pullback"] if domain == "weekdays" else []
sys.argv = ["run_exp", "--config-name", f"runners/{domain}/{domain}_8b_pipeline", f"experiment_root={root}", *drop, *extra]
runpy.run_module("causalab.runner.run_exp", run_name="__main__", alter_sys=True)
print("[E43]", state, flush=True)
if "--cfg" not in extra:
    assert state["used_fit"] > 0 and state["used_ends"] > 0, "the swap was not used"
    os.makedirs(root, exist_ok=True)
    json.dump(state, open(os.path.join(root, "e43_swap.json"), "w"))
