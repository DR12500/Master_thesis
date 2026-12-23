"""E49 (copy of E43) · scores as text: energies, isometry, right start/target name, wrong names on the way. Slurm only.

Usage: check_names.py <weekdays|months> <run folder>   (argmax over the names + "other", as in E40's names_check.py)
"""
import glob
import json
import sys

import numpy as np
from safetensors.torch import load_file

domain, run = sys.argv[1:]
K = {"weekdays": 7, "months": 12}[domain]
res = glob.glob(f"{run}/{domain}/path_steering/*/*/*/result")[0]
out = {}
for mode in ("geometric", "linear"):
    P = load_file(f"{res}/paths/{mode}/pair_distributions.safetensors")["pair_distributions"]
    pairs = [tuple(p) for p in json.load(open(f"{res}/paths/{mode}/pairs.json"))["pairs"]][:P.shape[0]]
    top = P.mean(2).argmax(-1).numpy()
    right = [bool(t[0] == a and t[-1] == b) for t, (a, b) in zip(top, pairs)]
    wrong = []
    for t, (a, b) in zip(top, pairs):
        up, down = {(a + i) % K for i in range((b - a) % K + 1)}, {(a - i) % K for i in range((a - b) % K + 1)}
        wrong.append(not (set(t.tolist()) <= up or set(t.tolist()) <= down))
    out[mode] = {"pairs": len(pairs), "start_and_target_right": float(np.mean(right)), "passes_wrong_name": float(np.mean(wrong)),
                 "energy": json.load(open(f"{res}/criteria/distance_from_behavior_manifold/{mode}/metrics.json")),
                 "isometry": json.load(open(f"{res}/criteria/isometry/{mode}/metrics.json"))}
    print(mode, json.dumps(out[mode]), flush=True)
for f in sorted(glob.glob(f"{res}/criteria/distance_from_behavior_manifold/paired_ttest*.json")):
    t = json.load(open(f))
    out[f.split("/")[-1]] = {k: v for k, v in t.items() if not isinstance(v, (list, dict))}
    print(f.split("/")[-1], out[f.split("/")[-1]], flush=True)
json.dump(out, open(f"{run}/../../results_steer_{run.rstrip('/').split('/')[-1]}.json", "w"), indent=1)
