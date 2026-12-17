"""E34b · Does the fixed ruler punish a correct order with other spacing? (Reviewer's point 2.) CPU, Slurm only.

Scores E26 (a) (default mode: day positions from the PCA angle), (d) (positions 0..6) and (e) (wrong order)
with the one ruler of (d). Saves the per-pair scores and counts how many pairs go which way.
"""
import glob
import json
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.methods.scores import distance_from_behavior_manifold as M  # noqa: E402
from causalab.methods.spline.belief_fit import load_output_manifold  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E26 = os.path.join(HERE, "../2026-12-09_E26_step-swappable-pipeline/artifacts")
RUNS = {"a_default": "weekdays_supervised", "d_correct": "weekdays_param_supervised",
        "e_wrong": "weekdays_param_order-shuffled"}
torch.set_num_threads(1)
ruler = load_output_manifold(f"{E26}/weekdays_param_supervised/weekdays", "spline_s0.0/result")[0]
own_a = load_output_manifold(f"{E26}/weekdays_supervised/weekdays", "spline_s0.0/result")[0]
print("day positions of run (a), Mon..Sun:", [round(float(x), 2) for x in own_a.control_points[:, 0]])
cp = ruler.control_points
res = {}
for name, folder in RUNS.items():
    for mode in ("geometric", "linear"):
        d = glob.glob(f"{E26}/{folder}/weekdays/path_steering/*/*/*/result")[0] + f"/paths/{mode}"
        pairs = [tuple(x) for x in json.load(open(f"{d}/pairs.json"))["pairs"]][:21]
        dist = load_file(f"{d}/pair_distributions.safetensors")["pair_distributions"]
        assert dist.shape[0] == len(pairs) == 21
        ends = torch.stack([torch.stack([cp[i].cpu(), cp[j].cpu()]) for i, j in pairs])
        p = M._pad_to_simplex(dist, ruler.centroids.shape[-1])
        n, k, q, w = p.shape
        with torch.no_grad():
            d1 = M.hellinger_distance_to_manifold(p.reshape(-1, w), ruler).reshape(n, k, q).cpu()
            d2 = M._hellinger_to_geodesic_at_t(p, ruler, ends, k).cpu()
        for label, x in (("normal", d1), ("stricter", d2)):
            res[f"{label}|{name}|{mode}"] = M._hellinger_to_bhattacharyya(x).sum(1).mean(1)
for key, x in res.items():
    print(f"{key:34s} mean {float(x.mean()):7.3f}  sd {float(x.std()):6.3f}")
counts = {}
for e in ("normal", "stricter"):
    for a, b in (("e_wrong|geometric", "d_correct|geometric"), ("e_wrong|geometric", "e_wrong|linear"),
                 ("a_default|geometric", "d_correct|geometric"), ("a_default|geometric", "a_default|linear"),
                 ("d_correct|geometric", "d_correct|linear")):
        counts[f"{e}: {a} higher than {b}"] = int((res[f"{e}|{a}"] > res[f"{e}|{b}"]).sum())
for key, c in counts.items():
    print(f"{key:70s} {c} of 21")
json.dump({"pairs": pairs, "per_pair": {k: v.tolist() for k, v in res.items()}, "counts_of_21": counts},
          open(os.path.join(HERE, "results_timing.json"), "w"), indent=1)
