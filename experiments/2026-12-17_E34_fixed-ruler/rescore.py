"""E34 · Score the saved E26 (d)/(e) steering outputs with both output curves as rulers. CPU, Slurm only."""
import glob
import json
import os
import sys

import torch
from safetensors.torch import load_file
from scipy.stats import ttest_rel

sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.methods.scores import distance_from_behavior_manifold as M  # noqa: E402
from causalab.methods.spline.belief_fit import load_output_manifold  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E26 = os.path.join(HERE, "../2026-12-09_E26_step-swappable-pipeline/artifacts")
RUNS = {"correct": f"{E26}/weekdays_param_supervised/weekdays",
        "wrong": f"{E26}/weekdays_param_order-shuffled/weekdays"}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
torch.set_num_threads(1)


def ps(run):
    return glob.glob(f"{RUNS[run]}/path_steering/*/*/*/result")[0]


def per_pair(dist, ruler, pairs):
    """Per-pair (normal, stricter) energy, with causalab's own helpers."""
    cp = ruler.control_points
    ends = torch.stack([torch.stack([cp[i].cpu(), cp[j].cpu()]) for i, j in pairs])
    p = M._pad_to_simplex(dist, ruler.centroids.shape[-1])
    n, k, q, w = p.shape
    with torch.no_grad():
        d1 = M.hellinger_distance_to_manifold(p.reshape(-1, w), ruler).reshape(n, k, q).cpu()
        d2 = M._hellinger_to_geodesic_at_t(p, ruler, ends, k).cpu()
    return [M._hellinger_to_bhattacharyya(d).sum(1).mean(1) for d in (d1, d2)]


rulers = {r: load_output_manifold(RUNS[r], "spline_s0.0/result")[0] for r in RUNS}
for r, m in rulers.items():
    print("ruler", r, "positions of Mon..Sun:", [round(float(x), 2) for x in m.control_points[:, 0]])

E, out, ok = {}, {"sanity": {}, "table": {}, "tests": {}, "days_on_the_way": {}}, True
for s in RUNS:
    for mode in ("geometric", "linear"):
        d = f"{ps(s)}/paths/{mode}"
        pairs = [tuple(x) for x in json.load(open(f"{d}/pairs.json"))["pairs"]][:21]
        dist = load_file(f"{d}/pair_distributions.safetensors")["pair_distributions"]
        assert dist.shape[0] == len(pairs) == 21, (dist.shape, len(pairs))
        for r, m in rulers.items():
            E[s, mode, r] = per_pair(dist, m, pairs)
        c = f"{ps(s)}/criteria/distance_from_behavior_manifold/{mode}"
        for i, name in enumerate(("per_pair_scores", "per_pair_scores_geodesic")):
            saved = load_file(f"{c}/{name}.safetensors")["value"][:21]
            diff = float((saved - E[s, mode, s][i]).abs().max())
            out["sanity"][f"{s}/{mode}/{name}"] = diff
            ok &= diff < 0.01
        if mode == "geometric":
            top = dist.mean(2).argmax(-1)
            for (a, b), row in zip(pairs, top.tolist()):
                seq = [DAYS[x] for x, y in zip(row, [None] + row[:-1]) if x != y]
                out["days_on_the_way"].setdefault(s, {})[f"{DAYS[a]}->{DAYS[b]}"] = seq

print("sanity (max difference to the saved scores):", json.dumps(out["sanity"], indent=1), "OK" if ok else "FAILED")
for (s, mode, r), v in E.items():
    for name, x in zip(("normal", "stricter"), v):
        out["table"][f"{name} | steering={s} | {mode} | ruler={r}"] = {
            "mean": float(x.mean()), "sd": float(x.std()), "se": float(x.std() / len(x) ** 0.5)}
for i, name in enumerate(("normal", "stricter")):
    for r in RUNS:
        for label, a, b in (("wrong curve vs correct curve", ("wrong", "geometric", r), ("correct", "geometric", r)),
                            ("wrong curve vs line", ("wrong", "geometric", r), ("wrong", "linear", r)),
                            ("correct curve vs line", ("correct", "geometric", r), ("correct", "linear", r))):
            t = ttest_rel(E[a][i].numpy(), E[b][i].numpy())
            out["tests"][f"{name} | ruler={r} | {label}"] = {
                "mean_diff": float((E[a][i] - E[b][i]).mean()), "t": float(t.statistic), "p": float(t.pvalue)}
out["sanity_ok"] = bool(ok)
json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
for k, v in out["table"].items():
    print(f"{k:62s} {v['mean']:8.3f}  sd {v['sd']:.3f}")
for k, v in out["tests"].items():
    print(f"{k:62s} diff {v['mean_diff']:8.3f}  p {v['p']:.1e}")
print(json.dumps(out["days_on_the_way"], indent=0))
