"""E54 · curve against line for the three curves on wording D, with the checks from the README. CPU, Slurm only."""
import json

import numpy as np
import torch
from common import E, OLD, gaps, load_curve, make, swing
from safetensors.torch import load_file
from scipy.stats import ttest_rel

N = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
ROOTS = {"E52 D": OLD, "a": E / "artifacts/a/months", "b": E / "artifacts/b/months"}


def ruler(root):
    T = load_file(str(next(root.glob("output_manifold/**/manifold_spline/ckpt_final.safetensors"))))
    return torch.cat([T[k].float().reshape(-1) for k in sorted(T)])


def tt(root, kind=""):
    e = json.load(open(next(root.glob(f"path_steering/**/distance_from_behavior_manifold/paired_ttest_geometric_vs_linear{kind}.json"))))
    return np.array(e["samples_a"]), np.array(e["samples_b"])


res, curve, line, prs = {}, {}, {}, {}
for name, root in ROOTS.items():
    cp, cen, meta = load_curve(root)
    ps = next(p for p in root.glob("path_steering/**/paths") if (p / "geometric/pairs.json").exists())
    F, J = load_file(str(ps / "geometric/pair_distributions.safetensors")), json.load(open(ps / "geometric/pairs.json"))
    pairs, grid = J["pairs"][:50], F["pair_grid_points"].float()[..., 0]
    o = torch.argsort(cp[:, 0]).tolist()
    top = F["pair_distributions"].float().mean(2).argmax(-1).tolist()
    wrong = []
    for t, (a, b) in zip(top, pairs):  # rule of E29 and E52
        ways = [[(a + sg * k) % 12 for k in range((sg * (b - a)) % 12 + 1)] for sg in (1, -1)]
        wrong.append(not any(set(t) <= set(x) for x in ways if len(x) == min(map(len, ways))))
    curve[name], line[name] = tt(root)
    sc, sl = tt(root, "_geodesic")
    prs[name] = pairs
    s = swing(make(cp, cen, meta), cen, grid)
    m = {k: {j: json.load(open(ps.parent / "criteria" / k / j / "metrics.json")) for j in ("geometric", "linear")} for k in ("isometry", "coherence")}
    res[name] = {"right first word": json.load(open(root / "baseline/accuracy.json"))["accuracy"], "order": [N[i] for i in o],
                 "neighbours right": sum((o[(i + 1) % 12] - o[i]) % 12 in (1, 11) for i in range(12)), "smallest and largest gap": gaps(cp), "swing, mean": float(s.mean()),
                 "trips": len(curve[name]), "energy curve": float(curve[name].mean()), "energy line": float(line[name].mean()), "p": float(ttest_rel(curve[name], line[name]).pvalue),
                 "curve below the line, trips": int((curve[name] < line[name]).sum()), "stricter energy curve / line": [float(sc.mean()), float(sl.mean())],
                 "trips through a wrong month": int(sum(wrong)), "right start and target": int(sum(t[0] == a and t[-1] == b for t, (a, b) in zip(top, pairs))), "other scores": m,
                 "per trip": [{"from": N[a], "to": N[b], "curve": round(float(c), 2), "line": round(float(li), 2), "swing": round(float(w), 2), "wrong month": bool(x)} for (a, b), c, li, w, x in zip(pairs, curve[name], line[name], s, wrong)]}
r0, c0 = ruler(OLD), load_curve(OLD)[1]
check = {k: {"ruler, largest difference": float((ruler(ROOTS[k]) - r0).abs().max()), "averages, largest difference": float((load_curve(ROOTS[k])[1] - c0).abs().max()), "same trips": prs[k] == prs["E52 D"],
             "line, difference of the means": float(abs(line[k].mean() - line["E52 D"].mean())), "line, largest difference in a trip": float(np.abs(line[k] - line["E52 D"]).max())} for k in "ab"}
for k in "ab":
    v = check[k]
    v["counts"] = v["ruler, largest difference"] < 1e-3 and v["same trips"] and v["line, difference of the means"] < .02
wins = {k: bool(curve[k].mean() < line[k].mean() and ttest_rel(curve[k], line[k]).pvalue < .01) for k in ROOTS}
gone = {k: float((curve["E52 D"].mean() - curve[k].mean()) / (curve["E52 D"].mean() - line["E52 D"].mean())) for k in "ab"}
crit = {"check": check, "curve wins": wins, "share of the damage that is gone": gone, "most of the damage is gone (energy <= 3.16)": {k: bool(curve[k].mean() <= 3.16) for k in "ab"},
        "a against b, p": float(ttest_rel(curve["a"], curve["b"]).pvalue), "a against E52 D, p": float(ttest_rel(curve["a"], curve["E52 D"]).pvalue)}
print(json.dumps(crit, indent=1))
for k, r in res.items():
    print(k, json.dumps({x: y for x, y in r.items() if x not in ("per trip", "other scores")}), "| isometry", [r["other scores"]["isometry"][j]["pearson_r"] for j in ("geometric", "linear")], "| coherence", [r["other scores"]["coherence"][j]["mean"] for j in ("geometric", "linear")])
json.dump({"criteria": crit, "runs": res}, open(E / "results.json", "w"), indent=1)
