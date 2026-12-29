"""E52 · order of the months along the fitted curve, energies and isometry (from E48 order.py). CPU, Slurm only."""
import glob
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from scipy.stats import ttest_rel

E = Path(__file__).resolve().parent
RUNS = {f"months {k}": E / f"artifacts/months_{k}/months" for k in "CD"}
RUNS["check: months G (E48: 0.16 / 1.22, 12/12)"] = E.parent / "2026-12-23_E48_other-wordings/artifacts/months_G/months"
res = {}
for name, root in RUNS.items():
    if not list(root.glob("path_steering/**/distance_from_behavior_manifold/paired_ttest_geometric_vs_linear.json")):
        print(name, "not finished")
        continue
    closed = len(json.load(open(next(root.glob("activation_manifold/**/manifold_spline/ckpt_final.meta.json"))))["manifold_state"]["periodic_dims"]) > 0
    ps = next(root.glob("path_steering/**/paths"))
    F, J = load_file(str(ps / "geometric/pair_distributions.safetensors")), json.load(open(ps / "geometric/pairs.json"))
    G, D = F["pair_grid_points"][..., 0].astype(float), F["pair_distributions"].astype(float)
    pr, vals, K = J["pairs"][:len(D)], J["values"], len(J["values"])

    pos = {}
    for i, (s, t) in enumerate(pr):
        pos.setdefault(s, []).append(G[i, 0])
        pos.setdefault(t, []).append(G[i, -1])
    at = {c: (np.angle(np.exp(1j * np.array(v)).mean()) if closed else float(np.mean(v))) for c, v in pos.items()}
    o = sorted(at, key=at.get)
    n = len(o)
    ok = sum((o[(i + 1) % n] - o[i]) % K in (1, K - 1) for i in range(n if closed else n - 1))
    ends = {}
    for mode in ("geometric", "linear"):
        top = load_file(str(ps / mode / "pair_distributions.safetensors"))["pair_distributions"].astype(float).mean(2).argmax(-1)
        wrong = []
        for t, (a, b) in zip(top, pr):  # same rule as E29 and E47 (right_days): only the shorter way round counts, both if equally long
            ways = [[(a + sg * k) % K for k in range((sg * (b - a)) % K + 1)] for sg in (1, -1)]
            wrong.append(not any(set(t.tolist()) <= set(x) for x in ways if len(x) == min(map(len, ways))))
        ends[mode] = {"right start and target": float(np.mean([t[0] == a and t[-1] == b for t, (a, b) in zip(top, pr)])), "passes a wrong name": float(np.mean(wrong))}
    e = json.load(open(glob.glob(str(root / "path_steering/**/distance_from_behavior_manifold/paired_ttest_geometric_vs_linear.json"), recursive=True)[0]))
    a, b = np.array(e["samples_a"]), np.array(e["samples_b"])
    m = len(pr)
    g = json.load(open(glob.glob(str(root / "path_steering/**/distance_from_behavior_manifold/paired_ttest_geometric_vs_linear_geodesic.json"), recursive=True)[0]))
    other = {s: {k: json.load(open(ps.parent / "criteria" / s / k / "metrics.json")) for k in ("geometric", "linear")} for s in ("isometry", "coherence")}
    res[name] = {"right first word": json.load(open(root / "baseline/accuracy.json"))["accuracy"], "closed curve": closed, "order": [str(vals[c]) for c in o], "neighbours right": f"{ok}/{n if closed else n - 1}", "coordinate range": [float(G.min()), float(G.max())], "paths": ends,
                 "stricter energy": {"curve": float(np.mean(g["samples_a"])), "line": float(np.mean(g["samples_b"]))}, "other scores": other,
                 "all trips": {"n": len(a), "curve": float(a.mean()), "line": float(b.mean()), "p": float(ttest_rel(a, b).pvalue)},
                 "trips between two names": {"n": m, "curve": float(a[:m].mean()), "line": float(b[:m].mean()), "p": float(ttest_rel(a[:m], b[:m]).pvalue)}}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(Path(__file__).parent / "results.json", "w"), indent=1)
