"""E48 step 2 · order of the names along the fitted curve and energies on trips between two names (from E29 order.py; open curves are sorted along the line). CPU, Slurm only."""
import glob
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from scipy.stats import ttest_rel

X = Path(__file__).resolve().parent.parent
RUNS = {"weekdays B": (X / "2026-12-23_E48_other-wordings/artifacts/weekdays_B/weekdays", False), "months G": (X / "2026-12-23_E48_other-wordings/artifacts/months_G/months", True),
        "months B": (X / "2026-12-23_E48_other-wordings/artifacts/months_B/months", True), "months w0, k-means groups (E49)": (X / "2026-12-23_E49_clustering/artifacts/months_w0_kmeans/months", True)}
res = {}
for name, (root, closed) in RUNS.items():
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
    res[name] = {"closed curve": closed, "order": [str(vals[c]) for c in o], "neighbours right": f"{ok}/{n if closed else n - 1}", "coordinate range": [float(G.min()), float(G.max())], "paths": ends,
                 "all trips": {"n": len(a), "curve": float(a.mean()), "line": float(b.mean()), "p": float(ttest_rel(a, b).pvalue)},
                 "trips between two names": {"n": m, "curve": float(a[:m].mean()), "line": float(b[:m].mean()), "p": float(ttest_rel(a[:m], b[:m]).pvalue)}}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(Path(__file__).parent / "results_step2.json", "w"), indent=1)
