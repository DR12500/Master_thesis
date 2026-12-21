"""E45 · Promised report: order of the days on the curve and on the ruler, names on the way, name pairs alone. CPU, Slurm only."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from scipy.stats import ttest_rel

sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.methods.spline.belief_fit import load_output_manifold  # noqa: E402

HERE = Path(__file__).resolve().parent
K = 7


def order(angles):
    o = [int(i) for i in np.argsort(np.mod(angles, 2 * np.pi))]
    return {"order (0 = Monday)": o, "neighbours right": sum((o[(i + 1) % K] - o[i]) % K in (1, K - 1) for i in range(K)),
            "places": np.round(angles, 2).tolist()}


out = {}
for name, folder in {"E45": HERE.name, "E30": "2026-12-15_E30_wording2-correct-order", "E23": "2026-12-02_E23_supervised-pipeline-wording2"}.items():
    root = HERE.parent / folder / "artifacts/weekdays/weekdays"
    ruler, _ = load_output_manifold(str(root), "spline_s0.0/result")
    cp = np.asarray(ruler.control_points.detach().cpu())
    r = {"ruler": {**order(cp[:, 0]), "closed": bool(ruler.periodic_dims)}}
    res = Path(glob.glob(f"{root}/path_steering/*/*/*/result")[0])
    F = load_file(str(res / "paths/geometric/pair_distributions.safetensors"))
    n = len(F["pair_distributions"])
    pairs = json.load(open(res / "paths/geometric/pairs.json"))["pairs"][:n]
    G = F["pair_grid_points"][..., 0].astype(float)
    pos = {}
    for i, (s, t) in enumerate(pairs):
        pos.setdefault(s, []).append(G[i, 0])
        pos.setdefault(t, []).append(G[i, -1])
    # E23's curve is an open line: its places are coordinates, not angles, so its order is taken from E29 instead
    r["curve"] = order(np.array([np.angle(np.exp(1j * np.array(pos[c])).mean()) for c in range(K)])) if name != "E23" else "open line, see E29: 2 of 6"
    near = np.array([(t - s) % K in (1, K - 1) for s, t in pairs])
    for mode in ("geometric", "linear"):
        top = load_file(str(res / f"paths/{mode}/pair_distributions.safetensors"))["pair_distributions"].astype(float).mean(2).argmax(-1)
        wrong = []
        for i, (s, t) in enumerate(pairs):
            d = (t - s) % K
            mid = {(s + k) % K for k in range(1, d)} if d < K / 2 else {(t + k) % K for k in range(1, K - d)}
            wrong.append(bool(set(top[i].tolist()) - {s, t} - mid))
        r[mode] = {"right start and target": float(np.mean([top[i, 0] == s and top[i, -1] == t for i, (s, t) in enumerate(pairs)])),
                   "passes a wrong name (short way)": float(np.mean(wrong))}
    c = res / "criteria/distance_from_behavior_manifold"
    for key, f in {"normal": "paired_ttest_geometric_vs_linear.json", "stricter": "paired_ttest_geometric_vs_linear_geodesic.json"}.items():
        e = json.load(open(c / f))
        a, b = np.array(e["samples_a"]), np.array(e["samples_b"])
        r[f"{key}, all"] = {"n": len(a), "curve": a.mean(), "line": b.mean(), "p": ttest_rel(a, b).pvalue}
        for lab, m in {"name pairs": np.ones(n, bool), "neighbours": near, "others": ~near}.items():
            r[f"{key}, {lab}"] = {"n": int(m.sum()), "curve": a[:n][m].mean(), "line": b[:n][m].mean(), "p": ttest_rel(a[:n][m], b[:n][m]).pvalue}
    out[name] = r
    print(name, json.dumps(r, indent=1, default=float), flush=True)
json.dump(out, open(HERE / "results.json", "w"), indent=1, default=float)
