"""E08 diagnostic · Is the circle still in the E08 data, and does the R² test see it? Discussion: D007_1_1.

Same data as analyze.py. Subsets per concept × template: all prompts; offsets in E02's range (≤ 14 weekdays, ≤ 11 months);
offsets > E02's range; prompts the trained model answers correctly. For each: Isomap (k=10) order + spread (as in E02/E03)
and the best-of-top-3 circle R² (trained vs. the 5 random models). Run via `sbatch diagnose.sbatch`.
"""
import json
from pathlib import Path
import numpy as np
import importlib.util
_sp = importlib.util.spec_from_file_location("e08", Path(__file__).parent / "analyze.py")
e8 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(e8)  # best_loop, a2 (not `import analyze`: that name is E02's)
from safetensors.torch import load_file  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402
HERE = Path(__file__).parent; a2 = e8.a2


def iso(X, res, K):
    ang = np.arctan2(*Isomap(n_neighbors=10, n_components=2).fit_transform(a2.prep(X)).T[::-1])
    return a2.cyc_score(ang, res, K)[0], round(a2.spread(ang, res, K), 3)


out = {}
for c, K, nmax in [("weekdays", 7, 14), ("months", 12, 11)]:
    rows = json.load(open(HERE / "data" / f"{c}.json"))
    tpl, res, num = (np.array([r[k] for r in rows]) for k in ["template", "result", "number"])
    ok = np.array([r["pred_among_values"] == r["result"] for r in rows])
    A = {m: load_file(str(HERE / "data" / f"{c}_{m}.safetensors"))["h29"].float().numpy() for m in ["trained"] + [f"random{s}" for s in range(5)]}
    out[c] = {}
    for t in [0, 1]:
        for sub, m in [("all", tpl == t), ("small_offsets", (tpl == t) & (num <= nmax)), ("large_offsets", (tpl == t) & (num > nmax)), ("correct", (tpl == t) & ok)]:
            r = {"n": int(m.sum()), "acc": round(float(ok[m].mean()), 3), "isomap_trained": iso(A["trained"][m], res[m], K),
                 "r2_trained": round(e8.best_loop(A["trained"][m])[0], 3),
                 "r2_random": [round(e8.best_loop(A[f"random{s}"][m])[0], 3) for s in range(5)],
                 "isomap_random0": iso(A["random0"][m], res[m], K)}
            out[c][f"t{t}_{sub}"] = r; print(c, t, sub, json.dumps(r), flush=True)
json.dump(out, open(HERE / "diagnose.json", "w"), indent=1)
