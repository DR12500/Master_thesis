"""E03 · Remove the phrasing (template) effect, then rerun the label-free loop analysis. Discussion: D007.

Same pipeline as E02 (PCA(10) → ripser H1 vs. column-shuffled null; Isomap → angle), on E02's data (h29), in two variants:
  centered     : subtract the mean activation of each template (uses only the template id, not the concept labels)
  per_template : each of the 4 templates alone (98 prompts weekdays, 132 months)
Labels (answer, start value) are used only for scoring. Run via `sbatch analyze.sbatch` (never on the login node).
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
E02 = HERE.parent / "2026-11-20_E02_unlabeled-loops"
sys.path.insert(0, str(E02))
import analyze as a2  # noqa: E402  (prep, h1_norm, cyc_score, spread; adds ripser's pylib to sys.path)
from safetensors.torch import load_file  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402
from ripser import ripser  # noqa: E402

rng = np.random.default_rng(0); N_PERM = 20; KEY = "h29"


def score(X, lab, K):
    Z = a2.prep(X); life = a2.h1_norm(Z)
    null = np.array([a2.h1_norm(a2.prep(np.column_stack([rng.permutation(c) for c in X.T])))[0] for _ in range(N_PERM)])
    r = {"n": len(X), "h1_top3": [round(float(v), 3) for v in life[:3]],
         "null_max": round(float(null.max()), 3), "loop_above_null": bool(life[0] > null.max()), "isomap": {}}
    for k in [5, 10, 15]:
        if k >= len(X) - 1: continue
        ang = np.arctan2(*Isomap(n_neighbors=k, n_components=2).fit_transform(Z).T[::-1])
        r["isomap"][k] = {v: [a2.cyc_score(ang, lab[v], K)[0], round(a2.spread(ang, lab[v], K), 3)] for v in lab}
    ang = np.arctan2(*a2.prep(X, 2).T[::-1])
    r["pca2"] = {v: [a2.cyc_score(ang, lab[v], K)[0], round(a2.spread(ang, lab[v], K), 3)] for v in lab}
    return r, Z


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out = {"note": "isomap/pca2 entries = [adjacent_ok, spread]; adjacent_ok out of K"}
    sets = ["weekdays", "months", "weekdays_random"]
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for j, name in enumerate(sets):
        X = load_file(str(E02 / "data" / f"{name}.safetensors"))[KEY].float().numpy()
        rows = json.load(open(E02 / "data" / f"{name}.json"))
        K = 12 if name == "months" else 7
        tpl = np.array([r["template"] for r in rows])
        lab = {v: np.array([r[v] for r in rows]) for v in ["result", "entity"]}
        Xc = X.copy()
        for t in np.unique(tpl): Xc[tpl == t] -= Xc[tpl == t].mean(0)
        res = {"K": K}
        res["centered"], Z = score(Xc, lab, K)
        res["per_template"] = {int(t): score(X[tpl == t], {v: l[tpl == t] for v, l in lab.items()}, K)[0] for t in np.unique(tpl)}
        out[name] = res
        print(name, json.dumps(res), flush=True)
        E = Isomap(n_neighbors=10, n_components=2).fit_transform(Z)
        ax[0, j].scatter(E[:, 0], E[:, 1], c=lab["result"], cmap="hsv", s=12, vmin=0, vmax=K)
        ax[0, j].set_title(f"{name}, centered per template: Isomap k=10\ncolour = answer (added after fitting)")
        dg = ripser(Z, maxdim=1)["dgms"][1] / np.median(pdist(Z)); m = dg.max() * 1.05 if len(dg) else 1
        ax[1, j].scatter(dg[:, 0], dg[:, 1], s=10); ax[1, j].plot([0, m], [0, m], "k--", lw=.8)
        ax[1, j].set_title(f"{name}, centered: H1 (normalised); null max = {res['centered']['null_max']}")
    fig.tight_layout(); fig.savefig(HERE / "figure.png", dpi=110)
    json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json, figure.png")
