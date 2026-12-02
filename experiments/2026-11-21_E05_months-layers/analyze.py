"""E05 · Months circle across layers (CPU). Discussion: D007_1_2.

Per layer and per template (132 prompts each), label-free: PCA(10) → top H1 bar vs. the D007_1_1/E04 nulls
(column shuffle; cluster-preserving with Gaussian / permuted centres at the silhouette k), and Isomap (k=10)
angle → order score + spread (labels only for scoring). Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent
spec = importlib.util.spec_from_file_location("e04", X_ / "2026-11-21_E04_stronger-loop-null" / "analyze.py")
e04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e04)
a2 = e04.a2
from safetensors.torch import load_file  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402
N = 50; K = 12; rng = e04.rng


def one(X, res_lab):
    Z = a2.prep(X); real = e04.top(Z)
    col = np.array([a2.h1_norm(a2.prep(np.column_stack([rng.permutation(c) for c in X.T])))[0] for _ in range(N)])
    ks, sil = e04.best_k(Z); g, p = e04.cluster_nulls(Z, ks, N)
    ang = np.arctan2(*Isomap(n_neighbors=10, n_components=2).fit_transform(Z).T[::-1])
    return {"real_top": round(real, 3), "k_sil": ks, "p_colshuffle": e04.pval(real, col),
            "p_cluster_gauss": e04.pval(real, g), "p_cluster_perm": e04.pval(real, p),
            "order": a2.cyc_score(ang, res_lab, K)[0], "spread": round(a2.spread(ang, res_lab, K), 3)}


if __name__ == "__main__":
    A = load_file(str(HERE / "data" / "months_layers.safetensors"))
    rows = json.load(open(HERE / "data" / "months_layers.json"))
    tpl = np.array([r["template"] for r in rows]); res = np.array([r["result"] for r in rows])
    out = {"note": "per layer, per template; order = adjacent_ok of 12 (Isomap k=10); spread 0 tight, 1 random; p<0.05 = loop"}
    for key in sorted(A, key=lambda k: int(k[1:])):
        X = A[key].float().numpy()
        out[key] = {int(t): one(X[tpl == t], res[tpl == t]) for t in np.unique(tpl)}
        print(key, json.dumps(out[key]), flush=True)
        json.dump(out, open(HERE / "results.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Ls = [int(k[1:]) for k in out if k.startswith("h")]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for t in range(4):
        ax[0].plot(Ls, [out[f"h{L}"][t]["order"] for L in Ls], "o-", label=f"template {t}")
        ax[1].plot(Ls, [out[f"h{L}"][t]["spread"] for L in Ls], "o-")
        ax[2].plot(Ls, [out[f"h{L}"][t]["p_cluster_gauss"] for L in Ls], "o-")
    ax[0].set_title("order (adjacent months, of 12)"); ax[1].set_title("spread (0 = tight)")
    ax[2].set_title("loop p-value (cluster-Gaussian null)"); ax[2].axhline(.05, c="k", ls="--", lw=.8); ax[2].set_yscale("log")
    for a in ax: a.set_xlabel("hidden_states index (29 = causalab layer 28)")
    ax[0].legend(); fig.tight_layout(); fig.savefig(HERE / "figure.png", dpi=110)
    print("saved results.json, figure.png")
