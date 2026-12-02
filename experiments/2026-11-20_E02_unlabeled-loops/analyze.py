"""E02 · Label-free loop detection on the collected activations (CPU). Discussion: D007.

Pipeline per dataset (NO labels): center → PCA(10) → (a) persistent homology H1 (ripser)
and (b) Isomap 2D → angle. Labels (result = answer, entity = start value) only for scoring.
Null: column-shuffled activations (N_PERM times).

Run: ~/Master_thesis/causalab/.venv/bin/python analyze.py [layer-index]   (default: chosen from check49)
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent / "2026-11-20_E01_unlabeled-weekdays-loop" / "pylib"))
from ripser import ripser  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402

D = HERE / "data"; rng = np.random.default_rng(0); N_PERM = 20
NAMES = {"weekdays": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
         "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]}


def pick_layer():
    """Use the hidden_states index that reproduces causalab's cached layer-28 features."""
    import torch
    a = load_file(str(D / "check49.safetensors"))
    cached = load_file(str(Path.home() / "causalab/artifacts/natural_domains_arithmetic/llama31_8b/weekdays/subspace/pca_k64/result/features/raw_features.safetensors"))["features"].float()
    cos = {k: float(torch.nn.functional.cosine_similarity(v, cached, dim=-1).mean()) for k, v in a.items()}
    best = max(cos, key=cos.get)
    return best, cos


def prep(X, d=10):
    return PCA(n_components=d, random_state=0).fit_transform(X - X.mean(0))


def h1_norm(Z):
    dg = ripser(Z, maxdim=1)["dgms"][1]
    life = np.sort(dg[:, 1] - dg[:, 0])[::-1] if len(dg) else np.zeros(1)
    return life / np.median(pdist(Z))


def cyc_score(angle, lab, K):
    means = np.array([np.angle(np.exp(1j * angle[lab == c]).mean()) for c in range(K)])
    order = list(np.argsort(means))
    return int(sum(((order[(i + 1) % K] - order[i]) % K) in (1, K - 1) for i in range(K))), order


def spread(angle, lab, K):
    return float(np.mean([1 - abs(np.exp(1j * angle[lab == c]).mean()) for c in range(K)]))


def run(name, key):
    X = load_file(str(D / f"{name}.safetensors"))[key].float().numpy()
    rows = json.load(open(D / f"{name}.json"))
    dom = "months" if name.startswith("months") else "weekdays"; K = len(NAMES[dom])
    lab = {v: np.array([r[v] for r in rows]) for v in ["result", "entity"]}
    acc = float(np.mean([r["pred_among_values"] == r["result"] for r in rows]))
    Z = prep(X)
    life = h1_norm(Z)
    null_top = np.array([h1_norm(prep(np.column_stack([rng.permutation(c) for c in X.T])))[0] for _ in range(N_PERM)])
    res = {"n": len(rows), "K": K, "model_accuracy": round(acc, 3),
           "h1": {"real_top3": [round(float(v), 3) for v in life[:3]],
                  "null_top_mean": round(float(null_top.mean()), 3), "null_top_max": round(float(null_top.max()), 3),
                  "real_top_above_all_nulls": bool(life[0] > null_top.max()),
                  "real_2nd_above_null_max": bool(len(life) > 1 and life[1] > null_top.max())},
           "isomap": {}, "pca2": {}}
    for k in [5, 10, 15, 20]:
        ang = np.arctan2(*Isomap(n_neighbors=k, n_components=2).fit_transform(Z).T[::-1])
        res["isomap"][k] = {v: {"adjacent_ok": cyc_score(ang, lab[v], K)[0], "of": K,
                                "spread": round(spread(ang, lab[v], K), 3)} for v in lab}
    ang = np.arctan2(*prep(X, 2).T[::-1])
    res["pca2"] = {v: {"adjacent_ok": cyc_score(ang, lab[v], K)[0], "of": K, "spread": round(spread(ang, lab[v], K), 3)} for v in lab}
    # null for the order score: same Isomap (k=10) on shuffled data
    Zs = prep(np.column_stack([rng.permutation(c) for c in X.T]))
    angs = np.arctan2(*Isomap(n_neighbors=10, n_components=2).fit_transform(Zs).T[::-1])
    res["isomap_null_k10_result_adjacent_ok"] = cyc_score(angs, lab["result"], K)[0]
    return res, Z, lab, K


if __name__ == "__main__":
    key, cos = (f"h{sys.argv[1]}", None) if len(sys.argv) > 1 else pick_layer()
    print("layer key:", key, "check49 cosines:", cos)
    out = {"layer_key": key, "check49_cos": cos}
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sets = ["weekdays", "months", "weekdays_random"]
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for j, name in enumerate(sets):
        r, Z, lab, K = run(name, key); out[name] = r
        print(name, json.dumps(r), flush=True)
        E = Isomap(n_neighbors=10, n_components=2).fit_transform(Z)
        sc = ax[0, j].scatter(E[:, 0], E[:, 1], c=lab["result"], cmap="hsv", s=12, vmin=0, vmax=K)
        ax[0, j].set_title(f"{name}: Isomap k=10\ncolour = answer (added after fitting)")
        dg = ripser(Z, maxdim=1)["dgms"][1] / np.median(pdist(Z))
        ax[1, j].scatter(dg[:, 0], dg[:, 1], s=10); m = dg.max() * 1.05 if len(dg) else 1
        ax[1, j].plot([0, m], [0, m], "k--", lw=.8)
        ax[1, j].set_title(f"{name}: H1 (normalised); null max = {r['h1']['null_top_max']}")
    fig.tight_layout(); fig.savefig(HERE / "figure.png", dpi=110)
    json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json, figure.png")
