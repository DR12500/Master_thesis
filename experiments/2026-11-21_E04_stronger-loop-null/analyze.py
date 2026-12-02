"""E04 · Stronger null for the H1 loop test. Discussion: D007_1_1 (split from D007).

Problem (E03): the column-shuffled null gives "loops" on the random model, because a few tight
clusters (start-word groups) also produce long H1 bars, and column shuffling destroys the clusters.

Here, per set (E02 data, h29; each template alone + all templates centered), the top H1 bar
(normalised by the median pairwise distance, as in E02/E03) is compared against:
  colshuffle    : old null (each column shuffled separately)
  cluster_gauss : label-free k-means clusters in PCA(10) space; keep each cluster's shape
                  (point offsets from its centre), redraw the centres from a Gaussian with the
                  centres' mean and covariance  -> same clusters, no circular arrangement
  cluster_perm  : same, but the centres' coordinates are shuffled column-wise among clusters
k = best silhouette over 3..20 (label-free), plus k = 5, 10, 15 as a sensitivity check.
p = (1 + #null >= real) / (1 + N). Loop counts as found if p < 0.05.
The random-init model on the same prompts is reported next to the trained one (reference null).
Labels are not used at all. Run via `sbatch analyze.sbatch` (never on the login node).
"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
E02 = HERE.parent / "2026-11-20_E02_unlabeled-loops"
sys.path.insert(0, str(E02))
import analyze as a2  # noqa: E402  (prep, h1_norm; adds ripser's pylib to sys.path)
from safetensors.torch import load_file  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402

rng = np.random.default_rng(0); KEY = "h29"
N_SMALL, N_BIG = 50, 20          # permutations for per-template sets / centered (all templates) sets


def top(Z):
    return float(a2.h1_norm(Z - Z.mean(0))[0])


def pval(real, null):
    return round(float((1 + np.sum(null >= real)) / (1 + len(null))), 3)


def cluster_nulls(Z, k, n):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
    C, lab = km.cluster_centers_, km.labels_
    off = Z - C[lab]
    g, p = [], []
    for _ in range(n):
        Cg = rng.multivariate_normal(C.mean(0), np.cov(C.T), size=k)
        g.append(top(Cg[lab] + off))
        Cp = np.column_stack([rng.permutation(c) for c in C.T])
        p.append(top(Cp[lab] + off))
    return np.array(g), np.array(p)


def best_k(Z):
    s = {k: silhouette_score(Z, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)) for k in range(3, 21)}
    return max(s, key=s.get), round(max(s.values()), 3)


def test(X, n):
    Z = a2.prep(X); real = top(Z)
    col = np.array([a2.h1_norm(a2.prep(np.column_stack([rng.permutation(c) for c in X.T])))[0] for _ in range(n)])
    ks, sil = best_k(Z)
    r = {"n": len(X), "real_top": round(real, 3), "k_silhouette": ks, "silhouette": sil,
         "colshuffle": {"null_max": round(float(col.max()), 3), "p": pval(real, col)}, "cluster": {}}
    for k in sorted({ks, 5, 10, 15}):
        g, p = cluster_nulls(Z, k, n)
        r["cluster"][k] = {"gauss_q95": round(float(np.quantile(g, .95)), 3), "gauss_p": pval(real, g),
                           "perm_q95": round(float(np.quantile(p, .95)), 3), "perm_p": pval(real, p)}
    c = r["cluster"][ks]
    r["loop_found"] = {"colshuffle": r["colshuffle"]["p"] < .05, "cluster_gauss": c["gauss_p"] < .05,
                       "cluster_perm": c["perm_p"] < .05,
                       "cluster_all_k": all(v["gauss_p"] < .05 and v["perm_p"] < .05 for v in r["cluster"].values())}
    return r


if __name__ == "__main__":
    out = {"note": "real_top = top H1 bar / median pairwise distance; p = (1+#null>=real)/(1+N); loop_found at p<0.05"}
    for name in ["weekdays", "weekdays_random", "months"]:
        X = load_file(str(E02 / "data" / f"{name}.safetensors"))[KEY].float().numpy()
        tpl = np.array([r["template"] for r in json.load(open(E02 / "data" / f"{name}.json"))])
        res = {}
        for t in np.unique(tpl):
            t0 = time.time(); res[f"template_{int(t)}"] = test(X[tpl == t], N_SMALL)
            print(name, t, round(time.time() - t0), "s", json.dumps(res[f"template_{int(t)}"]), flush=True)
        Xc = X.copy()
        for t in np.unique(tpl): Xc[tpl == t] -= Xc[tpl == t].mean(0)
        t0 = time.time(); res["centered"] = test(Xc, N_BIG)
        print(name, "centered", round(time.time() - t0), "s", json.dumps(res["centered"]), flush=True)
        out[name] = res
        json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
