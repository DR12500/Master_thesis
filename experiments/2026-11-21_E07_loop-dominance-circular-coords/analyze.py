"""E07 · Loop test that checks "one loop, and it is the main axis". Discussion: D007_1_1 (option b + c).

E04 showed: the top H1 bar alone also finds loops in the random model (grid of start word × offset).
Per set (E02 data, h29; each template alone + all templates centered), label-free:
  (b) dominance  = top H1 bar / 2nd H1 bar  (one loop, not many)
  (c) circular coordinate of the top bar (persistent cohomology, de Silva-style least squares on the
      Rips graph at eps = birth + 0.9·(death − birth)), then
      r2_circle = share of variance of PCA(10) explained linearly by (cos θ, sin θ)  (is the loop the main axis?)
Both vs. the cluster-Gaussian null of E04 (k = best silhouette) and vs. the random-init model on the same prompts.
Labels only for scoring: order of the answers along θ (adjacent_ok of K) and spread.
Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json, time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
HERE = Path(__file__).parent; X_ = HERE.parent
spec = importlib.util.spec_from_file_location("e04", X_ / "2026-11-21_E04_stronger-loop-null" / "analyze.py")
e04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e04)
a2 = e04.a2
from ripser import ripser  # noqa: E402  (pylib on sys.path via a2)
from safetensors.torch import load_file  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402
E02 = X_ / "2026-11-20_E02_unlabeled-loops"; P = 47; rng = e04.rng


def loop_stats(Z):
    Z = Z - Z.mean(0)
    r = ripser(Z, maxdim=1, coeff=P, do_cocycles=True)
    dg = r["dgms"][1]; life = dg[:, 1] - dg[:, 0]
    if len(dg) == 0: return dict(top=0.0, dom=1.0, r2=0.0), np.zeros(len(Z))
    o = np.argsort(life)[::-1]; i = o[0]; med = np.median(pdist(Z))
    dom = float(life[i] / life[o[1]]) if len(o) > 1 and life[o[1]] > 0 else 99.0
    birth, death = dg[i]; eps = birth + 0.9 * (death - birth)
    D = squareform(pdist(Z)); a, b = np.where(np.triu(D < eps, 1))
    z = {}
    for u, v, w in r["cocycles"][1][i]:
        w = int(w); w = w - P if w > P // 2 else w
        z[(u, v)] = w; z[(v, u)] = -w
    zv = np.array([z.get((u, v), 0) for u, v in zip(a, b)], float)
    m = len(a); B = coo_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[a, b])), shape=(m, len(Z)))
    f = lsqr(B, zv)[0]; th = 2 * np.pi * (f % 1.0)
    F = np.column_stack([np.ones(len(Z)), np.cos(th), np.sin(th)])
    res = Z - F @ np.linalg.lstsq(F, Z, rcond=None)[0]
    r2 = float(1 - (res ** 2).sum() / (Z ** 2).sum())
    return dict(top=float(life[i] / med), dom=dom, r2=r2), th


def nulls(Z, n):
    ks, _ = e04.best_k(Z)
    km = KMeans(n_clusters=ks, n_init=10, random_state=0).fit(Z); C, lab = km.cluster_centers_, km.labels_; off = Z - C[lab]
    out = [loop_stats(rng.multivariate_normal(C.mean(0), np.cov(C.T), size=ks)[lab] + off)[0] for _ in range(n)]
    return ks, {m: np.array([o[m] for o in out]) for m in ["top", "dom", "r2"]}


def run(X, res, K, n):
    Z = a2.prep(X); s, th = loop_stats(Z); ks, nl = nulls(Z, n)
    r = {"n": len(X), "k_sil": ks}
    for m in ["top", "dom", "r2"]:
        r[m] = round(s[m], 3); r[m + "_null_q95"] = round(float(np.quantile(nl[m], .95)), 3); r[m + "_p"] = e04.pval(s[m], nl[m])
    r["order_theta"] = a2.cyc_score(th, res, K)[0]; r["spread_theta"] = round(a2.spread(th, res, K), 3)
    r["pass_b_c"] = bool(r["dom_p"] < .05 and r["r2_p"] < .05)
    return r


if __name__ == "__main__":
    out = {"note": "top = top H1 bar/median dist; dom = top/2nd bar; r2 = variance explained by (cos θ, sin θ); p vs. cluster-Gaussian null; order_theta = adjacent_ok of K along θ (labels for scoring only)"}
    for name in ["weekdays", "weekdays_random", "months"]:
        A = load_file(str(E02 / "data" / f"{name}.safetensors"))["h29"].float().numpy()
        rows = json.load(open(E02 / "data" / f"{name}.json"))
        tpl = np.array([r["template"] for r in rows]); res = np.array([r["result"] for r in rows]); K = 12 if name == "months" else 7
        out[name] = {}
        for t in np.unique(tpl):
            t0 = time.time(); m = tpl == t
            out[name][f"template_{int(t)}"] = run(A[m], res[m], K, e04.N_SMALL)
            print(name, t, round(time.time() - t0), "s", json.dumps(out[name][f"template_{int(t)}"]), flush=True)
        Ac = A.copy()
        for t in np.unique(tpl): Ac[tpl == t] -= Ac[tpl == t].mean(0)
        t0 = time.time(); out[name]["centered"] = run(Ac, res, K, e04.N_BIG)
        print(name, "centered", round(time.time() - t0), "s", json.dumps(out[name]["centered"]), flush=True)
        json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
