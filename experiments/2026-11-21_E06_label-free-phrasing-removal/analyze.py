"""E06 · Remove the phrasing effect without its label (CPU). Discussion: D007_1_3.

E03 centered per template using the template id. Here the phrasing groups are found unsupervised:
PCA(10) of all prompts → k-means, k by best silhouette over 2..8. Then (a) center per found cluster and
(b) each found cluster alone; rerun the label-free loop test of D007_1_1/E04 (column-shuffle + cluster-preserving
nulls) and the Isomap (k=10) order score. Template ids and answers are used only for scoring (ARI, order).
Data: E02 (h29): weekdays, months, weekdays_random. Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent
spec = importlib.util.spec_from_file_location("e04", X_ / "2026-11-21_E04_stronger-loop-null" / "analyze.py")
e04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e04)
a2 = e04.a2
from safetensors.torch import load_file  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402
E02 = X_ / "2026-11-20_E02_unlabeled-loops"


def order(X, res, K):
    ang = np.arctan2(*Isomap(n_neighbors=10, n_components=2).fit_transform(a2.prep(X)).T[::-1])
    return a2.cyc_score(ang, res, K)[0], round(a2.spread(ang, res, K), 3)


if __name__ == "__main__":
    out = {"note": "phr_k = k-means clusters (silhouette 2..8) on PCA(10) of all prompts; ARI vs. true template; loop test = E04 test()"}
    for name in ["weekdays", "months", "weekdays_random"]:
        X = load_file(str(E02 / "data" / f"{name}.safetensors"))["h29"].float().numpy()
        rows = json.load(open(E02 / "data" / f"{name}.json"))
        tpl = np.array([r["template"] for r in rows]); res = np.array([r["result"] for r in rows])
        K = 12 if name == "months" else 7
        Z = a2.prep(X)
        sil = {k: silhouette_score(Z, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)) for k in range(2, 9)}
        kp = max(sil, key=sil.get); cl = KMeans(n_clusters=kp, n_init=10, random_state=0).fit_predict(Z)
        r = {"phr_k": kp, "silhouette": {k: round(v, 3) for k, v in sil.items()},
             "ari_vs_template": round(adjusted_rand_score(tpl, cl), 3),
             "ari_k4_vs_template": round(adjusted_rand_score(tpl, KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(Z)), 3),
             "crosstab": {int(c): {int(t): int(np.sum((cl == c) & (tpl == t))) for t in np.unique(tpl)} for c in np.unique(cl)}}
        Xc = X.copy()
        for c in np.unique(cl): Xc[cl == c] -= Xc[cl == c].mean(0)
        r["centered"] = e04.test(Xc, e04.N_BIG); r["centered"]["order"] = order(Xc, res, K)
        r["per_cluster"] = {}
        for c in np.unique(cl):
            m = cl == c
            if m.sum() < 30: r["per_cluster"][int(c)] = {"n": int(m.sum()), "skipped": "too small"}; continue
            t = e04.test(X[m], e04.N_SMALL if m.sum() <= 200 else e04.N_BIG); t["order"] = order(X[m], res[m], K)
            r["per_cluster"][int(c)] = t
        out[name] = r
        print(name, json.dumps(r), flush=True)
        json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
