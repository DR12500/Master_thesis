"""E49 · k-means on the inner states: does it find the days and months? CPU, Slurm only."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import silhouette_score

HERE = Path(__file__).resolve().parent
X = HERE.parent
E09 = X / "2026-11-21_E09_weekdays-layers/data"
KS = {"weekdays": 7, "months": 12}
RUNS = {("weekdays", 0): "2026-12-09_E26_step-swappable-pipeline/artifacts/weekdays_supervised/weekdays",
        ("weekdays", 1): "2026-12-03_E25_supervised-pipeline-wording1/artifacts/weekdays/weekdays",
        ("months", 0): "2026-11-21_E11_months-supervised-reproduction/artifacts/months",
        ("months", 1): "2026-12-03_E25_supervised-pipeline-wording1/artifacts/months/months"}
VAL = {"weekdays": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
       "months": "January February March April May June July August September October November December".split()}
rng = np.random.default_rng(0)


def match(g, y, K):
    T = np.zeros((K, K), int)
    np.add.at(T, (g, y), 1)
    a, b = linear_sum_assignment(-T)
    return dict(zip(a.tolist(), b.tolist())), T


def neighbours(centres, names, K):
    Z = PCA(2).fit_transform(centres)
    seq = [names[i] for i in np.argsort(np.arctan2(Z[:, 1], Z[:, 0]))]
    return int(sum((seq[(i + 1) % K] - seq[i]) % K in (1, K - 1) for i in range(K)))


def groups(Z, K, how, starts=100):
    if how == "ward":
        return AgglomerativeClustering(K).fit_predict(Z)
    return KMeans(K, n_init=starts, random_state=0).fit_predict(Z)


def score(H, g, meta, K, base):
    y, own = meta["result"], meta["own"]
    m, _ = match(g, y, K)
    hit = np.array([m[c] for c in g]) == y
    C = np.stack([H[g == c].mean(0) for c in range(K)])
    S = np.stack([H[y == c].mean(0) for c in range(K)])
    step = np.mean([np.linalg.norm(S[c] - S[(c + 1) % K]) for c in range(K)])
    dist = np.array([np.linalg.norm(C[c] - S[m[c]]) for c in range(K)]) / step
    names = [int(np.bincount(own[g == c], minlength=K).argmax()) for c in range(K)]
    distinct = len(set(names))
    rand = []
    for _ in range(500):
        q = rng.permutation(g)
        mm, _ = match(q, y, K)
        rand.append(np.mean([mm[c] for c in q] == y))
    r = {"n": len(y), "right group": float(hit.mean()), "right group, same questions of wording 0": float(hit[base].mean()) if base.any() else None,
         "random groups: mean, 95 %": [float(np.mean(rand)), float(np.quantile(rand, .95))], "centre distance: mean, max": [float(dist.mean()), float(dist.max())],
         "different names (own answer)": distinct, "order, names from own answer": neighbours(C, names, K) if distinct == K else None,
         "order, names from matching": neighbours(C, [m[c] for c in range(K)], K), "group sizes": np.bincount(g, minlength=K).tolist(),
         "ARI": {k: float(ari(meta[k], g)) for k in ("result", "own", "entity", "number", "template")}}
    r["good enough"] = bool(base.any() and hit[base].mean() >= .8 and distinct == K and r["order, names from own answer"] == K)
    return r


out = {}
for dom, K in KS.items():
    rows = json.load(open(E09 / f"{dom}.json"))
    meta = {k: np.array([r[k2] for r in rows]) for k, k2 in (("result", "result"), ("own", "pred_among_values"), ("entity", "entity"), ("number", "number"), ("template", "template"))}
    states = {m: load_file(str(E09 / f"{dom}_{m}.safetensors"))["h29"].float().numpy() for m in ["trained"] + [f"random{s}" for s in range(5)]}
    near = meta["number"] <= 7
    t = meta["template"]
    SETS = {"w0": (near & (t == 0), 0), "w1": (near & (t == 1), 0), "w2": (near & (t == 2), 0), "w0, more numbers": (t == 0, 0),
            "w0+w1, mixed": (near & (t < 2), 0), "w0+w1, wording subtracted": (near & (t < 2), 1), "w0+w1, more numbers, wording subtracted": (t < 2, 1),
            "w0+w1+w2, wording subtracted": (near & (t < 3), 1), "all four, mixed": (near, 0), "all four, wording subtracted": (near, 1)}
    out[dom] = {}
    for name, (sel, centre) in SETS.items():
        m = {k: v[sel] for k, v in meta.items()}
        base = (m["template"] == 0) & (m["number"] <= 7)
        res = {"model right": float((m["own"] == m["result"]).mean())}
        for model, full in states.items():
            H = full[sel].copy()
            if centre:
                for w in np.unique(m["template"]):
                    H[m["template"] == w] -= H[m["template"] == w].mean(0)
            Zfull = H - H.mean(0)
            if model != "trained":
                g = groups(PCA(10, random_state=0).fit_transform(H), K, "kmeans", 20)
                res.setdefault("untrained models, right group", []).append(float(np.mean([match(g, m["result"], K)[0][c] for c in g] == m["result"])))
                continue
            ways = {f"PCA {d} first": (PCA(d, random_state=0).fit_transform(H), "kmeans") for d in (10, 2, 3, 5, 20, 40)}
            ways["k-means first"] = (Zfull, "kmeans")
            ways["Ward, PCA 10"] = (ways["PCA 10 first"][0], "ward")
            G = {}
            for w, (Z, how) in ways.items():
                G[w] = groups(Z, K, how)
                res[w] = score(H, G[w], m, K, base)
            res["same groups: PCA 10 first vs. k-means first (ARI)"] = float(ari(G["PCA 10 first"], G["k-means first"]))
            Z = ways["PCA 10 first"][0]
            one = [KMeans(K, n_init=1, random_state=s).fit_predict(Z) for s in range(20)]
            acc = [float(np.mean([match(g, m["result"], K)[0][c] for c in g] == m["result"])) for g in one]
            res["single starts, right group: mean, sd"] = [float(np.mean(acc)), float(np.std(acc, ddof=1))]
            sil = {k: float(silhouette_score(Z, KMeans(k, n_init=20, random_state=0).fit_predict(Z))) for k in range(2, 17)}
            res["best number of groups (silhouette)"] = int(max(sil, key=sil.get))
            res["silhouette"] = sil
        out[dom][name] = res
        a, b = res["PCA 10 first"], res["k-means first"]
        f = lambda r: (f"right {r['right group']:.2f} (w0 {r['right group, same questions of wording 0'] or float('nan'):.2f}, random {r['random groups: mean, 95 %'][0]:.2f}) "  # noqa: E731
                       f"dist {r['centre distance: mean, max'][0]:.2f} names {r['different names (own answer)']} order {r['order, names from own answer']}/{r['order, names from matching']} "
                       f"ARI ans {r['ARI']['result']:.2f} start {r['ARI']['entity']:.2f} num {r['ARI']['number']:.2f} word {r['ARI']['template']:.2f} {'GOOD' if r['good enough'] else ''}")
        print(f"\n{dom} | {name} | n={a['n']} | model right {res['model right']:.2f} | untrained {np.mean(res['untrained models, right group']):.2f} | best K {res['best number of groups (silhouette)']}"
              f" | same groups {res['same groups: PCA 10 first vs. k-means first (ARI)']:.2f}\n   PCA first: {f(a)}\n   k-means first: {f(b)}\n   other PCA sizes: "
              + ", ".join(f"{d}: {res[f'PCA {d} first']['right group']:.2f}" for d in (2, 3, 5, 20, 40)) + f", Ward {res['Ward, PCA 10']['right group']:.2f}", flush=True)
    # outputs instead of inner states (wordings 0 and 1, 1 to 7 ahead)
    own_of = {r["prompt"]: r["pred_among_values"] for r in rows}
    for w in (0, 1):
        root = X / RUNS[dom, w]
        data = [d["input"] for d in json.load(open(root / "subspace/pca_k64/result/train_dataset.json"))]
        P = load_file(str(root / "output_manifold/per_example_output_dists.safetensors"))["dists"].float().clamp(min=0).numpy()
        info = {r["prompt"]: r for r in rows}
        m = {k: np.array([info[d["raw_input"]][k2] for d in data]) for k, k2 in (("result", "result"), ("own", "pred_among_values"), ("entity", "entity"), ("number", "number"), ("template", "template"))}
        assert (m["result"] == np.array([VAL[dom].index(d["result"]) for d in data])).all()
        H = np.sqrt(P)
        r = score(H, groups(H, K, "kmeans"), m, K, np.ones(len(data), bool))
        r["agrees with own answer"] = float(np.mean([match(groups(H, K, "kmeans"), m["own"], K)[0][c] for c in groups(H, K, "kmeans")] == m["own"]))
        out[dom][f"outputs, w{w}"] = r
        print(f"\n{dom} | OUTPUTS w{w} | right {r['right group']:.2f} | agrees with own answer {r['agrees with own answer']:.2f} | names {r['different names (own answer)']} order {r['order, names from own answer']} | dist {r['centre distance: mean, max'][0]:.2f}", flush=True)
    json.dump(out, open(HERE / "results.json", "w"), indent=1)
