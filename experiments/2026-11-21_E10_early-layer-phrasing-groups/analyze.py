"""E10 · Find the phrasing groups in an early layer, then look for the circle at layer 29 (CPU). Discussion: D007_1_3.

E06 clustered at h29 and, for weekdays, cut the answer circle into pieces (k-means found the answers, not only the phrasings).
Fix 1 (main): cluster on an EARLY layer (hidden_states 4, 8, 12), where E05 shows no answer circle yet:
  PCA(10) of all prompts → k-means, k by best silhouette over 2..8. The early layer used = the one with the highest silhouette (label-free).
Fix 2 (fallback, computed in the same job, reported only if fix 1 fails): cluster at h29 with a coarser k
  (smallest k whose silhouette ≥ 0.9 × the best silhouette).
For each found group (≥ 30 prompts), at h29: Isomap order of the answers + spread (labels only for scoring), and E08's loop test
(best-of-top-3 circle R², trained vs. max of 5 random-init models on the same prompts).
Pre-set success criterion (weekdays): no phrasing is split (≥ 90 % of each phrasing in one group; merging phrasings is allowed) AND a group holding phrasing 0 or 1
has order ≥ 5/7 with the loop test passing. Template ids are used only for scoring (ARI, purity).
Data: E09 (same prompts as E02). Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent; DATA = X_ / "2026-11-21_E09_weekdays-layers" / "data"
_sp = importlib.util.spec_from_file_location("e08", X_ / "2026-11-21_E08_circle-r2-vs-random-model" / "analyze.py")
e8 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(e8); a2 = e8.a2
from safetensors.torch import load_file  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402
MODELS = ["trained"] + [f"random{s}" for s in range(5)]; EARLY = [4, 8, 12]


def km(Z, k): return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)


def sil_scan(Z): return {k: float(silhouette_score(Z, km(Z, k))) for k in range(2, 9)}


def iso(X, res, K):
    ang = np.arctan2(*Isomap(n_neighbors=10, n_components=2).fit_transform(a2.prep(X)).T[::-1])
    return a2.cyc_score(ang, res, K)[0], round(a2.spread(ang, res, K), 3)


def score_groups(cl, tpl, res, H, K):
    out = {"ari_vs_template": round(adjusted_rand_score(tpl, cl), 3), "groups": {}}
    for c in np.unique(cl):
        m = cl == c; counts = {int(t): int(np.sum(m & (tpl == t))) for t in np.unique(tpl)}
        g = {"n": int(m.sum()), "templates": counts, "purity": round(max(counts.values()) / m.sum(), 3)}
        if m.sum() >= 30:
            g["order"], g["spread"] = iso(H["trained"][m], res[m], K)
            r2 = {n: round(e8.best_loop(H[n][m])[0], 3) for n in MODELS}
            g["r2_trained"] = r2["trained"]; g["r2_random_max"] = max(r2[f"random{s}"] for s in range(5))
            g["loop_found"] = bool(g["r2_trained"] > g["r2_random_max"])
        out["groups"][int(c)] = g
    return out


def success(r, K):
    gs = [g for g in r["groups"].values() if "order" in g]
    T = {t for g in r["groups"].values() for t in g["templates"]}
    pure = all(max(g["templates"].get(t, 0) for g in r["groups"].values()) / sum(g["templates"].get(t, 0) for g in r["groups"].values()) >= 0.9 for t in T)
    hit = any(g["order"] >= (5 if K == 7 else 10) and g["loop_found"] and (g["templates"].get(0, 0) + g["templates"].get(1, 0)) / g["n"] >= 0.9 for g in gs)
    return {"no_phrasing_split": pure, "circle_in_phrasing_0or1_group": hit, "works": bool(pure and hit)}


if __name__ == "__main__":
    out = {"note": "fix1 = k-means on early layer (best silhouette among h4/h8/h12), circle at h29; fix2 = coarse k at h29; loop = trained circle R² > max of 5 random"}
    for c, K in [("weekdays", 7), ("months", 12)]:
        rows = json.load(open(DATA / f"{c}.json")); tpl = np.array([r["template"] for r in rows]); res = np.array([r["result"] for r in rows])
        A = {n: load_file(str(DATA / f"{c}_{n}.safetensors")) for n in MODELS}
        H = {n: A[n]["h29"].float().numpy() for n in MODELS}
        r = {"early_layers": {}}
        for L in EARLY:
            Z = a2.prep(A["trained"][f"h{L}"].float().numpy()); s = sil_scan(Z); k = max(s, key=s.get)
            r["early_layers"][L] = {"silhouette": {kk: round(v, 3) for kk, v in s.items()}, "k": k, "best_sil": round(s[k], 3),
                                    "ari_vs_template": round(adjusted_rand_score(tpl, km(Z, k)), 3)}
        Lb = max(EARLY, key=lambda L: r["early_layers"][L]["best_sil"])
        Z = a2.prep(A["trained"][f"h{Lb}"].float().numpy())
        r["fix1"] = {"layer": Lb, "k": r["early_layers"][Lb]["k"], **score_groups(km(Z, r["early_layers"][Lb]["k"]), tpl, res, H, K)}
        r["fix1"]["verdict"] = success(r["fix1"], K)
        print(c, "fix1", json.dumps(r["fix1"]), flush=True)
        Z = a2.prep(H["trained"]); s = sil_scan(Z); best = max(s.values()); kc = min(k for k, v in s.items() if v >= 0.9 * best)
        r["fix2"] = {"layer": 29, "silhouette": {k: round(v, 3) for k, v in s.items()}, "k": kc, **score_groups(km(Z, kc), tpl, res, H, K)}
        r["fix2"]["verdict"] = success(r["fix2"], K)
        print(c, "fix2", json.dumps(r["fix2"]), flush=True)
        out[c] = r; json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
