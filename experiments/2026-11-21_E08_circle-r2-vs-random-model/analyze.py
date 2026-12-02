"""E08 · Loop test = R² of the loop's circle, trained vs. random-init models. Discussion: D007_1_1.

Per concept × template × model (label-free): PCA(10) → persistent cohomology (Z/47) → circular coordinate θ
for each of the top-3 H1 bars → R² = variance explained by (cos θ, sin θ); keep the bar with the highest R².
Null = the 5 random-init models on the same prompts. Loop found if trained R² > max of the random R²s.
Also 20 bootstrap subsamples (80 %) for trained and random seed 0 (spread of R²), and R² vs. number of prompts.
Labels only for scoring: order of the answers along θ (adjacent_ok of K) and spread.
Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json, time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.spatial.distance import pdist, squareform
HERE = Path(__file__).parent; X_ = HERE.parent
spec = importlib.util.spec_from_file_location("e04", X_ / "2026-11-21_E04_stronger-loop-null" / "analyze.py")
e04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e04); a2 = e04.a2
from ripser import ripser  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
P = 47; rng = np.random.default_rng(0); N_BOOT = 20


def circ(Z, D, dg, coc, i):
    birth, death = dg[i]; eps = birth + 0.9 * (death - birth)
    a, b = np.where(np.triu(D < eps, 1)); z = {}
    for u, v, w in coc[i]:
        w = int(w); w = w - P if w > P // 2 else w; z[(u, v)] = w; z[(v, u)] = -w
    zv = np.array([z.get((u, v), 0) for u, v in zip(a, b)], float); m = len(a)
    B = coo_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[a, b])), shape=(m, len(Z)))
    th = 2 * np.pi * (lsqr(B, zv)[0] % 1.0)
    F = np.column_stack([np.ones(len(Z)), np.cos(th), np.sin(th)])
    res = Z - F @ np.linalg.lstsq(F, Z, rcond=None)[0]
    return float(1 - (res ** 2).sum() / (Z ** 2).sum()), th


def best_loop(X):
    Z = a2.prep(X); Z = Z - Z.mean(0); D = squareform(pdist(Z))
    r = ripser(Z, maxdim=1, coeff=P, do_cocycles=True); dg = r["dgms"][1]
    if len(dg) == 0: return 0.0, np.zeros(len(Z)), -1
    o = np.argsort(dg[:, 1] - dg[:, 0])[::-1][:3]
    fits = [circ(Z, D, dg, r["cocycles"][1], i) for i in o]
    j = int(np.argmax([f[0] for f in fits])); return fits[j][0], fits[j][1], j


if __name__ == "__main__":
    out = {"note": "r2 = best of top-3 H1 bars; bar_rank 0 = longest; loop_found = trained r2 > max random r2; order = adjacent_ok of K along θ"}
    for c, K in [("weekdays", 7), ("months", 12)]:
        rows = json.load(open(HERE / "data" / f"{c}.json")); tpl = np.array([r["template"] for r in rows]); res = np.array([r["result"] for r in rows])
        A = {m: load_file(str(HERE / "data" / f"{c}_{m}.safetensors"))["h29"].float().numpy() for m in ["trained"] + [f"random{s}" for s in range(5)]}
        out[c] = {"model_accuracy": round(float(np.mean([r["pred_among_values"] == r["result"] for r in rows])), 3)}
        for t in np.unique(tpl):
            t0 = time.time(); m = tpl == t; r = {"n": int(m.sum())}
            for name, X in A.items():
                r2, th, j = best_loop(X[m])
                r[name] = {"r2": round(r2, 3), "bar_rank": j, "order": a2.cyc_score(th, res[m], K)[0], "spread": round(a2.spread(th, res[m], K), 3)}
            rnd = [r[f"random{s}"]["r2"] for s in range(5)]
            r["random_r2_max"] = max(rnd); r["loop_found"] = bool(r["trained"]["r2"] > max(rnd))
            for name in ["trained", "random0"]:
                bs = []
                for _ in range(N_BOOT):
                    idx = rng.choice(m.sum(), int(.8 * m.sum()), replace=False); bs.append(best_loop(A[name][m][idx])[0])
                r[name]["r2_boot_mean"], r[name]["r2_boot_sd"] = round(float(np.mean(bs)), 3), round(float(np.std(bs)), 3)
            r["r2_vs_n_trained"] = {}
            for n in [50, 100, 150, int(m.sum())]:
                idx = rng.choice(m.sum(), min(n, m.sum()), replace=False)
                r["r2_vs_n_trained"][n] = round(best_loop(A["trained"][m][idx])[0], 3)
            out[c][f"template_{int(t)}"] = r
            print(c, t, round(time.time() - t0), "s", json.dumps(r), flush=True)
            json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
