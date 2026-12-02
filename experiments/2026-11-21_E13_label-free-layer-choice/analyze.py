"""E13 · Label-free choice of the layer (CPU). Discussion: D007_2_3.

Problem (E09): the circle-R² loop test also passes on scattered early layers, so "earliest passing layer" picks wrong layers.
Idea: the answer circle, once formed, PERSISTS from layer to layer; accidental early loops don't.
Per concept × phrasing × layer (hidden_states 2..32, 29; E02 prompts; data from E09 + E12):
- loop test with 20 untrained models (p = (1 + #random ≥ trained)/21, pass if p < 0.05);
- θ_L = circle coordinate of the trained model's best loop; persistence between consecutive layers = phase-locking value
  PLV = max over orientation of |mean exp(i(θ_L ∓ θ_L'))| (1 = same loop coordinate up to rotation/reflection; ≈ 0.1 for unrelated angles).
Candidate rules (no labels):
  R1 = earliest layer from which the test passes on every later layer;
  R2 = earliest layer from which, on every later layer, the test passes AND PLV with the next layer ≥ 0.7.
Scored afterwards against the layer where the answer order appears (labels only for scoring: Isomap order ≥ K−1 of K on that
layer and all later ones). Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent; E09 = X_ / "2026-11-21_E09_weekdays-layers" / "data"; E12 = X_ / "2026-11-21_E12_more-random-seeds" / "data"
_sp = importlib.util.spec_from_file_location("e08", X_ / "2026-11-21_E08_circle-r2-vs-random-model" / "analyze.py")
e8 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(e8); a2 = e8.a2
from joblib import Parallel, delayed  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402
SEEDS = range(20); PLV_MIN = 0.7


def path(c, m): return (E09 if m == "trained" or int(m[6:]) < 5 else E12) / f"{c}_{m}.safetensors"


def plv(a, b): return float(max(abs(np.mean(np.exp(1j * (a - b)))), abs(np.mean(np.exp(1j * (a + b))))))


def iso_order(X, res, K):
    ang = np.arctan2(*Isomap(n_neighbors=10, n_components=2).fit_transform(a2.prep(X)).T[::-1])
    return a2.cyc_score(ang, res, K)[0]


def first_stable(Ls, ok):
    """earliest layer from which ok holds on it and every later layer (None if never)."""
    for i, L in enumerate(Ls):
        if all(ok[j] for j in range(i, len(Ls))): return L
    return None


def r2_only(X): return e8.best_loop(X)[0]


if __name__ == "__main__":
    out = {"note": "per concept × phrasing: per-layer p (20 random models), PLV to next layer, Isomap order (scoring only); rules R1/R2 vs. truth"}
    for c, K in [("weekdays", 7), ("months", 12)]:
        rows = json.load(open(E09 / f"{c}.json")); tpl = np.array([r["template"] for r in rows]); res = np.array([r["result"] for r in rows])
        A = {m: load_file(str(path(c, m))) for m in ["trained"] + [f"random{s}" for s in SEEDS]}
        Ls = sorted(int(k[1:]) for k in A["trained"]); out[c] = {}
        for t in np.unique(tpl):
            m = tpl == t; per = {}; th = {}
            for L in Ls:
                Xt = A["trained"][f"h{L}"].float().numpy()[m]
                r2t, th[L], _ = e8.best_loop(Xt)
                rnd = np.array(Parallel(n_jobs=4, backend="multiprocessing")(delayed(r2_only)(A[f"random{s}"][f"h{L}"].float().numpy()[m]) for s in SEEDS))
                p = (1 + int((rnd >= r2t).sum())) / 21
                per[L] = {"r2_trained": round(r2t, 3), "r2_random_max": round(float(rnd.max()), 3), "p": round(p, 3),
                          "pass": bool(p < 0.05), "order": iso_order(Xt, res[m], K)}
            for i, L in enumerate(Ls):
                per[L]["plv_next"] = round(plv(th[L], th[Ls[i + 1]]), 3) if i + 1 < len(Ls) else None
            ok1 = [per[L]["pass"] for L in Ls]
            ok2 = [per[L]["pass"] and (per[L]["plv_next"] is None or per[L]["plv_next"] >= PLV_MIN) for L in Ls]
            truth = first_stable(Ls, [per[L]["order"] >= K - 1 for L in Ls])
            out[c][int(t)] = {"R1": first_stable(Ls, ok1), "R2": first_stable(Ls, ok2), "truth_order_layer": truth,
                              "per_layer": {int(L): per[L] for L in Ls}}
            print(c, t, "R1", out[c][int(t)]["R1"], "R2", out[c][int(t)]["R2"], "truth", truth,
                  json.dumps({L: (per[L]["pass"], per[L]["plv_next"], per[L]["order"]) for L in Ls}), flush=True)
            json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
