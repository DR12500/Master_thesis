"""E55 step 2 · The frozen recipe, once, on the real concepts. Correct answers are used only in score(). CPU, Slurm only."""
import importlib.util, json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from safetensors.torch import load_file
from recipe import features, verdict
HERE = Path(__file__).parent; X_ = HERE.parent; NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
_s = importlib.util.spec_from_file_location("e28", X_ / "2026-12-14_E28_isomap-vs-diffusion-maps/analyze.py"); e28 = importlib.util.module_from_spec(_s); _s.loader.exec_module(e28)
E09, E12, E21, E48 = (X_ / p / "data" for p in ("2026-11-21_E09_weekdays-layers", "2026-11-21_E12_more-random-seeds", "2026-11-23_E21_corrected-loop-test", "2026-12-23_E48_other-wordings"))
KOF = {"weekdays": 7, "months": 12}; GOOD = {"weekdays": ["w0", "w1", "B", "E"], "months": ["w0", "w1", "B", "G"]}
TRUE = {"weekdays": "loop", "months": "loop", "ages": "line"}


def recipe(X, f, seed=0):
    e, s, Y = features(X, f["pca"], f["groups"], f["neighbours"], seed); return verdict(e, s, f["limit line"], f["limit loop"]), e, s, Y


def score(Y, lab, K):                                     # correct answers only here
    if K is None: return {"|rho|": round(float(abs(e28.spearmanr(Y[:, 0], lab)[0])), 3)}
    return {"R": round(e28.R(e28.angle_rank(Y), lab, K), 3), "neighbours right (averages)": f"{e28.cyc(Y, lab, K)} of {K}"}


def case(name, X, lab, K, f, subsets=100):
    v, e, s, Y = recipe(X, f); rng = np.random.default_rng(0); n = len(X)
    sub = Counter(recipe(X[rng.choice(n, int(.8 * n), replace=False)], f, i)[0] for i in range(subsets))
    return name, {"n": n, "verdict": v, "error of the repetition": round(e, 3), "spread of the radius": round(s, 3), "subsets": dict(sub), **score(Y, lab, K)}, Y


def untrained(c, s, rows, f):
    p = (E09 if s < 5 else E12 if s < 20 else E21) / f"{c}_random{s}.safetensors"
    return recipe(load_file(str(p))["h29"].float().numpy()[rows], f)[0]


if __name__ == "__main__":
    fz = json.load(open(HERE / "frozen.json"))
    if not fz["recipe"]["passes"]: sys.exit("step 1 failed: the real data are not touched")
    main, rest, rows0 = [], [], {}
    for c, K in KOF.items():
        r = json.load(open(E09 / f"{c}.json")); rows0[c] = np.array([q["template"] == 0 and q["number"] <= 7 for q in r])
        H = load_file(str(E09 / f"{c}_trained.safetensors"))["h29"].float().numpy(); y9 = np.array([q["result"] for q in r]); assert len(H) == len(r)
        w1 = np.array([q["template"] == 1 and q["number"] <= 7 for q in r]); main.append((c, H[rows0[c]], y9[rows0[c]], K))      # wording 1 is only in E09
        r = json.load(open(E48 / f"{c}.json")); B = load_file(str(E48 / f"{c}.safetensors"))["h29"].float().numpy()
        w, y = np.array([q["wording"] for q in r] + ["w1"] * int(w1.sum())), np.r_[[q["result"] for q in r], y9[w1]]; B = np.r_[B, H[w1]]; assert len(B) == len(w) == len(y)
        for t in dict.fromkeys(w): rest.append((f"{c} {t}", B[w == t], y[w == t], K))
        C = B.copy()
        for t in GOOD[c]: C[w == t] -= C[w == t].mean(0)
        m = np.isin(w, GOOD[c]); rest.append((f"{c} four good wordings", C[m], y[m], K))
    a = X_ / "2026-11-21_E19_letters-ages-reproduction/artifacts/age"; ds = [p for p in a.rglob("train_dataset.json") if len(json.load(open(p))) == 909][0]
    XA = load_file(str(a / "subspace/pca_k64/result/features/raw_features.safetensors"))["features"].float().numpy()
    yA = np.array([int(q["input"]["result"]) for q in json.load(open(ds))]); assert len(XA) == len(yA) == 909
    main.append(("ages", XA, yA, None)); out, keep = {}, {}
    for ver in ("recipe", "without groups"):
        f = fz[ver]; res = Parallel(n_jobs=NJ, backend="multiprocessing")(delayed(case)(*j, f) for j in main + rest)
        o = out[ver] = {"settings": {k: f[k] for k in ("pca", "groups", "neighbours", "limit line", "limit loop")}, "main": {}, "description": {}}
        for (n, r, Y), j in zip(res, main + rest):
            if n in TRUE:
                r["shape right"] = r["verdict"] == TRUE[n]; r["stable"] = r["subsets"].get(TRUE[n], 0) >= 80
                r["order right"] = r.get("R", 0) >= .80 or r.get("|rho|", 0) >= .95
                o["main"][n] = r; keep[f"{ver}|{n}"] = {"Y": Y.round(4).tolist(), "answer": j[2].tolist()}
            else: o["description"][n] = r
        for c in KOF:
            u = Counter(Parallel(n_jobs=NJ, backend="multiprocessing")(delayed(untrained)(c, s, rows0[c], f) for s in range(160)))
            o["main"][c]["160 untrained models"] = dict(u); o["main"][c]["learned"] = u["loop"] / 160 <= .05
        M = o["main"]; o["THE RECIPE WORKS (shape right and stable in all three)"] = all(M[c]["shape right"] and M[c]["stable"] for c in TRUE)
        o["WITH ORDER"] = o["THE RECIPE WORKS (shape right and stable in all three)"] and all(M[c]["order right"] for c in TRUE)
    json.dump(out, open(HERE / "results.json", "w"), indent=1); json.dump(keep, open(HERE / "logs/coordinates.json", "w"))
    print(json.dumps(out, indent=1))
