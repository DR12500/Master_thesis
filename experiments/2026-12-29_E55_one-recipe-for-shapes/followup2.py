"""E55 check 2 · A2: perfect shape with the size the averages have in their main plane + real scatter. D: artificial shapes that bend through many directions. CPU, Slurm only."""
import json, os
from collections import Counter
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import brentq
from sklearn.decomposition import PCA
from followup import draw, load
from recipe import features, verdict
HERE = Path(__file__).parent; NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))


def bent(kind, n, noise, seed):
    """Loop: cos/sin of 1 to 5 turns. Line: cos of 1 to 10 half turns. Strengths fall evenly so that the two strongest directions hold 30 to 50 %."""
    rng = np.random.default_rng(seed); u = rng.uniform(0, 1, n); share = rng.uniform(.3, .5); J = 5 if kind == "loop" else 10
    if rng.random() < .5: m = rng.integers(7, 13); j = rng.permutation(np.arange(n) % m); u = j / m if kind == "loop" else j / (m - 1)       # half of them in clumps, as in step 1
    top = lambda r: (r ** np.arange(J))[:1 if kind == "loop" else 2].sum() / (r ** np.arange(J)).sum() - share
    w = brentq(top, 1e-6, 1.0) ** np.arange(J); w = np.sqrt(w / w.sum())
    P = np.concatenate([[w[i] * np.cos(2 * np.pi * (i + 1) * u), w[i] * np.sin(2 * np.pi * (i + 1) * u)] for i in range(J)]).T if kind == "loop" else np.sqrt(2) * w * np.cos(np.pi * np.outer(u, np.arange(1, J + 1)))
    P = P - P.mean(0); P /= np.sqrt((P ** 2).sum(1).mean()); s = .8 ** np.arange(8); s = s * np.sqrt(noise / (s ** 2).sum())
    Q = np.linalg.qr(rng.normal(size=(100, P.shape[1] + 8)))[0].T
    return P @ Q[:P.shape[1]] + (rng.normal(size=(n, 8)) * s) @ Q[P.shape[1]:] + rng.normal(size=(n, 100)) * np.sqrt(.02 / 100), float(PCA(2).fit(P).explained_variance_ratio_.sum())


def one(kind, n, noise, seed, f):
    X, top = bent(kind, n, noise, seed); e, s, _ = features(X, f["pca"], f["groups"], f["neighbours"], seed); return verdict(e, s, f["limit line"], f["limit loop"]), e, s, top


def summary(r): return {**Counter(x[0] for x in r), "median error of the repetition": round(float(np.median([x[1] for x in r])), 2), "median spread of the radius": round(float(np.median([x[2] for x in r])), 2)}


if __name__ == "__main__":
    fz = json.load(open(HERE / "frozen.json")); out = {"A2": {}, "D": {}}; run = Parallel(n_jobs=NJ, backend="multiprocessing")
    for c, (X, y, K) in load().items():
        Z = PCA(10, random_state=0).fit_transform(X - X.mean(0)); M = np.array([Z[y == v].mean(0) for v in y]); E = Z - M; p = PCA(2).fit(M)
        P = np.c_[np.cos(2 * np.pi * y / K), np.sin(2 * np.pi * y / K)] if K else np.c_[y - y.mean(), 0 * y].astype(float)
        v2 = (M ** 2).sum(1).mean() * p.explained_variance_ratio_.sum(); P = P - P.mean(0); P *= np.sqrt(v2 / (P ** 2).sum(1).mean())
        out["A2"][c] = {"right shape": "loop" if K else "line", "scatter / averages in their main plane (variance)": round(float((E ** 2).sum(1).mean() / v2), 2),
                        **{ver: summary(run(delayed(draw)(P @ p.components_, E, fz[ver], i) for i in range(100))) for ver in ("recipe", "without groups")}}
    for kind in ("loop", "line"):
        for n in (84, 900):
            for noise in (.1, .3):
                o = out["D"][f"bent {kind}, {n} points, noise {noise}"] = {}
                for ver in ("recipe", "without groups"):
                    r = run(delayed(one)(kind, n, noise, i, fz[ver]) for i in range(100)); o[ver] = summary(r); o["variance in the two strongest directions (median)"] = round(float(np.median([x[3] for x in r])), 2)
    json.dump(out, open(HERE / "results_followup2.json", "w"), indent=1)
    for a in out:
        for b, v in out[a].items(): print(a, b, json.dumps(v))
