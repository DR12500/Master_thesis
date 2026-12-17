"""E37 · Closed principal curve through all single points, no groups. CPU, Slurm only. Plan: README.md"""
import importlib.util
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
X_ = HERE.parent
spec = importlib.util.spec_from_file_location("e28", X_ / "2026-12-14_E28_isomap-vs-diffusion-maps" / "analyze.py")
e28 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e28)
GRID = np.linspace(0, 2 * np.pi, 360, endpoint=False)


def smooth(Z, th, kappa):
    W = np.exp(kappa * (np.cos(GRID[:, None] - th[None]) - 1))
    return (W @ Z) / W.sum(1, keepdims=True)


def by_length(C):
    """Re-sample the closed curve at equal steps of its own length."""
    P = np.vstack([C, C[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], len(C), endpoint=False)
    return np.stack([np.interp(t, s, P[:, j]) for j in range(P.shape[1])], 1)


def principal_curve(Z, th, kappa=5.0, steps=20):
    for _ in range(steps):
        C = by_length(smooth(Z, th, kappa))
        th = GRID[cdist(Z, C).argmin(1)]
    return by_length(smooth(Z, th, kappa)), th


def start(Z, how):
    Y = e28.pca(Z) if how == "pca" else e28.diffmap(Z, 10)
    return 2 * np.pi * rankdata(np.arctan2(Y[:, 1], Y[:, 0])) / len(Z)


def score(Z, C, th, lab, K):
    M = np.stack([Z[lab == c].mean(0) for c in range(K)])
    near = cdist(C, M).argmin(1)
    walk = [int(a) for a, b in zip(near, np.roll(near, 1)) if a != b]
    d = {(b - a) % K for a, b in zip(walk, walk[1:] + walk[:1])}
    right = len(walk) == K and (d == {1} or d == {K - 1})
    dist = cdist(M, C).min(1).mean() / np.linalg.norm(M - Z.mean(0), axis=1).mean()
    R = e28.R(2 * np.pi * rankdata(th) / len(th), lab, K)
    return {"walk_right": bool(right), "walk": walk, "visited": len(set(walk)), "distance": float(dist), "R": float(R)}


out = {}
for concept, K in (("weekdays", 7), ("months", 12)):
    rows = json.load(open(e28.E09 / f"{concept}.json"))
    g = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    acts = {m: load_file(str(e28.E09 / f"{concept}_{m}.safetensors"))["h29"].float().numpy()
            for m in ["trained"] + [f"random{s}" for s in range(5)]}
    for w in (0, 1, 2):
        i = (g("template") == w) & (g("number") <= 7)
        lab = g("result")[i]
        Zs = {m: e28.prep(a[i]) for m, a in acts.items()}
        Z, name = Zs["trained"], f"{concept}_w{w}"
        r = {}
        for how in ("pca", "diffmap"):
            C, th = principal_curve(Z, start(Z, how))
            q = score(Z, C, th, lab, K)
            q["kappa"] = {str(k): score(Z, *principal_curve(Z, start(Z, how), k), lab, K)["walk_right"] for k in (2.5, 10.0)}
            un = [score(z, *principal_curve(z, start(z, how)), lab, K) for m, z in Zs.items() if m != "trained"]
            q["untrained_walk_right"] = int(sum(u["walk_right"] for u in un))
            q["untrained_min_distance"] = float(min(u["distance"] for u in un))
            q["works"] = bool(q["walk_right"] and q["distance"] <= 0.5 and q["untrained_walk_right"] == 0)
            r[how] = q
        th0 = 2 * np.pi * lab / K
        r["upper_limit_true_order"] = score(Z, by_length(smooth(Z, th0, 5.0)), th0, lab, K)
        r["upper_limit_after_steps"] = score(Z, *principal_curve(Z, th0), lab, K)
        out[name] = r
        print(f"\n{name} (n={int(i.sum())})")
        for k, q in r.items():
            print(f"  {k:24s} walk right {str(q['walk_right']):5s} visited {q['visited']:2d}/{K} distance {q['distance']:.2f} "
                  f"R {q['R']:.2f}" + (f" | kappa {q['kappa']} | untrained right {q['untrained_walk_right']}/5, "
                  f"min distance {q['untrained_min_distance']:.2f} | WORKS {q['works']}" if "works" in q else ""))
            print("       walk:", q["walk"])
json.dump(out, open(HERE / "results.json", "w"), indent=1)
