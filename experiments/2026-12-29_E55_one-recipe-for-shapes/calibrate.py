"""E55 step 1 · Choose the settings on artificial shapes only (seed A), check on new ones (seed B). CPU, Slurm only."""
import json, os
from itertools import product
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from recipe import features, verdict
REPS = int(os.environ.get("REPS", 16))                               # REPS=1: short test, written to test.json
HERE = Path(__file__).parent; NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
CLASS = {"circle": "loop", "ellipse": "loop", "wavy circle": "loop", "straight": "line", "bent": "line", "S-shape": "line",
         "cloud": "neither", "disk": "neither", "sheet": "neither", "ball surface": "neither", "clumps": "neither"}
SIZES, NOISE = [49, 84, 150, 900], [0.1, 0.25, 0.5, 1.0]
GRID = [(d, g, k) for d, g, k in product([3, 5, 10], [0, 15, 20, 30], [3, 5, 10])]
LINE, LOOP = np.arange(.05, 1.01, .05), np.arange(.05, 1.01, .05); NAMES = ["loop", "line", "neither"]


def shape(kind, n, rng):
    c = CLASS[kind]
    u = rng.uniform(0, 1, n)
    if c != "neither" and rng.random() < .5:                       # half of the loops and lines: 7 to 12 clumps in equal steps
        m = rng.integers(7, 13); j = rng.permutation(np.arange(n) % m); u = (j / m) if c == "loop" else j / (m - 1)
    a = 2 * np.pi * u
    if kind == "circle": P = np.c_[np.cos(a), np.sin(a)]
    if kind == "ellipse": P = np.c_[np.cos(a), rng.uniform(.5, .9) * np.sin(a)]
    if kind == "wavy circle": w = rng.uniform(.2, .6); P = np.c_[np.cos(a), np.sin(a), w * np.cos(2 * a), w * np.sin(2 * a)]
    if kind == "straight": P = np.c_[u, 0 * u]
    if kind == "bent": b = rng.uniform(.5, 1.25) * np.pi * u; P = np.c_[np.cos(b), np.sin(b)]          # 90 to 225 degrees of a circle
    if kind == "S-shape": P = np.c_[2 * u, rng.uniform(.2, .5) * np.sin(2 * np.pi * u)]
    if kind == "cloud": P = rng.normal(size=(n, rng.integers(2, 6)))
    if kind == "disk": b = rng.uniform(0, 2 * np.pi, n); P = np.sqrt(u)[:, None] * np.c_[np.cos(b), np.sin(b)]
    if kind == "sheet": P = np.c_[u, rng.uniform(.5, 1) * rng.uniform(0, 1, n)]
    if kind == "ball surface": P = rng.normal(size=(n, 3)); P /= np.linalg.norm(P, axis=1, keepdims=True)
    if kind == "clumps": m = rng.integers(5, 13); P = rng.normal(size=(m, 5))[rng.permutation(np.arange(n) % m)]
    P = P - P.mean(0); return P / np.sqrt((P ** 2).sum(1).mean())


def sample(kind, n, noise, seed):
    rng = np.random.default_rng(seed); P = shape(kind, n, rng); D = 100
    Q = np.linalg.qr(rng.normal(size=(D, P.shape[1] + 8)))[0].T
    s = .8 ** np.arange(8); s = s * np.sqrt(noise / (s ** 2).sum())                                    # 8 noise directions, falling strength
    return P @ Q[:P.shape[1]] + (rng.normal(size=(n, 8)) * s) @ Q[P.shape[1]:] + rng.normal(size=(n, D)) * np.sqrt(.02 / D)


def one(kind, n, noise, seed):
    X = sample(kind, n, noise, seed); Z = PCA(10, random_state=0).fit_transform(X - X.mean(0))
    c = {}; return [features(None, d, g, k, Z=Z, cache=c)[:2] for d, g, k in GRID]


def run(base, reps, part=None):
    todo = [(c, n, s, base + 1000 * i + r) for i, (c, n, s) in enumerate(product(CLASS, SIZES, NOISE)) for r in range(reps if n < 900 else max(2, reps // 4))]
    if part is not None: todo = [t for t in todo if t[3] % 1000 % 2 == part]
    return todo, np.array(Parallel(n_jobs=NJ)(delayed(one)(*t) for t in todo))                        # cases x settings x 2


def shares(F, truth, a, b):
    v = np.array([verdict(e, s, a, b) for e, s in F]); return {c: float((v[truth == c] == c).mean()) for c in NAMES}


if __name__ == "__main__":
    P = os.environ.get("PART")                                                # A0, A1, B0, B1: one part of the full run; "merge": put them together
    if P and P != "merge":
        t, F = run(0 if P[0] == "A" else 10_000_000, REPS, int(P[1])); json.dump([t, F.tolist()], open(HERE / f"logs/part_{P}.json", "w")); print(f"part {P}: {len(t)} cases"); raise SystemExit(0)
    if P == "merge":
        g = lambda s: [sum(z, []) for z in zip(*(json.load(open(HERE / f"logs/part_{s}{i}.json")) for i in (0, 1)))]
        (A, FA), (B, FB) = g("A"), g("B"); FA, FB = np.array(FA), np.array(FB)
    else: (A, FA), (B, FB) = run(0, REPS), run(10_000_000, REPS)
    tA, tB = np.array([CLASS[t[0]] for t in A]), np.array([CLASS[t[0]] for t in B]); best = []
    for i, g in enumerate(GRID):
        c = [(float(np.mean(list(shares(FA[:, i], tA, a, b).values()))), float(a), float(b)) for a in LINE for b in LOOP]
        m = max(c); best.append((m[0], i, m[1], m[2]))
    kB, sB, nB = (np.array([t[j] for t in B]) for j in (0, 2, 1))
    low = np.array([t[2] <= .5 for t in B]); out = {"cases A": len(A), "cases B": len(B)}
    pick = {"recipe": max(b for b in best if GRID[b[1]][1] > 0), "without groups": max(b for b in best if GRID[b[1]][1] == 0)}
    for name, (acc, i, a, b) in pick.items():
        d, g, k = GRID[i]; r = {"pca": d, "groups": g, "neighbours": k, "limit line": round(a, 2), "limit loop": round(b, 2), "average share right, A": acc}
        r["B, noise up to 0.5"] = shares(FB[low, i], tB[low], a, b); r["B, all"] = shares(FB[:, i], tB, a, b)
        v = np.array([verdict(e, s, a, b) for e, s in FB[:, i]])
        r["B by shape"] = {c: {w: round(float((v[kB == c] == w).mean()), 2) for w in NAMES} for c in CLASS}
        r["B by noise"] = {str(s): shares(FB[sB == s][:, i], tB[sB == s], a, b) for s in NOISE}
        r["B by size"] = {str(n): shares(FB[(nB == n) & low][:, i], tB[(nB == n) & low], a, b) for n in SIZES}
        r["passes"] = min(r["B, noise up to 0.5"].values()) >= .80; out[name] = r
    out["all settings, A"] = [{"pca, groups, neighbours": GRID[i], "share": round(s, 3), "limits": [round(a, 2), round(b, 2)]} for s, i, a, b in sorted(best, reverse=True)]
    json.dump(out, open(HERE / ("frozen.json" if REPS == 16 else "test.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "all settings, A"}, indent=1)); print(*out["all settings, A"][:12], sep="\n")
