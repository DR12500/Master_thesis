"""E14 · Synthetic check of the label-free loop test on known manifolds (CPU only). Discussion: D007_2_4.

The exposé plans to test the discovery stage on synthetic ground truth first (the "manifold zoo" of Bhalla et al. [9]:
circles, spheres, tori, Möbius strips, Swiss rolls, helices, disks, segments). The construction here is our own (the paper's
generator was not used): each manifold is sampled with n = 120 points (≈ one phrasing group in E02), placed in a random
3-D (or 4-D for the torus) subspace of R^256, plus
  - isotropic noise in all 256 directions, per-coordinate sd σ/√3 (σ relative to the manifold's RMS radius 1): σ = 0.05, 0.15, 0.3;
  - "superposition" background: Gaussian variance in 20 other random directions, total variance ρ × the manifold's: 0, 1, 3.
Extra case "grid of clusters": 7 × 14 tight clusters on a product grid (like start word × offset), the structure that fooled
the bar-length test in the random Llama model (E03/E04).
True number of loops (H1): circle 1, torus 2, Möbius 1, helix 0 (open), sphere/disk/segment/Swiss roll/grid 0.
Test (same as on Llama, E08): best-of-top-3 circle R²; null = 19 Gaussian clouds with the SAME covariance as the data
(there is no untrained model here); loop found if the data's R² beats all 19 (p = 0.05). 5 repetitions per condition.
Reported: share of repetitions with "loop found" per manifold × σ × ρ; for the circle also how well θ matches the true angle (PLV).
Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json, zlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent
_sp = importlib.util.spec_from_file_location("e08", X_ / "2026-11-21_E08_circle-r2-vs-random-model" / "analyze.py")
e8 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(e8)
from joblib import Parallel, delayed  # noqa: E402
N, D, NNULL, REPS = 120, 256, 19, 5
SIGMAS, RHOS = [0.05, 0.15, 0.3], [0, 1, 3]
TRUE_H1 = {"circle": 1, "torus": 2, "mobius": 1, "helix": 0, "sphere": 0, "disk": 0, "segment": 0, "swiss_roll": 0, "cluster_grid": 0}


def sample(name, rng):
    u, v = rng.uniform(0, 2 * np.pi, N), rng.uniform(-1, 1, N)
    if name == "circle": P = np.c_[np.cos(u), np.sin(u), 0 * u]
    elif name == "torus": P = np.c_[np.cos(u), np.sin(u), 0.6 * np.cos(np.pi * (v + 1)), 0.6 * np.sin(np.pi * (v + 1))]   # flat torus in 4-D
    elif name == "mobius": P = np.c_[(1 + .4 * v * np.cos(u / 2)) * np.cos(u), (1 + .4 * v * np.cos(u / 2)) * np.sin(u), .4 * v * np.sin(u / 2)]
    elif name == "helix": t = rng.uniform(0, 4 * np.pi, N); P = np.c_[np.cos(t), np.sin(t), t / (2 * np.pi)]
    elif name == "sphere": g = rng.normal(size=(N, 3)); P = g / np.linalg.norm(g, axis=1, keepdims=True)
    elif name == "disk": r = np.sqrt(rng.uniform(0, 1, N)); P = np.c_[r * np.cos(u), r * np.sin(u), 0 * u]
    elif name == "segment": P = np.c_[v, 0 * v, 0 * v]
    elif name == "swiss_roll": t = 1.5 * np.pi * (1 + 2 * rng.uniform(0, 1, N)); P = np.c_[t * np.cos(t), 3 * v, t * np.sin(t)] / 10
    elif name == "cluster_grid":
        a, b = rng.integers(0, 7, N), rng.integers(0, 14, N); P = np.c_[a / 6, b / 13, 0 * a] + rng.normal(0, .01, (N, 3))
    P = P - P.mean(0); P /= np.sqrt((P ** 2).sum(1).mean())
    return P, (u if name in ("circle", "mobius") else None)


def embed(P, sigma, rho, rng):
    Q = np.linalg.qr(rng.normal(size=(D, P.shape[1] + 20)))[0]
    X = P @ Q[:, :P.shape[1]].T
    if rho > 0: X += rng.normal(0, np.sqrt(rho / 20), (N, 20)) @ Q[:, P.shape[1]:].T
    return X + rng.normal(0, sigma / np.sqrt(3), (N, D))   # per-coordinate σ/√3: inside a 3-D subspace the noise RMS ≈ σ; in all 256 dims ≈ 9σ


def one(name, sigma, rho, rep):
    rng = np.random.default_rng(zlib.crc32(f"{name}|{sigma}|{rho}|{rep}".encode()))
    P, ang = sample(name, rng); X = embed(P, sigma, rho, rng)
    r2, th, _ = e8.best_loop(X)
    Xc = X - X.mean(0)   # Gaussian with exactly the data's sample covariance: G @ Xc / sqrt(N-1), G iid N(0,1) of shape (N, N)
    nul = np.array([e8.best_loop(rng.normal(size=(N, N)) @ Xc / np.sqrt(N - 1))[0] for _ in range(NNULL)])
    p = (1 + int((nul >= r2).sum())) / (1 + NNULL)
    out = {"manifold": name, "sigma": sigma, "rho": rho, "rep": rep, "r2": round(r2, 3), "null_max": round(float(nul.max()), 3), "p": round(p, 3), "loop": bool(p <= 0.05)}
    if ang is not None:
        out["plv_true_angle"] = round(float(max(abs(np.mean(np.exp(1j * (th - ang)))), abs(np.mean(np.exp(1j * (th + ang)))))), 3)
    return out


if __name__ == "__main__":
    jobs = [(m, s, r, k) for m in TRUE_H1 for s in SIGMAS for r in RHOS for k in range(REPS)]
    res = Parallel(n_jobs=4, backend="multiprocessing", verbose=5)(delayed(one)(*j) for j in jobs)
    summ = {}
    for m in TRUE_H1:
        summ[m] = {"true_loops": TRUE_H1[m]}
        for s in SIGMAS:
            for r in RHOS:
                rr = [x for x in res if x["manifold"] == m and x["sigma"] == s and x["rho"] == r]
                summ[m][f"sigma{s}_rho{r}"] = {"loop_rate": round(np.mean([x["loop"] for x in rr]), 2), "r2_mean": round(float(np.mean([x["r2"] for x in rr])), 3),
                                               "null_max_mean": round(float(np.mean([x["null_max"] for x in rr])), 3),
                                               **({"plv_mean": round(float(np.mean([x["plv_true_angle"] for x in rr])), 3)} if "plv_true_angle" in rr[0] else {})}
        print(m, json.dumps(summ[m]), flush=True)
    json.dump({"note": "loop_rate = share of 5 reps where R² beats all 19 same-covariance Gaussian nulls", "summary": summ, "runs": res}, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
