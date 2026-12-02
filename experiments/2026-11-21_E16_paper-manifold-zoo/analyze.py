"""E16 · Loop test on the synthetic manifold zoo, built as in Bhalla et al. [9] (CPU only). Discussion: D007_2_4.

Construction from the paper (arXiv 2604.28119, Sec. 4.2 + Appendix E "Synthetic Experiment Details", Table 4, Eqs. 12–13):
- 8 manifold types × 6 parameter variants = 48 instances (Table 4: circle, sphere, Clifford torus, Möbius, Swiss roll, helix, flat disk, segment);
- each instance normalised to zero mean and unit RMS norm, using a calibration sample of 50,000 points (Eq. 12);
- embedded in R^128 by its own random orthonormal frame V_i (QR of a Gaussian d × k_i matrix), no bias;
- each sample x = Σ_{i∈S} γ̃_i(θ_i) V_i + ε with |S| = L0 = 4 instances drawn uniformly without replacement from the 48, θ uniform,
  ε ~ N(0, (1e-5)² I) (Eq. 13; L0 = 4 is the paper's evaluation setting).
Gaps in the paper (Table 4 elides values / ranges), filled WITHOUT inventing new values:
- torus (R, r): only (2, 0.5), (2, 1), (3, 1) are listed → each used twice; Clifford torus = (R cos θ, R sin θ, r cos φ, r sin φ) (k = 4);
- Swiss roll (θ_max, h_max): only (2π, 1.5) and (4.5π, 6) listed → each used three times; θ and h ranges are not given → θ ∈ [0, θ_max], h ∈ [0, h_max];
- Möbius: t ∈ [−w, w], φ ∈ [0, 2π) (w read as the half-width); segment: t ∈ [0, length]; helix: θ ∈ [0, 6π] (3 turns), r = 1;
- "uniform on each manifold": sphere area-uniform, disk r ~ √U (as given), other types uniform in their parameters.
  (Sizes are removed by the normalisation anyway; only shape parameters matter.)
The paper has no loop test; it is our pipeline's test applied to this data. Candidate group = the samples in which instance i is active
(the ground-truth mask, i.e. an oracle for the grouping step), n = 120 of them per test (≈ one phrasing group in E02).
Two views: "pure" = only instance i's own contribution m_i; "mixed" = the full x (the 3 other active manifolds act as superposition).
Test (as E08/E14): best-of-top-3 circle R² vs. 19 Gaussian clouds with the same covariance; loop if R² beats all 19 (p = 0.05). 5 reps.
True loops (H1): circle 1, torus 2, Möbius 1, all other types 0. Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent
_sp = importlib.util.spec_from_file_location("e08", X_ / "2026-11-21_E08_circle-r2-vs-random-model" / "analyze.py")
e8 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(e8)
from joblib import Parallel, delayed  # noqa: E402
D, L0, SIG, NS, N, NNULL, REPS, NCAL = 128, 4, 1e-5, 30000, 120, 19, 5, 50000
SIZES = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
TRUE_H1 = {"circle": 1, "sphere": 0, "torus": 2, "mobius": 1, "swiss_roll": 0, "helix": 0, "disk": 0, "segment": 0}


def gamma(kind, p, n, rng):
    u = rng.uniform(0, 2 * np.pi, n)
    if kind == "circle": return np.c_[p * np.cos(u), p * np.sin(u)]
    if kind == "sphere": g = rng.normal(size=(n, 3)); return p * g / np.linalg.norm(g, axis=1, keepdims=True)
    if kind == "torus": R, r = p; v = rng.uniform(0, 2 * np.pi, n); return np.c_[R * np.cos(u), R * np.sin(u), r * np.cos(v), r * np.sin(v)]
    if kind == "mobius": t = rng.uniform(-p, p, n); return np.c_[(1 + t * np.cos(u / 2)) * np.cos(u), (1 + t * np.cos(u / 2)) * np.sin(u), t * np.sin(u / 2)]
    if kind == "swiss_roll": tm, hm = p; th = rng.uniform(0, tm, n); h = rng.uniform(0, hm, n); return np.c_[th * np.cos(th), h, th * np.sin(th)]
    if kind == "helix": th = rng.uniform(0, 6 * np.pi, n); return np.c_[np.cos(th), np.sin(th), p * th]
    if kind == "disk": r = p * np.sqrt(rng.uniform(0, 1, n)); return np.c_[r * np.cos(u), r * np.sin(u)]
    if kind == "segment": return rng.uniform(0, p, (n, 1))


PARAMS = {"circle": SIZES, "sphere": SIZES, "torus": [(2, .5), (2, 1), (3, 1)] * 2, "mobius": [0.2, 0.3, 0.5, 0.7, 1.0, 1.5],
          "swiss_roll": [(2 * np.pi, 1.5), (4.5 * np.pi, 6)] * 3, "helix": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "disk": SIZES, "segment": SIZES}


def build(seed=0):
    rng = np.random.default_rng(seed); inst = []
    for kind, ps in PARAMS.items():
        for j, p in enumerate(ps):
            cal = gamma(kind, p, NCAL, rng); mu = cal.mean(0); sd = np.sqrt(((cal - mu) ** 2).sum(1).mean())
            V = np.linalg.qr(rng.normal(size=(D, cal.shape[1])))[0].T          # k × D, orthonormal rows
            inst.append(dict(kind=kind, j=j, p=p, mu=mu, sd=sd, V=V))
    act = np.array([rng.choice(len(inst), L0, replace=False) for _ in range(NS)])
    M = np.zeros((len(inst), NS, D), np.float32); X = rng.normal(0, SIG, (NS, D))
    for i, ins in enumerate(inst):
        rows = np.where((act == i).any(1))[0]
        m = ((gamma(ins["kind"], ins["p"], len(rows), rng) - ins["mu"]) / ins["sd"]) @ ins["V"]
        M[i, rows] = m; X[rows] += m
    return inst, act, M, X


def test(Y, rng):
    r2 = e8.best_loop(Y)[0]; Yc = Y - Y.mean(0)
    nul = np.array([e8.best_loop(rng.normal(size=(len(Y), len(Y))) @ Yc / np.sqrt(len(Y) - 1))[0] for _ in range(NNULL)])
    return round(float(r2), 3), round(float(nul.max()), 3), bool((1 + int((nul >= r2).sum())) / (1 + NNULL) <= 0.05)


def one(i, rep):
    rng = np.random.default_rng(1000 * i + rep)
    rows = np.where((ACT == i).any(1))[0]; idx = rng.choice(rows, N, replace=False)
    out = {"inst": i, "kind": INST[i]["kind"], "variant": INST[i]["j"], "rep": rep}
    for view, Y in [("pure", M[i, idx].astype(float)), ("mixed", X[idx])]:
        out[view] = dict(zip(["r2", "null_max", "loop"], test(Y, rng)))
    return out


INST, ACT, M, X = build(0)

if __name__ == "__main__":
    print("instances", len(INST), "samples", NS, "active per instance ≈", int((ACT == 0).any(1).sum()), flush=True)
    res = Parallel(n_jobs=4, backend="multiprocessing", verbose=5)(delayed(one)(i, r) for i in range(len(INST)) for r in range(REPS))
    summ = {}
    for k in TRUE_H1:
        rr = [x for x in res if x["kind"] == k]
        summ[k] = {"true_loops": TRUE_H1[k], "n_tests": len(rr)}
        for view in ["pure", "mixed"]:
            summ[k][view] = {"loop_rate": round(float(np.mean([x[view]["loop"] for x in rr])), 2),
                             "r2_mean": round(float(np.mean([x[view]["r2"] for x in rr])), 3),
                             "null_max_mean": round(float(np.mean([x[view]["null_max"] for x in rr])), 3),
                             "loop_rate_per_variant": [round(float(np.mean([x[view]["loop"] for x in rr if x["variant"] == j])), 2) for j in range(6)]}
        print(k, json.dumps(summ[k]), flush=True)
    json.dump({"note": "loop_rate = share of tests where circle R² beats all 19 same-covariance Gaussian nulls; pure = m_i only, mixed = x (L0 = 4)",
               "summary": summ, "runs": res}, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
