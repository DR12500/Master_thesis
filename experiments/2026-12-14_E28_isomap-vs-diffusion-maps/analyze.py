"""E28: Isomap vs. diffusion maps for the label-free order. Plan and criteria: README.md. Run only via sbatch."""
import json, os, warnings
from itertools import combinations
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from safetensors.torch import load_file
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import connected_components
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
HERE = Path(__file__).parent; X_ = HERE.parent
E09 = X_ / "2026-11-21_E09_weekdays-layers/data"
E19 = X_ / "2026-11-21_E19_letters-ages-reproduction/artifacts/age/subspace/pca_k64/result"
KOF = {"weekdays": 7, "months": 12}; NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
NCOMP, K0, KS, NSUB, NPERM = 6, 10, (5, 10, 15, 20, 30), 200, 1000

def prep(X, d=10): return PCA(d, random_state=0).fit_transform(X - X.mean(0))

def diffmap(Z, k=K0, n=NCOMP):
    D = cdist(Z, Z); s = np.sort(D, 1)[:, k]
    W = np.exp(-D ** 2 / np.outer(s, s)); q = W.sum(1); W = W / np.outer(q, q)          # alpha = 1
    d = W.sum(1); w, V = np.linalg.eigh(W / np.sqrt(np.outer(d, d)))
    w, V = w[::-1], V[:, ::-1]; return (V / V[:, :1])[:, 1:n + 1] * w[1:n + 1]          # t = 1

def isomap(Z, k=K0, n=NCOMP): return Isomap(n_neighbors=k, n_components=n).fit_transform(Z)
def pca(Z, k=None, n=NCOMP): return Z[:, :n]
METHODS = {"isomap": isomap, "diffmap": diffmap, "pca": pca}

def angle_rank(Y):                                   # rank of the angle, spread evenly over the circle
    a = np.arctan2(Y[:, 1], Y[:, 0]); return 2 * np.pi * rankdata(a) / len(a)

def R(th, lab, K):
    ph = 2 * np.pi * lab / K
    return float(max(abs(np.exp(1j * (th - ph)).mean()), abs(np.exp(1j * (th + ph)).mean())))

def cyc(Y, lab, K):
    a = np.arctan2(Y[:, 1], Y[:, 0])
    o = np.argsort([np.angle(np.exp(1j * a[lab == c]).mean()) for c in range(K)])
    return int(sum((o[(i + 1) % K] - o[i]) % K in (1, K - 1) for i in range(K)))

def score(Y, lab, K):
    return R(angle_rank(Y), lab, K) if K else float(abs(spearmanr(Y[:, 0], lab)[0]))

def cell(name, Z, lab, start, K, Zrand):
    rng = np.random.default_rng(0); out = {"n": len(Z)}; n = len(Z)
    for m, f in METHODS.items():
        Y = f(Z); r = {"score": score(Y, lab, K), "start_score": score(Y, start, K)}
        r["perm_max_p"] = (1 + sum(score(Y, rng.permutation(lab), K) >= r["score"] for _ in range(NPERM))) / (NPERM + 1)
        if K:
            r["order_of_means"] = f"{cyc(Y[:, :2], lab, K)}/{K}"
            pairs = {f"{i+1}-{j+1}": score(Y[:, [i, j]], lab, K) for i, j in combinations(range(NCOMP), 2)}
            b = max(pairs, key=pairs.get); r["oracle_best_pair"] = [b, pairs[b]]
        if m != "pca": r["by_k"] = {k: score(f(Z, k), lab, K) for k in KS}
        if Zrand:
            YR = [f(z) for z in Zrand]; r["untrained_max"] = max(score(y, lab, K) for y in YR)
            r["untrained_oracle_max"] = max(score(y[:, [i, j]], lab, K) for y in YR for i, j in combinations(range(NCOMP), 2))
        out[m] = r; out[m]["_Y"] = Y[:, :2]
    out["knn_components"] = {k: int(connected_components(kneighbors_graph(Z, k), directed=False)[0]) for k in KS}
    sub = []
    for _ in range(NSUB):
        i = rng.choice(n, int(.8 * n), replace=False)
        sub.append([score(METHODS[m](Z[i]), lab[i], K) for m in METHODS])
    sub = np.array(sub); d = sub[:, 1] - sub[:, 0]
    for j, m in enumerate(METHODS): out[m]["subsample_2.5_50_97.5"] = np.percentile(sub[:, j], [2.5, 50, 97.5]).round(3).tolist()
    diff = out["diffmap"]["score"] - out["isomap"]["score"]
    share = float(max((d > 0).mean(), (d < 0).mean())); same = np.sign(np.median(d)) == np.sign(diff)
    out["diff_dm_minus_iso"] = diff; out["share_same_sign"] = share
    out["verdict"] = ("diffmap better" if diff > 0 else "isomap better") if abs(diff) >= .10 and share >= .95 and same else "no clear difference"
    thr = .80 if K else .95
    for m in METHODS: out[m]["found"] = bool(out[m]["score"] >= thr and out[m]["score"] > out[m].get("untrained_max", 0))
    return name, out

if __name__ == "__main__":
    jobs = []
    for c, K in KOF.items():
        rows = json.load(open(E09 / f"{c}.json")); g = lambda k: np.array([r[k] for r in rows])
        A = [load_file(str(E09 / f"{c}_{m}.safetensors"))["h29"].float().numpy() for m in ["trained"] + [f"random{s}" for s in range(5)]]
        for t in range(4):
            i = g("template") == t
            jobs.append((f"{c}_w{t}", prep(A[0][i]), g("result")[i], g("entity")[i], K, [prep(a[i]) for a in A[1:]]))
    X = load_file(str(E19 / "features/raw_features.safetensors"))["features"].float().numpy()
    rows = [r["input"] for r in json.load(open(E19 / "train_dataset.json"))]; assert len(rows) == len(X)
    jobs.append(("ages", prep(X), np.array([int(r["result"]) for r in rows]), np.array([int(r["entity"]) for r in rows]), None, None))
    res = dict(Parallel(n_jobs=NJ)(delayed(cell)(*j) for j in jobs))
    fig, ax = plt.subplots(3, len(jobs), figsize=(3 * len(jobs), 9))
    for j, (name, _, lab, _, K, _) in enumerate(jobs):
        for i, m in enumerate(METHODS):
            Y = res[name][m].pop("_Y"); ax[i, j].scatter(Y[:, 0], Y[:, 1], c=lab, s=12, cmap="hsv" if K else "viridis", vmax=K)
            ax[i, j].set_title(f"{name} {m}: {res[name][m]['score']:.2f}", fontsize=10); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    fig.tight_layout(); fig.savefig(HERE / "figure.png", dpi=90)
    json.dump(res, open(HERE / "results.json", "w"), indent=1)
    for n, r in res.items():
        print(f"\n{n} (n={r['n']}): {r['verdict']}  diff={r['diff_dm_minus_iso']:+.2f} same sign={r['share_same_sign']:.2f} knn comps={r['knn_components']}")
        for m in METHODS: print("  ", m, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r[m].items()}))
