"""E49 check after the review · (A) is the split of a day really at Sunday / December? (B) do more wordings help, over PCA sizes and seeds? CPU, Slurm only."""
import json
from pathlib import Path

import numpy as np
from cluster_lib import match
from joblib import Parallel, delayed
from safetensors.torch import load_file
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari

HERE = Path(__file__).resolve().parent
X = HERE.parent
rng = np.random.default_rng(0)
GOOD = {"weekdays": (7, ["B", "E"]), "months": (12, ["B", "G"])}


def km(Z, k, seed=0):
    return KMeans(k, n_init=100, random_state=seed).fit_predict(Z)


out = {}
for dom, (K, extra) in GOOD.items():
    a = json.load(open(X / f"2026-11-21_E09_weekdays-layers/data/{dom}.json"))
    A = load_file(str(X / f"2026-11-21_E09_weekdays-layers/data/{dom}_trained.safetensors"))["h29"].float().numpy()
    b = json.load(open(X / f"2026-12-23_E48_other-wordings/data/{dom}.json"))
    B = load_file(str(X / f"2026-12-23_E48_other-wordings/data/{dom}.safetensors"))["h29"].float().numpy()
    pts = [(h, r["result"], r["entity"], r["number"], f"w{r['template']}") for r, h in zip(a, A) if r["template"] < 2 and r["number"] <= 7]
    pts += [(h, r["result"], r["entity"], r["number"], r["wording"]) for r, h in zip(b, B) if r["wording"] in extra]
    H, y, ent, num, w = (np.array(v) for v in zip(*pts))
    for k in np.unique(w):
        H[w == k] -= H[w == k].mean(0)
    sets = {"one wording": ["w0"], "two": ["w0", "w1"], "four": ["w0", "w1"] + extra}
    out[dom] = {}

    # A: every possible place of the week (year) boundary; 0 = the real one (Sunday to Monday, December to January)
    for sname in ("one wording", "four"):
        s = np.isin(w, sets[sname])
        n_cls = len(np.unique(ent[s] + num[s]))
        for way, Z in {"PCA first": PCA(10, random_state=0).fit_transform(H[s]), "k-means first": H[s] - H[s].mean(0)}.items():
            g = km(Z, n_cls)
            cut = [float(ari(y[s] * 2 + (((ent[s] - c) % K + num[s]) >= K), g)) for c in range(K)]
            late = ((ent[s] + num[s]) >= K).astype(int)
            rnd = []
            for _ in range(500):
                q = np.zeros(s.sum(), int)
                for d in range(K):
                    i = np.flatnonzero(y[s] == d)
                    q[i] = rng.permutation(late[i])
                rnd.append(ari(y[s] * 2 + q, g))
            r = {"groups": n_cls, "answer alone": float(ari(y[s], g)), "cut at each place (0 = real)": cut, "small or large number": float(ari(y[s] * 2 + (num[s] > 3), g)),
                 "random split, same sizes: mean, 99th percentile": [float(np.mean(rnd)), float(np.percentile(rnd, 99))]}
            out[dom][f"A {sname}, {way}"] = r
            print(f"{dom} A {sname:12s} {way:14s} K={n_cls} answer alone {r['answer alone']:.2f} | real cut {cut[0]:.2f}, others {' '.join(f'{c:.2f}' for c in cut[1:])} | small/large number {r['small or large number']:.2f} | random {np.mean(rnd):.2f} (99 %: {np.percentile(rnd, 99):.2f})", flush=True)

    # B: share of wording 0 in the right group, 20 seeds
    for sname, ws in sets.items():
        s = np.isin(w, ws)
        base = w[s] == "w0"

        def share(Z, seed):
            g = km(Z, K, seed)
            m, _ = match(g, y[s], K)
            return float((np.array([m[c] for c in g]) == y[s])[base].mean())

        for d in (3, 5, 10, 20, 40, 0):
            Z = PCA(d, random_state=0).fit_transform(H[s]) if d else H[s] - H[s].mean(0)
            v = Parallel(n_jobs=4)(delayed(share)(Z, sd) for sd in range(20 if d else 5))
            out[dom][f"B {sname}, {f'PCA {d}' if d else 'k-means first'}"] = v
            print(f"{dom} B {sname:12s} {f'PCA {d}' if d else 'k-means first':14s} median {np.median(v):.2f} (min {min(v):.2f}, max {max(v):.2f})", flush=True)
    json.dump(out, open(HERE / "results_check_review.json", "w"), indent=1)
