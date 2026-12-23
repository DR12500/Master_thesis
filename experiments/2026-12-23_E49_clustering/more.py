"""E49 follow-up · more good wordings, more groups than names, and 'count passes Sunday'. CPU, Slurm only."""
import json
from pathlib import Path

import numpy as np
from cluster_lib import match, neighbours
from safetensors.torch import load_file
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari

HERE = Path(__file__).resolve().parent
X = HERE.parent
rng = np.random.default_rng(0)
GOOD = {"weekdays": (7, ["B", "E"], [7, 10, 14, 21, 28]), "months": (12, ["B", "G"], [12, 18, 24, 36])}


def pure(g, y):
    return float(sum(np.bincount(y[g == c]).max() for c in np.unique(g)) / len(y))


out = {}
for dom, (K, extra, Ks) in GOOD.items():
    a = json.load(open(X / f"2026-11-21_E09_weekdays-layers/data/{dom}.json"))
    A = load_file(str(X / f"2026-11-21_E09_weekdays-layers/data/{dom}_trained.safetensors"))["h29"].float().numpy()
    b = json.load(open(X / f"2026-12-23_E48_other-wordings/data/{dom}.json"))
    B = load_file(str(X / f"2026-12-23_E48_other-wordings/data/{dom}.safetensors"))["h29"].float().numpy()
    pts = [(h, r["result"], r["pred_among_values"], r["entity"], r["number"], f"w{r['template']}") for r, h in zip(a, A) if r["template"] < 2 and r["number"] <= 7]
    pts += [(h, r["result"], r["own"], r["entity"], r["number"], r["wording"]) for r, h in zip(b, B) if r["wording"] in extra]
    H, y, own, ent, num, w = (np.array(v) for v in zip(*pts))
    raw = H.copy()
    for k in np.unique(w):
        H[w == k] -= H[w == k].mean(0)
    passed = (ent + num >= K).astype(int)
    out[dom] = {}
    for name, ws in {"w0": ["w0"], "w0+w1": ["w0", "w1"], "four good wordings": ["w0", "w1"] + extra, "four, mixed (not subtracted)": ["w0", "w1"] + extra}.items():
        s = np.isin(w, ws)
        Hs, ys, os_, ps, base = (raw if "mixed" in name else H)[s], y[s], own[s], passed[s], w[s] == "w0"
        r = {"n": int(s.sum()), "model right": float((os_ == ys).mean())}
        for way, Z in {"PCA first": PCA(10, random_state=0).fit_transform(Hs), "k-means first": Hs - Hs.mean(0)}.items():
            q = {}
            for k in Ks:
                g = KMeans(k, n_init=100, random_state=0).fit_predict(Z)
                d = {"pure": pure(g, ys), "pure, random groups": float(np.mean([pure(rng.permutation(g), ys) for _ in range(200)])), "ARI answer": float(ari(ys, g)),
                     "ARI answer x passed": float(ari(ys * 2 + ps, g)), "ARI start": float(ari(ent[s], g)), "ARI number": float(ari(num[s], g)), "ARI wording": float(ari(w[s], g))}
                if k == K:
                    m, _ = match(g, ys, K)
                    hit = np.array([m[c] for c in g]) == ys
                    names = [int(np.bincount(os_[g == c], minlength=K).argmax()) for c in range(K)]
                    C = np.stack([Hs[g == c].mean(0) for c in range(K)])
                    d |= {"right group": float(hit.mean()), "right group, wording 0": float(hit[base].mean()), "different names": len(set(names)),
                          "order": neighbours(C, names, K) if len(set(names)) == K else None}
                q[k] = d
            r[way] = q
            d = q[K]
            print(f"\n{dom} | {name} | {way} | n={r['n']} | model right {r['model right']:.2f} | right group {d['right group']:.2f} (wording 0: {d['right group, wording 0']:.2f}) names {d['different names']} order {d['order']}")
            for k, d in q.items():
                print(f"   K={k:2d} pure {d['pure']:.2f} (random {d['pure, random groups']:.2f}) | ARI answer {d['ARI answer']:.2f}, answer x passed {d['ARI answer x passed']:.2f}, start {d['ARI start']:.2f}, number {d['ARI number']:.2f}, wording {d['ARI wording']:.2f}", flush=True)
        out[dom][name] = r
    json.dump(out, open(HERE / "results_more.json", "w"), indent=1)
