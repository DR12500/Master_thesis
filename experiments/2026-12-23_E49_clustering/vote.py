"""E49 follow-up 2 · many small groups, each named by the majority of the model's own answers. CPU, Slurm only."""
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
X = HERE.parent
rng = np.random.default_rng(0)
TEST = ["w2", "A", "C", "D", "F", "G"]


def vote(g, own, K):
    name = {c: np.bincount(own[g == c], minlength=K).argmax() for c in np.unique(g)}
    return np.array([name[c] for c in g])


out = {}
for dom, K in (("weekdays", 7), ("months", 12)):
    rows = json.load(open(X / f"2026-12-23_E48_other-wordings/data/{dom}.json"))
    H = load_file(str(X / f"2026-12-23_E48_other-wordings/data/{dom}.safetensors"))["h29"].float().numpy()
    y, own, w = (np.array([r[k] for r in rows]) for k in ("result", "own", "wording"))
    raw = H.copy()
    for k in np.unique(w):
        H[w == k] -= H[w == k].mean(0)
    W = list(dict.fromkeys(w.tolist()))
    acc = lambda v, m: float((v[m] == y[m]).mean())  # noqa: E731
    out[dom] = {"own answers": {k: acc(own, w == k) for k in W}}
    test = np.isin(w, TEST)
    mean = lambda v: float(np.mean([acc(v, w == k) for k in TEST]))  # noqa: E731
    print(f"\n== {dom}, n={len(y)}\n   {'':44s}" + " ".join(f"{k:>5s}" for k in W) + "   six test wordings, names, groups pure", flush=True)
    print(f"   {'own answers':44s}" + " ".join(f"{acc(own, w == k):5.2f}" for k in W) + f"   {mean(own):.3f}", flush=True)
    for label, D in (("wording subtracted", H), ("mixed", raw)):
        Z = PCA(10, random_state=0).fit_transform(D)
        for f in ((3,) if label == "mixed" else (3, 1, 2, 4, 6)):
            g = KMeans(f * K, n_init=100, random_state=0).fit_predict(Z)
            v = vote(g, own, K)
            r = {"right": {k: acc(v, w == k) for k in W}, "six test wordings": mean(v), "names": len(set(v.tolist())),
                 "random groups": float(np.mean([mean(vote(rng.permutation(g), own, K)) for _ in range(100)])),
                 "pure": float(sum(np.bincount(y[g == c]).max() for c in np.unique(g)) / len(y)),
                 "group sizes min/median/max": [int(np.min(np.bincount(g))), float(np.median(np.bincount(g))), int(np.max(np.bincount(g)))],
                 "wrong answers corrected": int(((own != y) & (v == y)).sum()), "right answers spoiled": int(((own == y) & (v != y)).sum())}
            out[dom][f"{label}, {f} groups per name"] = r
            print(f"   {label + f', {f * K} groups':44s}" + " ".join(f"{r['right'][k]:5.2f}" for k in W)
                  + f"   {r['six test wordings']:.3f} (random {r['random groups']:.2f}), {r['names']}, {r['pure']:.2f}; corrected {r['wrong answers corrected']}, spoiled {r['right answers spoiled']}", flush=True)
    # one wording alone, for comparison: does the pooling help, or only the vote?
    alone = np.empty_like(own)
    for k in W:
        s = w == k
        alone[s] = vote(KMeans(3 * K, n_init=100, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(H[s])), own[s], K)
    out[dom]["each wording alone, 3 groups per name"] = {"right": {k: acc(alone, w == k) for k in W}, "six test wordings": mean(alone)}
    print(f"   {'each wording alone, 3 groups per name':44s}" + " ".join(f"{acc(alone, w == k):5.2f}" for k in W) + f"   {mean(alone):.3f}", flush=True)
    json.dump(out, open(HERE / "results_vote.json", "w"), indent=1)
