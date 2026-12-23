"""E51 · k-means with 6 groups per name on 13 wordings, each group named by the majority of the model's own answers. CPU, Slurm only."""
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
E48 = HERE.parent / "2026-12-23_E48_other-wordings"
HELP, NEW = ["w0", "w2", "A", "B", "C", "D", "E"], [f"N{i}" for i in range(1, 7)]
rng = np.random.default_rng(0)


def vote(g, own, K):
    name = {c: np.bincount(own[g == c], minlength=K).argmax() for c in np.unique(g)}
    return np.array([name[c] for c in g])


def groups(H, k):
    return KMeans(k, n_init=100, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(H))


out = {}
for dom, K in (("weekdays", 7), ("months", 12)):
    rows, H = [], []
    for root, keep in ((E48, HELP), (HERE, NEW)):
        r = json.load(open(root / f"data/{dom}.json"))
        h = load_file(str(root / f"data/{dom}.safetensors"))["h29"].float().numpy()
        s = [i for i, q in enumerate(r) if q["wording"] in keep]
        rows += [r[i] for i in s]
        H.append(h[s])
    H = np.concatenate(H)
    y, own, w = (np.array([r[k] for r in rows]) for k in ("result", "own", "wording"))
    for k in HELP + NEW:
        H[w == k] -= H[w == k].mean(0)
    acc = lambda v, k: float((v[w == k] == y[w == k]).mean())  # noqa: E731
    new = lambda v: float(np.mean([acc(v, k) for k in NEW]))  # noqa: E731
    g = groups(H, 6 * K)
    v = vote(g, own, K)
    alone = np.empty_like(own)
    for k in NEW:
        s = w == k
        alone[s] = vote(groups(H[s], max(2, round(6 * K * s.sum() / len(y)))), own[s], K)  # same number of points per group
    only_new = np.isin(w, NEW)
    rnd = [new(vote(rng.permutation(g), own, K)) for _ in range(200)]
    r = {"n": len(y), "own answers": {k: acc(own, k) for k in HELP + NEW}, "vote": {k: acc(v, k) for k in HELP + NEW}, "vote, each wording alone": {k: acc(alone, k) for k in NEW},
         "new wordings: own, vote, alone, random": [new(own), new(v), new(alone), float(np.mean(rnd))], "names": len(set(v.tolist())),
         "new wordings: corrected, spoiled": [int((only_new & (own != y) & (v == y)).sum()), int((only_new & (own == y) & (v != y)).sum())],
         "other numbers of groups (description)": {f: new(vote(groups(H, f * K), own, K)) for f in (1, 2, 3, 4, 8)}}
    r["helps"] = r["new wordings: own, vote, alone, random"][1] - r["new wordings: own, vote, alone, random"][0] >= .05
    r["more wordings are the reason"] = r["new wordings: own, vote, alone, random"][1] - r["new wordings: own, vote, alone, random"][2] >= .05
    out[dom] = r
    print(f"\n== {dom} n={len(y)}\n" + " " * 14 + " ".join(f"{k:>5s}" for k in HELP + NEW))
    for name in ("own answers", "vote"):
        print(f"{name:14s}" + " ".join(f"{r[name][k]:5.2f}" for k in HELP + NEW))
    print("alone         " + " " * 42 + " ".join(f"{r['vote, each wording alone'][k]:5.2f}" for k in NEW))
    print("new wordings: own {:.3f}, vote {:.3f}, alone {:.3f}, random {:.3f}".format(*r["new wordings: own, vote, alone, random"]), "| corrected, spoiled", r["new wordings: corrected, spoiled"],
          "| names", r["names"], "| helps", r["helps"], "| more wordings", r["more wordings are the reason"], "| other K", {k: round(x, 3) for k, x in r["other numbers of groups (description)"].items()}, flush=True)
    json.dump(out, open(HERE / "results.json", "w"), indent=1)
