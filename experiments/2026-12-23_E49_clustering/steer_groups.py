"""E49 step 2 · writes the groups for the two steering runs and checks their order. CPU, Slurm only. No correct answer is used for the groups."""
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
X, K = HERE.parent, 12


def top2(H):
    u, s, _ = np.linalg.svd(H - H.mean(0), full_matrices=False)
    return u[:, :2] * s[:2]


def check(H, lab):  # as in E36 groups.py
    P = top2(H)
    cls = [c for c in range(K) if (lab == c).any()]
    C = np.stack([P[lab == c].mean(0) for c in cls])
    ev = C.var(0, ddof=1)
    Q = (C - C.mean(0)) / C.std(0)
    d = (np.roll(o := np.asarray(cls)[np.argsort(np.arctan2(Q[:, 1], Q[:, 0]))], -1) - o) % K
    rel = float(abs(ev[0] - ev[1]) / ev.max())
    return {"names": len(cls), "sizes": [int((lab == c).sum()) for c in range(K)], "check sees a circle": bool(ev.min() >= .1 * ev.sum() and rel < .45),
            "difference": rel, "order": int(max((d == 1).sum(), (d == K - 1).sum()))}


def cluster(H, w, own, k):
    H = H.copy()
    for t in np.unique(w):
        H[w == t] -= H[w == t].mean(0)
    g = KMeans(k, n_init=100, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(H))
    name = {c: int(np.bincount(own[g == c], minlength=K).argmax()) for c in np.unique(g)}
    return np.array([name[c] for c in g])


a = json.load(open(X / "2026-11-21_E09_weekdays-layers/data/months.json"))
A = load_file(str(X / "2026-11-21_E09_weekdays-layers/data/months_trained.safetensors"))["h29"].float().numpy()
b = json.load(open(X / "2026-12-23_E48_other-wordings/data/months.json"))
B = load_file(str(X / "2026-12-23_E48_other-wordings/data/months.safetensors"))["h29"].float().numpy()
out, info = {}, {}

# run 1: the case that passed (as in more.py): wordings 0, 1, B, G; 12 groups
pts = [(h, r["prompt"], r["result"], r["pred_among_values"], f"w{r['template']}") for r, h in zip(a, A) if r["template"] < 2 and r["number"] <= 7]
pts += [(h, r["prompt"], r["result"], r["own"], r["wording"]) for r, h in zip(b, B) if r["wording"] in ("B", "G")]
# run 2: the vote (as in vote.py): all nine wordings; 36 groups
pt2 = [(h, r["prompt"], r["result"], r["own"], r["wording"]) for r, h in zip(b, B)]
for run, P, k, t in (("months_w0_kmeans", pts, 12, "w0"), ("months_w2_vote", pt2, 36, "w2")):
    H, prompt, y, own, w = (np.array(v) for v in zip(*P))
    lab = cluster(H, w, own, k)
    s = w == t
    out[run] = dict(zip(prompt[s].tolist(), lab[s].tolist()))
    info[run] = {"right": float((lab[s] == y[s]).mean()), "own answers right": float((own[s] == y[s]).mean()), "groups": check(H[s], lab[s]), "correct answers": check(H[s], y[s]), "own answers": check(H[s], own[s])}
    print(run, json.dumps(info[run], indent=1), flush=True)
json.dump(out, open(HERE / "steer_groups.json", "w"), indent=0)
json.dump(info, open(HERE / "results_steer_groups.json", "w"), indent=1)
