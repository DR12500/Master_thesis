"""E52 check · Is the wrong month order an even/odd split? Saved inner states of E48, E50 and E51. CPU, Slurm only."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

E = Path(__file__).resolve().parent
X = E.parent
OLD = [X / "2026-12-23_E48_other-wordings/data", X / "2026-12-23_E51_vote-on-new-wordings/data"]
K, odd = 12, np.arange(12) % 2 == 0  # index 0 = January = month 1 = odd


def neighbours(A, B):
    """How many of the 12 neighbours are right when the averages are sorted by their angle in this plane (as in E36 and E50)."""
    a, b = (A - A.mean()) / A.std(), (B - B.mean()) / B.std()
    o = np.argsort(np.arctan2(b, a))
    d = (np.roll(o, -1) - o) % K
    return int(max((d == 1).sum(), (d == K - 1).sum()))


def look(H, y):
    u, s, _ = np.linalg.svd(H - H.mean(0), full_matrices=False)
    P = u[:, :6] * s[:6]
    C = np.stack([P[y == c].mean(0) for c in range(K)])
    split = [bool(C[odd, j].max() < C[~odd, j].min() or C[~odd, j].max() < C[odd, j].min()) for j in range(6)]
    planes = {f"{i + 1}+{j + 1}": neighbours(C[:, i], C[:, j]) for i, j in combinations(range(4), 2)}
    return {"split in directions": [j + 1 for j in range(6) if split[j]], "strength of the averages": [round(float(v), 3) for v in C.var(0, ddof=1) / C.var(0, ddof=1).sum()],
            "order 1+2": planes["1+2"], "planes": planes}


rows = [r for p in OLD for r in json.load(open(p / "months.json"))]
new = json.load(open(X / "2026-12-23_E50_let-it-write/data/months.json"))
assert [r["prompt"] for r in rows] == [r["prompt"] for r in new]
colon = np.concatenate([load_file(str(p / "months.safetensors"))["h29"].float().numpy() for p in OLD])
name = load_file(str(X / "2026-12-23_E50_let-it-write/data/months.safetensors"))["h29"].float().numpy()
w, y = np.array([r["wording"] for r in new]), np.array([r["result"] for r in new])
res = {}
for k in dict.fromkeys(w.tolist()):
    s = w == k
    for place, H in (("at the colon", colon), ("before the name", name)):
        if place == "before the name" and np.allclose(colon[s], name[s], atol=1e-2):
            continue  # the model starts with the name, so both places are the same
        r = res[f"{k} {place}"] = look(H[s], y[s])
        best = max(r["planes"], key=r["planes"].get)
        print(f"{k:4s}{place:17s} order in 1+2: {r['order 1+2']:2d}/12 | even/odd split in direction {r['split in directions'] or '-'} | best plane {best}: {r['planes'][best]}/12 | strengths {r['strength of the averages']}", flush=True)
json.dump(res, open(E / "results_evenodd.json", "w"), indent=1)
