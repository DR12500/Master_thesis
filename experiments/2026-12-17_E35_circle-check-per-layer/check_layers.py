"""E35 · causalab's circle check and the order of the group averages per layer. CPU, Slurm only. Plan: README.md"""
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
E09 = HERE.parent / "2026-11-21_E09_weekdays-layers" / "data"


def pca(X, n=2):
    X = X - X.mean(0)
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    return u[:, :n] * s[:n], (s ** 2 / (s ** 2).sum())[:4]


def neighbours_by_angle(P):
    """How many classes have the right next class along the angle (either direction)."""
    P = (P - P.mean(0)) / P.std(0)
    o = np.argsort(np.arctan2(P[:, 1], P[:, 0]))
    k = len(o)
    d = (np.roll(o, -1) - o) % k
    return int(max((d == 1).sum(), (d == k - 1).sum()))


out = {}
for concept, k in (("weekdays", 7), ("months", 12)):
    rows = json.load(open(E09 / f"{concept}.json"))
    keep = np.array([r["template"] == 0 and r["number"] <= 7 for r in rows])
    res = np.array([r["result"] for r in rows])[keep]
    acts = {m: load_file(str(E09 / f"{concept}_{m}.safetensors")) for m in ("trained", "random0", "random1", "random2")}
    print(concept, "prompts", int(keep.sum()), "example:", rows[int(np.argmax(keep))]["prompt"].replace("\n", " | "))
    for key in sorted(acts["trained"], key=lambda s: int(s[1:])):
        r = {}
        for m, A in acts.items():
            X = A[key].float().numpy()[keep]
            Z, _ = pca(X)
            C = np.stack([Z[res == c].mean(0) for c in range(k)])
            ev = C.var(0, ddof=1)
            ratio = abs(ev[0] - ev[1]) / ev.max()
            seen = bool(ev.min() >= 0.1 * ev.sum() and ratio < 0.45)
            G, share = pca(np.stack([X[res == c].mean(0) for c in range(k)]))
            tot = ((X - X.mean(0)) ** 2).sum()
            M = np.stack([X[res == c].mean(0) for c in res])
            r[m] = {"check_sees_circle": seen, "var1": float(ev[0]), "var2": float(ev[1]), "rel_diff": float(ratio),
                    "order_in_check_plane": neighbours_by_angle(C), "order_of_averages": neighbours_by_angle(G),
                    "averages_share_top2": float(share[:2].sum()),
                    "answer_share_of_spread": float(((M - X.mean(0)) ** 2).sum() / tot)}
        out.setdefault(concept, {})[key] = r
        t = r["trained"]
        print(f"{concept:8s} {key:4s} layer {int(key[1:]) - 1:2d} | check sees circle: {str(t['check_sees_circle']):5s} "
              f"(rel. diff {t['rel_diff']:.2f}) | order in that plane {t['order_in_check_plane']:2d}/{k} | "
              f"order of averages {t['order_of_averages']:2d}/{k} | answer share {t['answer_share_of_spread']:.2f} | "
              f"untrained, order of averages {[r[m]['order_of_averages'] for m in ('random0', 'random1', 'random2')]}")
json.dump(out, open(HERE / "results.json", "w"), indent=1)
