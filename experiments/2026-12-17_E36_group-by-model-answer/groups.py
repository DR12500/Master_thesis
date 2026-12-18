"""E36 part 1 · Correct-answer groups vs. model's-own-answer groups on saved activations. CPU, Slurm only."""
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
E09 = HERE.parent / "2026-11-21_E09_weekdays-layers" / "data"


def top2(X):
    X = X - X.mean(0)
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    return u[:, :2] * s[:2]


def neighbours(P, classes, k):
    """Right next classes along the angle, only meaningful if all k classes are there."""
    P = (P - P.mean(0)) / P.std(0)
    o = np.asarray(classes)[np.argsort(np.arctan2(P[:, 1], P[:, 0]))]
    d = (np.roll(o, -1) - o) % k
    return int(max((d == 1).sum(), (d == k - 1).sum()))


out = {}
for concept, k in (("weekdays", 7), ("months", 12)):
    rows = json.load(open(E09 / f"{concept}.json"))
    A = load_file(str(E09 / f"{concept}_trained.safetensors"))["h29"].float().numpy()
    for t in (0, 1, 2):
        keep = np.array([r["template"] == t and r["number"] <= 7 for r in rows])
        X = A[keep]
        lab = {"correct": np.array([r["result"] for r in rows])[keep],
               "model": np.array([r["pred_among_values"] for r in rows])[keep]}
        Z = top2(X)
        name = f"{concept} w{t}"
        r = {"n": int(keep.sum()), "agree": float((lab["correct"] == lab["model"]).mean())}
        cen = {}
        for g, y in lab.items():
            cls = [c for c in range(k) if (y == c).any()]
            cen[g] = {c: X[y == c].mean(0) for c in cls}
            C = np.stack([Z[y == c].mean(0) for c in cls])
            ev = C.var(0, ddof=1)
            rel = float(abs(ev[0] - ev[1]) / ev.max())
            r[g] = {"group_sizes": [int((y == c).sum()) for c in range(k)], "groups": len(cls),
                    "check_sees_circle": bool(ev.min() >= 0.1 * ev.sum() and rel < 0.45), "rel_diff": rel,
                    "order_pipeline_plane": neighbours(C, cls, k),
                    "order_of_averages": neighbours(top2(np.stack(list(cen[g].values()))), cls, k)}
        both = [c for c in cen["correct"] if c in cen["model"]]
        D = np.stack([cen["correct"][c] for c in both])
        dist = np.linalg.norm(D[:, None] - D[None], axis=-1)
        mean_dist = dist[np.triu_indices(len(both), 1)].mean()
        mv = np.array([np.linalg.norm(cen["model"][c] - cen["correct"][c]) for c in both]) / mean_dist
        r["shift_mean"], r["shift_max"] = float(mv.mean()), float(mv.max())
        out[name] = r
        print(f"{name}: n {r['n']}, groupings agree {r['agree']:.2f}, averages move {mv.mean():.2f} (max {mv.max():.2f}) "
              f"of the mean distance")
        for g in lab:
            q = r[g]
            print(f"   {g:8s} sizes {q['group_sizes']} | check {q['check_sees_circle']} ({q['rel_diff']:.2f}) | "
                  f"order pipeline plane {q['order_pipeline_plane']}/{k} | order of averages {q['order_of_averages']}/{k}")
json.dump(out, open(HERE / "results_groups.json", "w"), indent=1)
