"""E45 · After the review: are the activations of E23, E30 and E45 the same, and why does the circle check differ? CPU, Slurm only."""
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
RUNS = {"E23": "2026-12-02_E23_supervised-pipeline-wording2", "E30": "2026-12-15_E30_wording2-correct-order", "E45": HERE.name}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]




X, C, V = {}, {}, {}
for r, folder in RUNS.items():
    p = HERE.parent / folder / "artifacts/weekdays/weekdays/subspace/pca_k64/result"
    f = load_file(str(p / "features/raw_features.safetensors"))
    x = next(v for v in f.values() if v.ndim == 2)
    print(r, {k: (tuple(v.shape), str(v.dtype)) for k, v in f.items()})
    data = json.load(open(p / "train_dataset.json"))
    C[r] = np.array([DAYS.index(d["input"]["result"]) for d in data])
    X[r] = x.double().numpy()
    print(r, "example:", data[0]["input"]["raw_input"], "->", DAYS[C[r][0]], "| groups", np.bincount(C[r]).tolist())

out = {}
for r in RUNS:
    x = X[r] - X[r].mean(0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    V[r] = vt
    m = np.stack([(x @ vt[:2].T)[C[r] == c].mean(0) for c in range(7)])
    var = m.var(0, ddof=1)
    ev = np.linalg.eigvalsh(np.cov(m.T))[::-1]
    ang = np.argsort(np.arctan2(m[:, 1], m[:, 0]))
    o1 = np.argsort(m[:, 0])
    out[r] = {"share of the first 3 directions": (s**2 / (s**2).sum())[:3].round(4).tolist(),
              "variance of the 7 averages on directions 1 and 2": var.round(2).tolist(),
              "relative difference (limit 0.45)": float(abs(var[0] - var[1]) / var.max()),
              "same, on the axes of the averages themselves (independent of rotation)": float((ev[0] - ev[1]) / ev[0]),
              "order by angle": [DAYS[i][:3] for i in ang], "order on direction 1 alone": [DAYS[i][:3] for i in o1],
              "neighbours right on direction 1 (of 6)": int(sum((o1[i + 1] - o1[i]) % 7 in (1, 6) for i in range(6)))}
for r in ("E30", "E45"):
    assert (C[r] == C["E23"]).all()
    a, b = X["E23"], X[r]
    sv = np.linalg.svd(V["E23"][:2] @ V[r][:2].T, compute_uv=False)
    c12 = V["E23"][0] @ V[r][0]
    out[f"E23 vs {r}"] = {"mean size of the difference / mean distance to the average": float(np.linalg.norm(a - b, axis=1).mean() / np.linalg.norm(a - a.mean(0), axis=1).mean()),
                          "largest single difference": float(abs(a - b).max()),
                          "angle between first directions (degrees)": float(np.degrees(np.arccos(min(1, abs(c12))))),
                          "largest angle between the two planes (degrees)": float(np.degrees(np.arccos(np.clip(sv.min(), 0, 1))))}
print(json.dumps(out, indent=1, ensure_ascii=False))
json.dump(out, open(HERE / "results_compare_runs.json", "w"), indent=1, ensure_ascii=False)
