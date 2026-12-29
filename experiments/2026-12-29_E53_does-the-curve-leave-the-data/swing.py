"""E53 · How far does the curve leave the averages on each trip, and does that go with the energy? Saved runs. CPU, Slurm only."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.stats import spearmanr

sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.methods.spline.manifold import SplineManifold  # noqa: E402

E = Path(__file__).resolve().parent
X = E.parent
RUNS = {  # name: (folder, does the curve win?)
    "months w0 (E11)": ("2026-11-21_E11_months-supervised-reproduction/artifacts/months", True),
    "months w1 (E25)": ("2026-12-03_E25_supervised-pipeline-wording1/artifacts/months/months", True),
    "months w2 + It will be (E24)": ("2026-12-03_E24_months-wording2-answer-prefix/artifacts/months/months", True),
    "months G (E48)": ("2026-12-23_E48_other-wordings/artifacts/months_G/months", True),
    "months C (E52)": ("2026-12-28_E52_read-before-the-month/artifacts/months_C/months", True),
    "months w2 (E23)": ("2026-12-02_E23_supervised-pipeline-wording2/artifacts/months/months", False),
    "months B (E48)": ("2026-12-23_E48_other-wordings/artifacts/months_B/months", False),
    "months D (E52)": ("2026-12-28_E52_read-before-the-month/artifacts/months_D/months", False),
    "weekdays w0 (E26)": ("2026-12-09_E26_step-swappable-pipeline/artifacts/weekdays_supervised/weekdays", True),
    "weekdays w1 (E25)": ("2026-12-03_E25_supervised-pipeline-wording1/artifacts/weekdays/weekdays", True),
    "weekdays w2 (E23)": ("2026-12-02_E23_supervised-pipeline-wording2/artifacts/weekdays/weekdays", False),
    "weekdays B (E48)": ("2026-12-23_E48_other-wordings/artifacts/weekdays_B/weekdays", False),
    "weekdays w2 + It will be (E31)": ("2026-12-15_E31_weekdays-wording2-answer-prefix/artifacts/weekdays/weekdays", False),
    "extra: weekdays w2, looser check (E45)": ("2026-12-21_E45_circle-limit-wording2/artifacts/weekdays/weekdays", None),
    "extra: weekdays w2, even spacing (E30)": ("2026-12-15_E30_wording2-correct-order/artifacts/weekdays/weekdays", None),
    "extra: months w2, even spacing (E30)": ("2026-12-15_E30_wording2-correct-order/artifacts/months/months", None),
}


def one(files, what):
    files = sorted(files)
    assert len(files) == 1, f"{what}: {files}"
    return files[0]


def tensor(T, key):
    k = [k for k in T if k.split("/")[-1].split(".")[-1] == key or k.endswith(key)]
    assert len(k) == 1, f"{key}: {list(T)}"
    return T[k[0]].float()


res = {}
for name, (folder, wins) in RUNS.items():
    root = X / folder
    ck = one(root.glob("activation_manifold/**/manifold_spline/ckpt_final.safetensors"), name)
    T, meta = load_file(str(ck)), json.load(open(str(ck).replace(".safetensors", ".meta.json")))["manifold_state"]
    if not res:
        print({k: tuple(v.shape) for k, v in T.items()}, flush=True)
    cp, cen = tensor(T, "control_points"), tensor(T, "centroids")
    M = SplineManifold.from_state_dict({**meta, "control_points": cp, "centroids": cen})
    std = [v.float() for k, v in T.items() if k.endswith("std")]
    # causalab standardises only in "parameter" mode (E30); in the default "pca" mode the saved averages are already in the units of the inner states (train.py, standardize_coords)
    scale = std[0].reshape(-1) if "even spacing" in name else torch.ones(cen.shape[1])
    assert torch.cdist(M.decode(cp), cen).diagonal().max() < 1e-2 * cen.norm(dim=1).mean(), "the curve must go through the averages"
    ps = one([p for p in root.glob("path_steering/**/paths") if (p / "geometric/pairs.json").exists()], name)
    F, J = load_file(str(ps / "geometric/pair_distributions.safetensors")), json.load(open(ps / "geometric/pairs.json"))
    G, P = F["pair_grid_points"].float(), F["pair_distributions"].float()
    n, steps, K = G.shape[0], G.shape[1], len(cen)
    pairs = J["pairs"][:n]
    e = json.load(open(one(root.glob("path_steering/**/distance_from_behavior_manifold/paired_ttest_geometric_vs_linear.json"), name)))
    curve, line = np.array(e["samples_a"])[:n], np.array(e["samples_b"])[:n]

    C = cen * scale
    size = (C - C.mean(0)).norm(dim=1).mean()
    pts = M.decode(G.reshape(-1, G.shape[-1])[:, : cp.shape[1]]) * scale
    swing = (torch.cdist(pts, C).min(1).values / size).reshape(n, steps).max(1).values.numpy()
    straight = torch.stack([torch.lerp(C[a], C[b], t) for a, b in pairs for t in torch.linspace(0, 1, steps)])
    swing_line = (torch.cdist(straight, C).min(1).values / size).reshape(n, steps).max(1).values.numpy()

    closed = bool(meta["periodic_dims"])
    period = float(meta["periods"][0]) if closed else 0
    pos = np.sort(cp[:, 0].numpy() % period if closed else cp[:, 0].numpy())
    gaps = np.diff(np.append(pos, pos[0] + period)) if closed else np.diff(pos)
    top = P.mean(2).argmax(-1).numpy()
    wrong = []
    for t, (a, b) in zip(top, pairs):  # rule of E29 and E52
        ways = [[(a + sg * k) % K for k in range((sg * (b - a)) % K + 1)] for sg in (1, -1)]
        wrong.append(not any(set(t.tolist()) <= set(x) for x in ways if len(x) == min(map(len, ways))))
    wrong = np.array(wrong)
    rho, p = spearmanr(swing, curve)
    ok = ~wrong
    res[name] = {"curve wins": wins, "trips": n, "closed": closed, "smallest gap / even gap": float(gaps.min() / gaps.mean()), "largest gap / even gap": float(gaps.max() / gaps.mean()),
                 "swing, mean over trips": float(swing.mean()), "swing, largest": float(swing.max()), "swing of the line, mean": float(swing_line.mean()),
                 "energy curve / line": [float(curve.mean()), float(line.mean())], "swing against energy": {"spearman": float(rho), "p": float(p)},
                 "trips without a wrong name": {"n": int(ok.sum()), "cost more than the line": int((curve[ok] > line[ok]).sum()),
                                                "energy curve / line": [float(curve[ok].mean()), float(line[ok].mean())] if ok.any() else None, "swing": float(swing[ok].mean()) if ok.any() else None},
                 "per trip": [{"from": J["values"][a], "to": J["values"][b], "swing": round(float(s), 2), "curve": round(float(c), 2), "line": round(float(li), 2), "wrong name": bool(w)}
                              for (a, b), s, c, li, w in zip(pairs, swing, curve, line, wrong)]}
    r = res[name]
    print(f"{name:42s} wins {str(wins):5s} | gap min {r['smallest gap / even gap']:.3f} max {r['largest gap / even gap']:.2f} | swing mean {swing.mean():6.2f} max {swing.max():6.2f} (line {swing_line.mean():.2f}) | "
          f"energy {curve.mean():.2f} / {line.mean():.2f} | swing-energy rho {rho:.2f} p {p:.1g} | no wrong name: {ok.sum()} trips, {(curve[ok] > line[ok]).sum()} above the line, {r['trips without a wrong name']['energy curve / line']}", flush=True)

win = {d: max(r["swing, mean over trips"] for k, r in res.items() if r["curve wins"] and k.startswith(d)) for d in ("months", "weekdays")}
lose = {d: {k: r for k, r in res.items() if r["curve wins"] is False and k.startswith(d)} for d in ("months", "weekdays")}
free = [t for r in lose["months"].values() for t in r["per trip"] if not t["wrong name"]]
crit = {"1 months: swing > 2x": {k: r["swing, mean over trips"] / win["months"] for k, r in lose["months"].items()},
        "2 spearman >= 0.5, p < 0.01": {k: r["swing against energy"] for k, r in lose["months"].items()},
        "3 weekdays: swing > 2x": {k: r["swing, mean over trips"] / win["weekdays"] for k, r in lose["weekdays"].items()},
        "4 trips without a wrong month above the line": [sum(t["curve"] > t["line"] for t in free), len(free)]}
print(json.dumps(crit, indent=1))
json.dump({"criteria": crit, "runs": res}, open(E / "results.json", "w"), indent=1)
