"""E40 (copy of E38, one change per variant) · causalab's pipeline with a curve drawn through the single points, without correct answers (see README.md).

Patched inside this process only, while activation_manifold (curve) and path_steering (start/target) run.
The output manifold (= the ruler) stays supervised. causalab's files are not changed.

Usage (Slurm only):
  run_free_curve.py selftest                         CPU check on E25's saved features
  run_free_curve.py run <experiment_root> [hydra overrides...]
"""
import functools
import glob
import json
import os
import runpy
import sys

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

X = "/home/dominik.rittner/Master_thesis/experiments"
TEMPLATE = "Q: What month comes {number} months after {entity}?\nA:"  # wording 1, as in E25
K, KAPPA, STEPS = 12, 5.0, 20
VARIANT = os.environ["E40_VARIANT"]
assert VARIANT in ("A_less_smoothing", "B_other_names", "E38")
GRID = np.linspace(0, 2 * np.pi, 360, endpoint=False)
ROWS = [r for r in json.load(open(f"{X}/2026-11-21_E09_weekdays-layers/data/months.json")) if r["template"] == 1]
OWN = {r["prompt"]: r["pred_among_values"] for r in ROWS}


def smooth(Z, th):
    W = np.exp(KAPPA * (np.cos(GRID[:, None] - th[None]) - 1))
    return (W @ Z) / W.sum(1, keepdims=True)


def by_length(C):
    P = np.vstack([C, C[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], len(C), endpoint=False)
    return np.stack([np.interp(t, s, P[:, j]) for j in range(P.shape[1])], 1)


def free_curve(F, own):
    """F: (n, 64) PCA features, own: model's own answers. Returns places (K,) in radians and points (K, 64)."""
    Z = (F - F.mean(0))[:, :10]
    th = 2 * np.pi * rankdata(np.arctan2(Z[:, 1], Z[:, 0])) / len(Z)
    for _ in range(STEPS):
        th = GRID[cdist(Z, by_length(smooth(Z, th))).argmin(1)]
    # the same curve in all 64 dimensions, re-sampled together so that places and points match
    full = by_length(smooth(F, th))
    place = GRID[cdist(F, full).argmin(1)]
    assert set(range(K)) <= set(own.tolist()), "a month is never the model's answer"
    u = np.array([np.angle(np.exp(1j * place[own == c]).mean()) % (2 * np.pi) for c in range(K)])
    if VARIANT == "B_other_names":  # nearest place to each own-answer average; the curve stays E38's
        u = GRID[cdist(np.stack([F[own == c].mean(0) for c in range(K)]), full).argmin(1)]
    pts = np.stack([np.interp(u, np.append(GRID, 2 * np.pi), np.append(full[:, j], full[0, j])) for j in range(F.shape[1])], 1)
    if VARIANT == "A_less_smoothing":  # same names (places u on E38's curve), but drawn with kappa = 30
        raw = smooth(F, th)
        P = np.vstack([raw, raw[:1]])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        phi = np.interp(u, 2 * np.pi * s / s[-1], np.append(GRID, 2 * np.pi))  # place on the curve -> smoothing angle
        W = np.exp(30.0 * (np.cos(phi[:, None] - th[None]) - 1))
        pts = (W @ F) / W.sum(1, keepdims=True)
    gaps = np.diff(np.sort(np.append(u, u.min() + 2 * np.pi)))
    print(f"[E40] places of Jan..Dec on the curve (rad): {np.round(u, 2).tolist()}; smallest gap {gaps.min():.3f}", flush=True)
    assert gaps.min() > 0.02, "two months share one place"
    return u, pts


def order_ok(u):
    o = np.argsort(u)
    d = (np.roll(o, -1) - o) % K
    return int(max((d == 1).sum(), (d == K - 1).sum()))


if sys.argv[1] == "selftest":
    from safetensors.torch import load_file
    root = f"{X}/2026-12-03_E25_supervised-pipeline-wording1/artifacts/months/months/subspace/pca_k64/result"
    files = glob.glob(f"{root}/features/*.safetensors")
    print(files)
    f = [p for p in files if "raw" not in os.path.basename(p)][0]
    F = next(v for v in load_file(f).values() if v.ndim == 2 and v.shape[1] == 64).float().numpy()
    data = json.load(open(f"{root}/train_dataset.json"))
    prompts = [d["input"]["raw_input"] for d in data]
    own = np.array([OWN[p] for p in prompts])
    true = np.array([{r["prompt"]: r["result"] for r in ROWS}[p] for p in prompts])
    print("features", F.shape, "prompts", len(prompts), "own = correct", (own == true).mean().round(3))
    u, pts = free_curve(F, own)
    M = np.stack([F[true == c].mean(0) for c in range(K)])
    near = cdist(pts, M).argmin(1)
    print(f"months in the right order along the curve: {order_ok(u)}/{K}; nearest true average has the same name: {(near == np.arange(K)).sum()}/{K}")
    print("distance curve points - true averages / averages - centre:",
          (np.linalg.norm(pts - M, axis=1).mean() / np.linalg.norm(M - F.mean(0), axis=1).mean()).round(2))
    r = lambda A: np.linalg.norm(A - F.mean(0), axis=1).mean()  # noqa: E731
    print("size of the curve compared with the true averages (1 = same distance to the centre):", (r(pts) / r(M)).round(2))
    O = np.stack([F[own == c].mean(0) for c in range(K)])
    print("same, distance to the OWN averages (no correct answers):", (np.linalg.norm(pts - O, axis=1).mean() / r(O)).round(2))
    sys.exit(0)

root, *extra = sys.argv[2:]
sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.analyses.activation_manifold import main as AM  # noqa: E402
from causalab.analyses.path_steering import main as PS  # noqa: E402
from causalab.methods.spline import train as T  # noqa: E402
from causalab.tasks import loader as TL  # noqa: E402
from causalab.tasks.natural_domains_arithmetic import config as C  # noqa: E402

C.DOMAIN_PRESETS["months"]["template"] = TEMPLATE
state = {"on": False, "curves": 0, "ends": 0}
cache = {}
orig_extract, orig_cc, orig_index = T.extract_parameters_from_dataset, T.compute_centroids, TL.Task.intervention_value_index


def extract(dataset, *a, **k):
    if state["on"]:
        cache["own"] = np.array([OWN[ex["input"]["raw_input"]] for ex in dataset])
    return orig_extract(dataset, *a, **k)


def compute_centroids(features, param_tensors):
    if not state["on"]:
        return orig_cc(features, param_tensors)
    own = cache["own"]
    assert list(param_tensors) == ["result"] and features.shape == (len(own), 64), (list(param_tensors), features.shape)
    sd = features.std(0)
    assert sd[0] > 1.5 * sd[20], f"features look rescaled: {sd[0]:.2f} vs. {sd[20]:.2f}"
    u, pts = free_curve(features.cpu().double().numpy(), own)
    state["curves"] += 1
    state["order"] = order_ok(u)
    meta = {"parameter_names": ["result"], "n_centroids": K, "counts": [int((own == c).sum()) for c in range(K)]}
    # causalab's period for months is 12, so places go from radians to 0..12
    cps = torch.tensor(u * K / (2 * np.pi), dtype=features.dtype)[:, None]
    return cps, torch.tensor(pts, dtype=features.dtype), meta


def index(self, ex):
    if not state["on"]:
        return orig_index(self, ex)
    state["ends"] += 1
    return OWN[ex["input"]["raw_input"]]


def switched(fn):
    @functools.wraps(fn)
    def run(cfg):
        state["on"] = True
        try:
            return fn(cfg)
        finally:
            state["on"] = False
    return run


# "parameter" mode would rescale all directions to the same size; E25 (pca mode) does not. Keep E25's scale.
from causalab.analyses.activation_manifold import fitting_pipeline as FP  # noqa: E402
for cls in (T.SplineManifoldConfig, FP.ManifoldFittingConfig):
    assert isinstance(vars(cls).get("standardize_coords"), property), cls
    cls.standardize_coords = property(lambda self: False)
print("[E40] rescaling off", flush=True)

T.extract_parameters_from_dataset, T.compute_centroids, TL.Task.intervention_value_index = extract, compute_centroids, index
AM.main, PS.main = switched(AM.main), switched(PS.main)
# "parameter" mode only means here: take the places we hand over. They come from free_curve, not from the labels.
sys.argv = ["run_exp", "--config-name", "runners/months/months_8b_pipeline", f"experiment_root={root}",
            "activation_manifold.intrinsic_mode=parameter", *extra]
runpy.run_module("causalab.runner.run_exp", run_name="__main__", alter_sys=True)
print("[E40]", state, flush=True)
if "--cfg" not in extra:
    assert state["curves"] > 0 and state["ends"] > 0, "the swap was not used"
    json.dump(state, open(os.path.join(root, "e40_swap.json"), "w"))
