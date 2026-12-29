"""E54 · shared helpers: the three curves on wording D and their swing (as in E53)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.methods.spline.manifold import SplineManifold  # noqa: E402

E = Path(__file__).resolve().parent
OLD = E.parent / "2026-12-28_E52_read-before-the-month/artifacts/months_D/months"
TAU = 2 * np.pi


def positions(angle, run):
    """New angles for months 0..11: (a) same order as `angle`, evenly spaced; (b) calendar order, evenly spaced."""
    n = len(angle)
    if run == "b":
        rank = torch.arange(n)
    else:
        rank = torch.empty(n, dtype=torch.long)
        rank[torch.argsort(angle)] = torch.arange(n)
    return (rank.to(angle.dtype) * TAU / n - np.pi).to(angle.device)


def load_curve(root):
    ck = next(root.glob("activation_manifold/**/manifold_spline/ckpt_final.safetensors"))
    T, meta = load_file(str(ck)), json.load(open(str(ck).replace(".safetensors", ".meta.json")))["manifold_state"]
    return T["manifold.control_points"].float(), T["manifold.centroids"].float(), meta


def make(cp, cen, meta):
    return SplineManifold.from_state_dict({**meta, "control_points": cp, "centroids": cen})


def swing(M, cen, grid):
    """Largest distance of a trip from the nearest average / size of the circle. grid: trips x steps (positions on the curve)."""
    size = (cen - cen.mean(0)).norm(dim=1).mean()
    pts = M.decode(grid.reshape(-1, 1))
    return (torch.cdist(pts, cen).min(1).values / size).reshape(grid.shape).max(1).values.numpy()


def trips(cp, pairs, steps=50):
    """Shorter way round the circle for each pair of months."""
    a, b = cp[[p[0] for p in pairs], 0], cp[[p[1] for p in pairs], 0]
    d = torch.remainder(b - a + np.pi, TAU) - np.pi
    return a[:, None] + d[:, None] * torch.linspace(0, 1, steps)[None]


def gaps(cp):
    p = np.sort(np.mod(cp[:, 0].numpy(), TAU))
    g = np.diff(np.append(p, p[0] + TAU))
    return float(g.min() / g.mean()), float(g.max() / g.mean())
