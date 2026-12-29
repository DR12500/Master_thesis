"""E53 · picture: the curve on wordings C and D (E52), directions 1 and 3 of causalab's PCA. CPU, Slurm only."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from safetensors.torch import load_file

sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.methods.spline.manifold import SplineManifold  # noqa: E402

E = Path(__file__).resolve().parent
N = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
BLUE, INK, GREY = "#2379e0", "#1a1a1a", "#666666"


def load(k):
    run = E.parent / f"2026-12-28_E52_read-before-the-month/artifacts/months_{k}/months"
    ck = next((run / "activation_manifold").glob("**/manifold_spline/ckpt_final.safetensors"))
    T, meta = load_file(str(ck)), json.load(open(str(ck).replace(".safetensors", ".meta.json")))["manifold_state"]
    cp, cen = T["manifold.control_points"].float(), T["manifold.centroids"].float()  # "pca" mode: already in the units of the inner states
    M = SplineManifold.from_state_dict({**meta, "control_points": cp, "centroids": cen})
    u = torch.linspace(0, float(meta["periods"][0]), 6000)[:, None] + cp.min()
    curve = M.decode(u).detach()
    states = next(v for v in load_file(str(next((run / "subspace").glob("**/training_features.safetensors")))).values() if v.ndim == 2).float()  # the 84 questions
    print(k, "states", tuple(states.shape), "| farthest state from its nearest average %.1f" % torch.cdist(states, cen).min(1).values.max(),
          "| farthest curve point from its nearest state %.1f" % torch.cdist(curve, states).min(1).values.max(),
          "| states on direction 3: %.1f to %.1f" % (states[:, 2].min(), states[:, 2].max()),
          "| unit check, mean of states - mean of averages: %.3f" % (states.mean(0) - cen.mean(0)).norm())
    return [x.numpy()[:, [0, 2]] for x in (curve, cen, states)]


plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(14, 7))
(lc, pc, sc), (ld, pd, sd) = load("C"), load("D")
both = np.vstack([lc, pc, sc])
pad = (both.max(0) - both.min(0)) * .1
box = np.array([both.min(0) - pad, both.max(0) + pad])
for a, line, pts, st, title in ((ax[0], lc, pc, sc, "Wording C: the curve wins (0.30 against 1.44)"), (ax[1], ld, pd, sd, "Wording D: the line wins (1.47 against 4.85)")):
    left = a is ax[0]
    a.scatter(*st.T, s=22 if left else 10, color="#a8a8a8", zorder=1, linewidth=0)
    a.plot(*line.T, color=BLUE, lw=2, zorder=2)
    a.scatter(*pts.T, s=46 if left else 22, color=INK, zorder=3, edgecolor="white", linewidth=.8)
    a.set_title(title, loc="left", fontweight="bold", fontsize=14, color=INK)
    a.set_xlabel("strongest direction", color=GREY)
    a.set_ylabel("third direction", color=GREY)
    a.grid(color="#e6e6e6", lw=.8)
    a.set_axisbelow(True)
    a.tick_params(colors=GREY)
    for s in a.spines.values():
        s.set_color("#cccccc")
ax[0].set_xlim(*box[:, 0]), ax[0].set_ylim(*box[:, 1])
OFF = {"Nov": (-22, 14), "Dec": (-22, -12), "Jan": (20, 12), "Oct": (24, 4), "Feb": (-20, -12), "Mar": (0, 17), "Sep": (20, 14), "Apr": (-20, -10), "Aug": (20, -12), "Jun": (12, -16), "Jul": (22, 12), "May": (24, 2)}
for n, p in zip(N, pc):
    ax[0].annotate(n, p, xytext=OFF[n], textcoords="offset points", ha="center", va="center", fontsize=12.5, color=INK, bbox=dict(fc="white", ec="none", alpha=.75, pad=.6), zorder=5)
ax[1].add_patch(Rectangle(box[0], *(box[1] - box[0]), fill=False, ec=INK, lw=1.4, zorder=4))
top = ld[ld[:, 1].argmax()]
ax[1].annotate("size of the whole\nleft picture:\nall months are here", xy=(box[0, 0], box[1, 1]), xytext=(.03, .87), textcoords="axes fraction", fontsize=12.5, color=INK, va="center",
               arrowprops=dict(arrowstyle="-", color=GREY, lw=1))
ax[1].annotate("no question\nlands here", xy=top, xytext=(-34, 0), textcoords="offset points", ha="right", fontsize=12.5, color=INK, va="center")
fig.text(.01, .01, "Black: averages of the 12 months. Grey: the 84 questions. Blue: the curve that we steer along. Months, layer 28, one model. The two pictures have different scales.", fontsize=11.5, color=GREY)
fig.tight_layout(rect=(0, .035, 1, 1))
fig.savefig(E / "curve_leaves_the_data.png", dpi=110)
print("C", lc.min(0), lc.max(0), "| D", ld.min(0), ld.max(0), "| months on D", pd.min(0), pd.max(0))
