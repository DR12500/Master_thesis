"""E54 · picture: where the 12 months sit on the curve, and what the trips cost. CPU, Slurm only."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import E, OLD, load_curve

N = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
BLUE, LINE, INK, GREY, RED = "#2379e0", "#9a9a9a", "#1a1a1a", "#666666", "#c0392b"
R = json.load(open(E / "results.json"))["runs"]
ROOTS = {"E52 D": OLD, "a": E / "artifacts/a/months", "b": E / "artifacts/b/months"}
TITLES = {"E52 D": "E52: wrong order,\nuneven spacing", "a": "(a) wrong order,\neven spacing", "b": "(b) right order,\neven spacing"}
plt.rcParams.update({"font.size": 12.5, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(2, 3, figsize=(13, 7.6), height_ratios=[3.4, 1])
t = np.linspace(0, 2 * np.pi, 400)
for k, name in enumerate(ROOTS):
    a = ax[0, k]
    pos = load_curve(ROOTS[name])[0][:, 0].numpy()
    pos = pos - pos[0]  # January on top; clockwise
    a.plot(np.sin(t), np.cos(t), color=BLUE, lw=2.5, zorder=1)
    order = np.argsort(np.mod(pos, 2 * np.pi))
    groups = [[order[0]]]
    for i in order[1:]:
        (groups[-1].append(i) if np.mod(pos[i], 2 * np.pi) - np.mod(pos[groups[-1][-1]], 2 * np.pi) < .12 else groups.append([i]))
    if len(groups) > 1 and 2 * np.pi - np.mod(pos[groups[-1][-1]], 2 * np.pi) < .12:
        groups[0] = groups.pop() + groups[0]
    for g in groups:
        p = np.angle(np.exp(1j * pos[g]).mean())
        tight = len(g) > 1
        a.scatter(np.sin(pos[g]), np.cos(pos[g]), s=60, color=RED if tight else INK, zorder=3, edgecolor="white", linewidth=.8)
        a.text(1.13 * np.sin(p), 1.13 * np.cos(p), " + ".join(N[i] for i in g), color=RED if tight else INK, ha="left" if np.sin(p) > .25 or (name == "E52 D" and g == [5]) else "right" if np.sin(p) < -.2 else "center",
               va="bottom" if np.cos(p) > .8 else "top" if np.cos(p) < -.8 else "center", fontweight="bold" if tight else "normal")
    a.set_aspect("equal"), a.axis("off"), a.set_xlim(-1.75, 1.75), a.set_ylim(-1.3, 1.42)
    a.set_title(TITLES[name], fontweight="bold", fontsize=14, color=INK)
    b = ax[1, k]
    c, li = R[name]["energy curve"], R[name]["energy line"]
    b.barh([1, 0], [c, li], color=[BLUE, LINE], height=.62)
    for y, v in ((1, c), (0, li)):
        b.text(v + .08, y, f"{v:.2f}", va="center", color=INK, fontweight="bold")
    b.set_yticks([1, 0], ["curve", "line"]), b.set_xlim(0, 5.6), b.set_xticks([])
    b.tick_params(length=0, colors=INK)
    for s in b.spines.values():
        s.set_visible(False)
    b.set_title({"E52 D": "Energy: the line wins", "a": "Energy: no clear winner", "b": "Energy: the curve wins"}[name], loc="left", fontsize=13, color=INK)
fig.text(.012, .012, "Top: where the 12 months sit on the steering curve; red = almost on the same spot. Bottom: energy, lower = better; mean over 50 trips, same ruler everywhere.\nMonths, wording D, layer 28, one model.", fontsize=10.8, color=GREY)
fig.tight_layout(rect=(0, .06, 1, 1))
fig.savefig(E / "order_or_spacing.png", dpi=110, bbox_inches="tight", pad_inches=.2)
