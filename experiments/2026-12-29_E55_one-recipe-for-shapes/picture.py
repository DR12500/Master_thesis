"""E55 · Picture: what the recipe sees. Top: artificial shapes. Bottom: the real concepts. CPU, Slurm only."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from calibrate import sample
from recipe import features, verdict
HERE = Path(__file__).parent; f = json.load(open(HERE / "frozen.json"))["recipe"]; K = json.load(open(HERE / "logs/coordinates.json")); R = json.load(open(HERE / "results.json"))["recipe"]["main"]
INK, SOFT, BLUE = "#1f2328", "#6b7280", "#2a78d6"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]; MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
fig, ax = plt.subplots(2, 3, figsize=(12, 9.4)); fig.patch.set_facecolor("white")


def dots(a, Y):
    Y = np.unique(Y.round(4), axis=0); a.scatter(Y[:, 0], Y[:, 1], s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    a.set_xlim(-2.6, 2.6); a.set_ylim(-2.6, 2.6); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_color("#d7dbe0")


for a, (kind, n) in zip(ax[0], [("circle", 84), ("bent", 84), ("cloud", 84)]):
    e, s, Y = features(sample(kind, n, .25, 3), f["pca"], f["groups"], f["neighbours"]); dots(a, Y)
    a.set_title(f"Artificial {({'circle': 'loop', 'bent': 'line', 'cloud': 'cloud'})[kind]}\nrecipe says: {verdict(e, s, f['limit line'], f['limit loop'])}", fontsize=13, color=INK)
for a, c in zip(ax[1], ("weekdays", "months", "ages")):
    d = K[f"recipe|{c}"]; Y, y = np.array(d["Y"]), np.array(d["answer"]); dots(a, Y)
    names = DAYS if c == "weekdays" else MON if c == "months" else None
    U = np.unique(Y.round(4), axis=0)
    placed = []
    for u in U[np.argsort(-np.linalg.norm(U, axis=1))]:               # most frequent answer in this small group (median age); outer dots first
        w = y[(np.abs(Y - u) < 1e-3).all(1)]; t = names[np.bincount(w).argmax()] if names else str(int(np.median(w)))
        p = u + np.array([.4, .28]) * u / (np.linalg.norm(u) + 1e-9)
        if any(abs(p[0] - q[0]) < .5 and abs(p[1] - q[1]) < .24 for q in placed) or any(abs(p[0] - q[0]) < .27 and abs(p[1] - q[1]) < .15 for q in U if not np.allclose(q, u)): continue   # no overlapping labels
        placed.append(p); a.annotate(t, u, xytext=p, ha="center", va="center", fontsize=10, color=INK, zorder=4)
    a.set_title(f"{c.capitalize()} (expected: {'line' if c == 'ages' else 'loop'})\nrecipe says: {R[c]['verdict']}", fontsize=13, color=INK)
fig.suptitle("What the recipe sees: each dot is one small group of questions", fontsize=16, color=INK, y=.985)
fig.text(.5, .012, "Labels: the most frequent correct answer in the group (ages: the middle one), added afterwards.\nThe recipe does not know them. Some are left out to avoid overlaps.", ha="center", fontsize=10.5, color=SOFT)
fig.subplots_adjust(left=.02, right=.98, bottom=.07, top=.885, hspace=.2, wspace=.06); fig.savefig(HERE / "what_the_recipe_sees.png", dpi=110)
