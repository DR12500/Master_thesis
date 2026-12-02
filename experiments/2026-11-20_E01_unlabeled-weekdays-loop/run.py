"""E01 · Unlabeled weekdays loop (RQ1 in miniature). Discussion: D007.

Question: from the cached Llama-3.1-8B activations (layer 28, last token, 49 weekday
prompts), can we find the weekday circle WITHOUT labels?
  (a) persistent homology: is there one clearly persistent loop (H1)?
  (b) Isomap (unsupervised): does the angle on the 2D embedding order the prompts
      Mon -> Tue -> ... -> Sun (up to rotation/reflection)?
Labels (`result`, `entity`) are used ONLY afterwards, to score (b) and to read the answer.
Null baseline: the same pipeline on column-shuffled activations (destroys joint structure,
keeps each dimension's distribution).

Run: ~/Master_thesis/causalab/.venv/bin/python run.py   (ripser is in ./pylib, appended to sys.path)
"""
import json, sys, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.append(str(HERE / "pylib"))  # append (not prepend) so the venv's numpy/scipy win
from ripser import ripser  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402

ART = Path.home() / "causalab/artifacts/natural_domains_arithmetic/llama31_8b/weekdays/subspace/pca_k64/result"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
rng = np.random.default_rng(0)

# ---- data (no labels used until scoring) -----------------------------------------
import torch  # safetensors bf16 needs torch
from safetensors.torch import load_file as load_t  # noqa: E402
X = load_t(str(ART / "features/raw_features.safetensors"))["features"].float().numpy()  # (49, 4096)
meta = json.load(open(ART / "train_dataset.json"))
labels = {k: np.array([DAYS.index(m["input"][k]) for m in meta]) for k in ["result", "entity"]}


def prep(X, d=10):
    """Unsupervised preprocessing: center + PCA to d dims (no labels)."""
    return PCA(n_components=d, random_state=0).fit_transform(X - X.mean(0))


def h1(Z):
    """Persistence of H1 (loops): sorted bar lengths, longest first."""
    dg = ripser(Z, maxdim=1)["dgms"][1]
    life = np.sort(dg[:, 1] - dg[:, 0])[::-1] if len(dg) else np.array([0.0])
    return life


def isomap_angle(Z, k):
    E = Isomap(n_neighbors=k, n_components=2).fit_transform(Z)
    E = E - E.mean(0)
    return np.arctan2(E[:, 1], E[:, 0]), E


def cyclic_order_score(angle, lab):
    """Score how well the angle orders the 7 classes cyclically, up to rotation + reflection.
    Returns (n_correct_neighbours out of 7, order of class mean angles)."""
    means = np.array([np.angle(np.exp(1j * angle[lab == c]).mean()) for c in range(7)])
    order = list(np.argsort(means))  # classes sorted by angle
    # count adjacent pairs in the found cycle that are also adjacent in Mon..Sun cycle
    adj = sum(((order[(i + 1) % 7] - order[i]) % 7) in (1, 6) for i in range(7))
    return int(adj), [DAYS[i][:3] for i in order]


def within_class_spread(angle, lab):
    """Mean circular spread of each class (0 = all prompts of a class at the same angle)."""
    return float(np.mean([1 - abs(np.exp(1j * angle[lab == c]).mean()) for c in range(7)]))


out = {}
for name, data in [("real", X), ("null_shuffled", np.column_stack([rng.permutation(c) for c in X.T]))]:
    Z = prep(data)
    life = h1(Z)
    r = {"h1_top3": [round(float(v), 3) for v in life[:3]],
         "h1_ratio_1st_to_2nd": round(float(life[0] / max(life[1], 1e-9)), 2) if len(life) > 1 else None,
         "pca_var_explained_10": round(float(PCA(10).fit(data - data.mean(0)).explained_variance_ratio_.sum()), 3),
         "isomap": {}}
    for k in [5, 7, 10, 14]:
        ang, _ = isomap_angle(Z, k)
        r["isomap"][k] = {
            v: dict(zip(["adjacent_ok_of_7", "order"], cyclic_order_score(ang, labels[v])))
            | {"within_class_spread": round(within_class_spread(ang, labels[v]), 3)}
            for v in ["result", "entity"]}
    out[name] = r

# also: plain 2D PCA angle (no Isomap) as the simplest baseline
ang_pca = np.arctan2(*prep(X, 2).T[::-1])
out["real_pca2_baseline"] = {v: cyclic_order_score(ang_pca, labels[v]) for v in ["result", "entity"]}

json.dump(out, open(HERE / "results.json", "w"), indent=1)
print(json.dumps(out, indent=1))

# ---- figure ----------------------------------------------------------------------
import matplotlib; matplotlib.use("Agg")  # noqa: E401
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
_, E = isomap_angle(prep(X), 7)
cm = plt.get_cmap("hsv")
for c in range(7):
    m = labels["result"] == c
    ax[0].scatter(E[m, 0], E[m, 1], color=cm(c / 7), label=DAYS[c][:3], s=40)
ax[0].set_title("Isomap (k=7) of raw activations\ncolour = answer day (added AFTER fitting)")
ax[0].legend(fontsize=7)
for i, (name, data) in enumerate([("real", X), ("null (shuffled)", np.column_stack([rng.permutation(c) for c in X.T]))]):
    dg = ripser(prep(data), maxdim=1)["dgms"][1]
    ax[i + 1].scatter(dg[:, 0], dg[:, 1], s=15)
    lim = max(dg.max() if len(dg) else 1, 1e-3) * 1.05
    ax[i + 1].plot([0, lim], [0, lim], "k--", lw=0.8)
    ax[i + 1].set_title(f"H1 persistence diagram: {name}\n(far from diagonal = persistent loop)")
    ax[i + 1].set_xlabel("birth"); ax[i + 1].set_ylabel("death")
fig.tight_layout(); fig.savefig(HERE / "figure.png", dpi=120)
print("saved", HERE / "figure.png")
