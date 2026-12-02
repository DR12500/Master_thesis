"""E09 · Weekdays circle across layers (CPU). Discussion: D007_1_2 (months counterpart: E05).

Per layer (hidden_states 2..32, 29) and per template (98 prompts each):
- Isomap (k=10) angle → order of the 7 answers (adjacent_ok of 7) + spread, as in E02/E03/E05 (labels only for scoring);
- E08's loop test: best-of-top-3 circle R² (persistent cohomology) for the trained model vs. the 5 random-init models
  on the same prompts and layer; loop found = trained R² > max random R².
Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent
_sp = importlib.util.spec_from_file_location("e08", X_ / "2026-11-21_E08_circle-r2-vs-random-model" / "analyze.py")
e8 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(e8); a2 = e8.a2
from safetensors.torch import load_file  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402
K = 7; MODELS = ["trained"] + [f"random{s}" for s in range(5)]


def iso(X, res):
    ang = np.arctan2(*Isomap(n_neighbors=10, n_components=2).fit_transform(a2.prep(X)).T[::-1])
    return a2.cyc_score(ang, res, K)[0], round(a2.spread(ang, res, K), 3)


if __name__ == "__main__":
    rows = json.load(open(HERE / "data" / "weekdays.json"))
    tpl = np.array([r["template"] for r in rows]); res = np.array([r["result"] for r in rows])
    A = {m: load_file(str(HERE / "data" / f"weekdays_{m}.safetensors")) for m in MODELS}
    out = {"note": "per layer, per template; order = adjacent_ok of 7 (Isomap k=10); spread 0 tight; loop = trained circle R² > max of 5 random"}
    for key in sorted(A["trained"], key=lambda k: int(k[1:])):
        out[key] = {}
        for t in np.unique(tpl):
            m = tpl == t; X = {n: A[n][key].float().numpy()[m] for n in MODELS}
            o, sp = iso(X["trained"], res[m]); r2 = {n: round(e8.best_loop(X[n])[0], 3) for n in MODELS}
            rmax = max(r2[f"random{s}"] for s in range(5))
            out[key][int(t)] = {"order": o, "spread": sp, "r2_trained": r2["trained"], "r2_random_max": rmax,
                                "loop_found": bool(r2["trained"] > rmax), "order_random0": iso(X["random0"], res[m])[0]}
        print(key, json.dumps(out[key]), flush=True)
        json.dump(out, open(HERE / "results.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Ls = [int(k[1:]) for k in out if k.startswith("h")]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for t in range(4):
        ax[0].plot(Ls, [out[f"h{L}"][t]["order"] for L in Ls], "o-", label=f"template {t}")
        ax[1].plot(Ls, [out[f"h{L}"][t]["spread"] for L in Ls], "o-")
        ax[2].plot(Ls, [out[f"h{L}"][t]["r2_trained"] - out[f"h{L}"][t]["r2_random_max"] for L in Ls], "o-")
    ax[0].set_title("order (adjacent weekdays, of 7)"); ax[1].set_title("spread (0 = tight)")
    ax[2].set_title("circle R²: trained − max random (> 0 = loop)"); ax[2].axhline(0, c="k", ls="--", lw=.8)
    for a in ax: a.set_xlabel("hidden_states index (29 = causalab layer 28)")
    ax[0].legend(); fig.tight_layout(); fig.savefig(HERE / "figure.png", dpi=110)
    print("saved results.json, figure.png")
