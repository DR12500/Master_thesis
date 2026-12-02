"""E21 · Corrected two-null loop test (CPU). Discussion: D007_2_4 (APPLY a + b). Run via `sbatch analyze.sbatch`, never on the login node.

LEARNED: chosen loop's circle R² vs. 160 untrained models (E09 seeds 0-4, E12 5-19, E21 20-159); p_learned = (1 + #untrained ≥ trained)/161.
HOLE   : chosen loop's bar length vs. 200 same-covariance Gaussian clouds (same seeds as E20); p_hole = (1 + #clouds ≥ trained)/201.
LOOP   : both p ≤ alpha. Reported at alpha = 0.05 and Bonferroni alpha = 0.05/8 over the 8 tests (2 concepts × 4 phrasings).
Data: h29 per phrasing; trained activations from E09.
"""
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
e18 = load("e18", X_ / "2026-11-21_E18_topological-loop-check" / "analyze.py")
from joblib import Parallel, delayed  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
NG, NU = 200, 160; NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); A, AB = 0.05, 0.05 / 8
E09, E12 = X_ / "2026-11-21_E09_weekdays-layers" / "data", X_ / "2026-11-21_E12_more-random-seeds" / "data"


def path(c, m):
    if m == "trained": return E09 / f"{c}_trained.safetensors"
    s = int(m[6:]); return (E09 if s < 5 else E12 if s < 20 else HERE / "data") / f"{c}_{m}.safetensors"


def gauss_bars(Y, seed):
    rng = np.random.default_rng(seed); Yc = Y - Y.mean(0)
    return [e18.loop_stats(rng.normal(size=(len(Y), len(Y))) @ Yc / np.sqrt(len(Y) - 1))[2] for _ in range(NG)]


if __name__ == "__main__":
    out = {"note": f"p_learned vs {NU} untrained (floor {1/(NU+1):.4f}); p_hole vs {NG} Gaussian clouds (floor {1/(NG+1):.4f}); alpha 0.05 and Bonferroni 0.05/8", "llama": {}}
    names = ["trained"] + [f"random{s}" for s in range(NU)]
    for c in ["weekdays", "months"]:
        tpl = np.array([r["template"] for r in json.load(open(E09 / f"{c}.json"))])
        H = {m: load_file(str(path(c, m)))["h29"].float().numpy() for m in names}
        out["llama"][c] = {}
        for t in np.unique(tpl):
            msk = tpl == t
            st = Parallel(n_jobs=NJ, backend="multiprocessing")(delayed(e18.loop_stats)(H[k][msk]) for k in names)
            g = gauss_bars(H["trained"][msk], 100 * int(t))   # seed as E20 (trained model = index 0)
            r2, bar = st[0][0], st[0][1]; ur2 = np.array([u[0] for u in st[1:]])
            pl = (1 + int((ur2 >= r2).sum())) / (NU + 1); ph = (1 + sum(x >= bar for x in g)) / (NG + 1)
            v = {"r2": round(r2, 3), "untrained_r2_mean_sd_max": [round(float(ur2.mean()), 3), round(float(ur2.std()), 3), round(float(ur2.max()), 3)],
                 "z": round(float((r2 - ur2.mean()) / ur2.std()), 2), "p_learned": round(pl, 4),
                 "bar": round(bar, 3), "gauss_bar_max": round(float(max(g)), 3), "p_hole": round(ph, 4),
                 "LOOP_005": bool(pl <= A and ph <= A), "LOOP_bonf": bool(pl <= AB and ph <= AB)}
            out["llama"][c][int(t)] = v
            print("llama", c, t, json.dumps(v), flush=True)
    json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
