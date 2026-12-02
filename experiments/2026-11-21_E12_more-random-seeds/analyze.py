"""E12 · Loop test with 20 untrained models instead of 5 (CPU). Discussion: D007_2_2.

Per concept × phrasing (E02 prompts, h29; = E10's label-free groups, which match the phrasings exactly):
best-of-top-3 circle R² (E08) for the trained model and for 20 random-init models (E09 seeds 0..4 + E12 seeds 5..19).
p = (1 + #random R² ≥ trained R²) / 21; loop found if p < 0.05 (= trained beats all 20). Also the random R² distribution
(mean, sd, max) and z = (trained − mean) / sd. Checks whether E08's "beats all 5" verdicts hold with a 4× larger null.
Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent; E09 = X_ / "2026-11-21_E09_weekdays-layers" / "data"
_sp = importlib.util.spec_from_file_location("e08", X_ / "2026-11-21_E08_circle-r2-vs-random-model" / "analyze.py")
e8 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(e8)
from joblib import Parallel, delayed  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
SEEDS = range(20)


def path(c, m): return (E09 if m == "trained" or int(m[6:]) < 5 else HERE / "data") / f"{c}_{m}.safetensors"


def r2(X): return e8.best_loop(X)[0]


if __name__ == "__main__":
    out = {"note": "h29, per phrasing; p = (1 + #random >= trained)/21; loop_found = p < 0.05"}
    for c in ["weekdays", "months"]:
        tpl = np.array([r["template"] for r in json.load(open(E09 / f"{c}.json"))])
        H = {m: load_file(str(path(c, m)))["h29"].float().numpy() for m in ["trained"] + [f"random{s}" for s in SEEDS]}
        out[c] = {}
        for t in np.unique(tpl):
            m = tpl == t
            vals = Parallel(n_jobs=4, backend="multiprocessing")(delayed(r2)(H[k][m]) for k in H)
            tr, rnd = vals[0], np.array(vals[1:])
            p = (1 + int((rnd >= tr).sum())) / (1 + len(rnd))
            out[c][int(t)] = {"r2_trained": round(tr, 3), "r2_random_mean": round(float(rnd.mean()), 3), "r2_random_sd": round(float(rnd.std()), 3),
                              "r2_random_max": round(float(rnd.max()), 3), "r2_random_max_first5": round(float(rnd[:5].max()), 3),
                              "z": round(float((tr - rnd.mean()) / rnd.std()), 2), "p": round(p, 3), "loop_found": bool(p < 0.05),
                              "r2_random_all": [round(float(v), 3) for v in rnd]}
            print(c, t, json.dumps({k: v for k, v in out[c][int(t)].items() if k != "r2_random_all"}), flush=True)
        json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
