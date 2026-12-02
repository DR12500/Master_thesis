"""E20 · Two-null loop test on Llama (D007_2_4, option a). CPU only; run via `sbatch analyze.sbatch`, never on the login node.

E18: requiring a real hole (H1 bar length) fixes the synthetic false positives, but against untrained models it rejects the
real Llama circles, because untrained models have holes as long. So each question gets its own null:
  LEARNED : chosen loop's circle R² > best R² of every untrained model (20 seeds)            [as E12/E18 "R2"]
  HOLE    : chosen loop's bar length > longest bar of every Gaussian cloud with the same covariance (20 clouds)
  LOOP    : LEARNED and HOLE.
Sanity check: does each untrained model's own cloud pass HOLE against its own Gaussian nulls?
(If yes, HOLE only says "there is a hole", and LEARNED is what separates trained from untrained.)
Synthetic data: E18's BOTH column already is this test (no untrained model exists there; both nulls are Gaussian).
Data: E02 prompts, h29, per phrasing; trained + random0-19 from E09/E12.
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
NG = int(os.environ.get("NG", 20))  # Gaussian clouds per test (b: 200)
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
OUT = "results.json" if NG == 20 else f"results_ng{NG}.json"


def gauss_bars(Y, seed):
    rng = np.random.default_rng(seed); Yc = Y - Y.mean(0)
    return [e18.loop_stats(rng.normal(size=(len(Y), len(Y))) @ Yc / np.sqrt(len(Y) - 1))[2] for _ in range(NG)]


def one(Y, seed):
    s = e18.loop_stats(Y); g = gauss_bars(Y, seed)
    return {"r2": s[0], "bar": s[1], "gauss_bar_max": float(max(g)), "hole": bool(s[1] > max(g)),
            "p_hole": (1 + sum(x >= s[1] for x in g)) / (NG + 1)}


if __name__ == "__main__":
    E09, E12 = X_ / "2026-11-21_E09_weekdays-layers" / "data", X_ / "2026-11-21_E12_more-random-seeds" / "data"
    out = {"note": f"LEARNED = R² vs 20 untrained; HOLE = bar vs {NG} same-covariance Gaussians; LOOP = both. h29.", "llama": {}}
    for c in ["weekdays", "months"]:
        tpl = np.array([r["template"] for r in json.load(open(E09 / f"{c}.json"))])
        names = ["trained"] + [f"random{s}" for s in range(20)]
        H = {m: load_file(str((E09 if m == "trained" or int(m[6:]) < 5 else E12) / f"{c}_{m}.safetensors"))["h29"].float().numpy() for m in names}
        out["llama"][c] = {}
        for t in np.unique(tpl):
            msk = tpl == t
            st = Parallel(n_jobs=NJ, backend="multiprocessing")(delayed(one)(H[k][msk], 100 * int(t) + i) for i, k in enumerate(names))
            tr, un = st[0], st[1:]
            nr2 = max(u["r2"] for u in un)
            v = {"r2": round(tr["r2"], 3), "untrained_r2_max": round(nr2, 3), "p_learned": (1 + sum(u["r2"] >= tr["r2"] for u in un)) / 21,
                 "bar": round(tr["bar"], 3), "gauss_bar_max": round(tr["gauss_bar_max"], 3), "p_hole": round(tr["p_hole"], 3),
                 "LEARNED": bool(tr["r2"] > nr2), "HOLE": tr["hole"], "LOOP": bool(tr["r2"] > nr2 and tr["hole"]),
                 "untrained_pass_HOLE": f"{sum(u['hole'] for u in un)}/20"}
            out["llama"][c][int(t)] = v
            print("llama", c, t, json.dumps(v), flush=True)
    json.dump(out, open(HERE / OUT, "w"), indent=1)
    print("saved", OUT)
