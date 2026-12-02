"""E18 · Loop test + topological check: does the loop enclose a real hole? (CPU). Discussion: D007_2_4 (option a).

E14/E16: circle R² alone is sensitive but not specific (spheres, disks "have loops": a circle fits, but there is no hole).
Here each test records, for the chosen loop (best R² among the top-3 H1 bars), also its bar length = how long the hole persists,
normalised by the median pairwise distance (scale-free). Pass criteria, each against the same null as before:
  R2   : chosen loop's R² > the null's best R² in every null sample (as E08/E12/E16);
  TOPO : chosen loop's bar length > the longest bar in every null sample;
  BOTH : R2 and TOPO.
Data: (1) E16's synthetic zoo (paper's construction; null = 19 same-covariance Gaussian clouds; pure and mixed views; 5 reps);
      (2) Llama, h29 per phrasing (E02 prompts; null = the 20 untrained models from E09 + E12).
Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
e8 = load("e08", X_ / "2026-11-21_E08_circle-r2-vs-random-model" / "analyze.py"); a2 = e8.a2
e16 = load("e16", X_ / "2026-11-21_E16_paper-manifold-zoo" / "analyze.py")
from joblib import Parallel, delayed  # noqa: E402
from ripser import ripser  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402
P = e8.P


def loop_stats(X):
    """(best R² among top-3 bars, normalised length of that bar, normalised length of the longest bar)"""
    Z = a2.prep(X); Z = Z - Z.mean(0); d = pdist(Z); D = squareform(d); med = np.median(d)
    r = ripser(Z, maxdim=1, coeff=P, do_cocycles=True); dg = r["dgms"][1]
    if len(dg) == 0: return 0.0, 0.0, 0.0
    life = dg[:, 1] - dg[:, 0]; o = np.argsort(life)[::-1][:3]
    r2s = [e8.circ(Z, D, dg, r["cocycles"][1], i)[0] for i in o]; j = int(np.argmax(r2s))
    return float(r2s[j]), float(life[o[j]] / med), float(life[o[0]] / med)


def verdict(real, nulls):
    r2, bar, _ = real; nr2 = max(n[0] for n in nulls); nbar = max(n[2] for n in nulls)
    return {"r2": round(r2, 3), "bar": round(bar, 3), "null_r2_max": round(nr2, 3), "null_bar_max": round(nbar, 3),
            "R2": bool(r2 > nr2), "TOPO": bool(bar > nbar), "BOTH": bool(r2 > nr2 and bar > nbar)}


def synth(i, rep):
    rng = np.random.default_rng(1000 * i + rep)
    rows = np.where((e16.ACT == i).any(1))[0]; idx = rng.choice(rows, e16.N, replace=False)
    out = {"kind": e16.INST[i]["kind"], "variant": e16.INST[i]["j"], "rep": rep}
    for view, Y in [("pure", e16.M[i, idx].astype(float)), ("mixed", e16.X[idx])]:
        Yc = Y - Y.mean(0)
        nulls = [loop_stats(rng.normal(size=(len(Y), len(Y))) @ Yc / np.sqrt(len(Y) - 1)) for _ in range(e16.NNULL)]
        out[view] = verdict(loop_stats(Y), nulls)
    return out


if __name__ == "__main__":
    res = Parallel(n_jobs=4, backend="multiprocessing", verbose=5)(delayed(synth)(i, r) for i in range(len(e16.INST)) for r in range(e16.REPS))
    summ = {}
    for k, h1 in e16.TRUE_H1.items():
        rr = [x for x in res if x["kind"] == k]; summ[k] = {"true_loops": h1}
        for view in ["pure", "mixed"]:
            summ[k][view] = {c: f"{sum(x[view][c] for x in rr)}/{len(rr)}" for c in ["R2", "TOPO", "BOTH"]}
        print(k, json.dumps(summ[k]), flush=True)
    out = {"note": "R2 / TOPO / BOTH = share of tests passing; synthetic null = 19 same-covariance Gaussians; llama null = 20 untrained models",
           "synthetic": {"summary": summ, "runs": res}, "llama": {}}
    E09, E12 = X_ / "2026-11-21_E09_weekdays-layers" / "data", X_ / "2026-11-21_E12_more-random-seeds" / "data"
    for c in ["weekdays", "months"]:
        tpl = np.array([r["template"] for r in json.load(open(E09 / f"{c}.json"))])
        H = {m: load_file(str((E09 if m == "trained" or int(m[6:]) < 5 else E12) / f"{c}_{m}.safetensors"))["h29"].float().numpy()
             for m in ["trained"] + [f"random{s}" for s in range(20)]}
        out["llama"][c] = {}
        for t in np.unique(tpl):
            m = tpl == t
            st = Parallel(n_jobs=4, backend="multiprocessing")(delayed(loop_stats)(H[k][m]) for k in H)
            out["llama"][c][int(t)] = verdict(st[0], st[1:])
            print("llama", c, t, json.dumps(out["llama"][c][int(t)]), flush=True)
    json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
