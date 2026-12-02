"""E15 · Is the mid-layer loop the circle of the START value (input) rather than the answer? (CPU). Discussion: D007_2_3.

E13: for phrasings 0/1 the circle-R² loop test passes from layer ~14 on, but the answers only line up along the loop from layer 22–26.
Here, per concept × phrasing × layer (E09 data, trained model): the best loop's circle coordinate θ (E08's best-of-top-3), and the
order along θ of (a) the start value in the prompt ("entity") and (b) the answer ("result"); also the Isomap angle's order of both.
Labels only for scoring. Run via `sbatch analyze.sbatch`, never on the login node.
"""
import importlib.util, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; X_ = HERE.parent; E09 = X_ / "2026-11-21_E09_weekdays-layers" / "data"
_sp = importlib.util.spec_from_file_location("e08", X_ / "2026-11-21_E08_circle-r2-vs-random-model" / "analyze.py")
e8 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(e8); a2 = e8.a2
from safetensors.torch import load_file  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402

if __name__ == "__main__":
    out = {"note": "order = adjacent_ok of K along the angle; loop = θ of the best-of-top-3 H1 loop; iso = Isomap (k=10) angle"}
    for c, K in [("weekdays", 7), ("months", 12)]:
        rows = json.load(open(E09 / f"{c}.json")); A = load_file(str(E09 / f"{c}_trained.safetensors"))
        tpl, ent, res = (np.array([r[k] for r in rows]) for k in ["template", "entity", "result"])
        out[c] = {}
        for t in np.unique(tpl):
            m = tpl == t; out[c][int(t)] = {}
            for key in sorted(A, key=lambda k: int(k[1:])):
                X = A[key].float().numpy()[m]; r2, th, _ = e8.best_loop(X)
                iso = np.arctan2(*Isomap(n_neighbors=10, n_components=2).fit_transform(a2.prep(X)).T[::-1])
                out[c][int(t)][int(key[1:])] = {"r2": round(r2, 3),
                    "loop_order_start": a2.cyc_score(th, ent[m], K)[0], "loop_order_answer": a2.cyc_score(th, res[m], K)[0],
                    "iso_order_start": a2.cyc_score(iso, ent[m], K)[0], "iso_order_answer": a2.cyc_score(iso, res[m], K)[0],
                    "iso_spread_start": round(a2.spread(iso, ent[m], K), 3), "iso_spread_answer": round(a2.spread(iso, res[m], K), 3)}
            print(c, t, json.dumps({L: (v["iso_order_start"], v["iso_order_answer"], v["loop_order_start"], v["loop_order_answer"]) for L, v in out[c][int(t)].items()}), flush=True)
        json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
