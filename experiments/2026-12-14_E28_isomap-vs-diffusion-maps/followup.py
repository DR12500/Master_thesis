"""E28 follow-up, added AFTER seeing the main results (exploratory): is the low single-point score due to wrong model answers?
Scores the same coordinates against the model's own answer, and repeats with offsets 1-7 only (causalab's range)."""
import json
import numpy as np
from analyze import *
out = {}
for c, K in KOF.items():
    rows = json.load(open(E09 / f"{c}.json")); g = lambda k: np.array([r[k] for r in rows])
    ms = ["trained"] + [f"random{s}" for s in range(5)]
    A = {m: load_file(str(E09 / f"{c}_{m}.safetensors"))["h29"].float().numpy() for m in ms}
    for t in range(3):
        for rng_name, hi in (("all", 99), ("1-7", 7)):
            i = (g("template") == t) & (g("number") <= hi); lab, pred = g("result")[i], g("pred_among_values")[i]; ok = lab == pred
            Z = prep(A["trained"][i]); e = {"n": int(i.sum()), "accuracy": float(ok.mean())}
            for m, f in METHODS.items():
                Y = f(Z); th = angle_rank(Y)
                e[m] = {"true": R(th, lab, K), "model_answer": R(th, pred, K), "order_of_means": cyc(Y[:, :2], lab, K),
                        "correct_prompts_only_scored": R(th[ok], lab[ok], K),
                        "untrained_max_true": max(score(f(prep(A[r][i])), lab, K) for r in ms[1:])}
            out[f"{c}_w{t}_{rng_name}"] = e; print(c, t, rng_name, json.dumps(e, default=lambda x: x), flush=True)
json.dump(out, open(HERE / "results_followup.json", "w"), indent=1)
