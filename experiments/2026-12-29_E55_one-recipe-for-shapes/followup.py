"""E55 check · Why 'neither'? Swap the averages or the scatter. Uses the correct answers, only to explain. CPU, Slurm only."""
import json, os
from collections import Counter
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from safetensors.torch import load_file
from sklearn.decomposition import PCA
from recipe import features, verdict
HERE = Path(__file__).parent; X_ = HERE.parent; NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 1)); E09 = X_ / "2026-11-21_E09_weekdays-layers/data"


def load():
    out = {}
    for c, K in (("weekdays", 7), ("months", 12)):
        r = json.load(open(E09 / f"{c}.json")); i = np.array([q["template"] == 0 and q["number"] <= 7 for q in r])
        out[c] = (load_file(str(E09 / f"{c}_trained.safetensors"))["h29"].float().numpy()[i], np.array([q["result"] for q in r])[i], K)
    a = X_ / "2026-11-21_E19_letters-ages-reproduction/artifacts/age/subspace/pca_k64/result"
    out["ages"] = (load_file(str(a / "features/raw_features.safetensors"))["features"].float().numpy(), np.array([int(q["input"]["result"]) for q in json.load(open(a / "train_dataset.json"))]), None)
    return out


def draw(M, E, f, seed, scale=1.0):
    X = M + scale * E[np.random.default_rng(seed).permutation(len(E))]; e, s, _ = features(X, f["pca"], f["groups"], f["neighbours"], seed)
    return verdict(e, s, f["limit line"], f["limit loop"]), e, s


if __name__ == "__main__":
    fz = json.load(open(HERE / "frozen.json")); out = {}
    for c, (X, y, K) in load().items():
        Z = PCA(10, random_state=0).fit_transform(X - X.mean(0)); M = np.array([Z[y == v].mean(0) for v in y]); E = Z - M
        vm, ve = (M ** 2).sum(1).mean(), (E ** 2).sum(1).mean(); U = PCA(2).fit(M).components_
        P = np.c_[np.cos(2 * np.pi * y / K), np.sin(2 * np.pi * y / K)] if K else np.c_[y - y.mean(), 0 * y].astype(float)
        P = P - P.mean(0); P *= np.sqrt(vm / (P ** 2).sum(1).mean()); o = out[c] = {"n": len(X), "scatter / averages (variance)": round(float(ve / vm), 2), "right shape": "loop" if K else "line"}
        o["share of the averages' variance in their two strongest directions"] = round(float(PCA(2).fit(M).explained_variance_ratio_.sum()), 2)
        for ver in ("recipe", "without groups"):
            f = fz[ver]
            for name, (m, s) in {"A perfect shape + real scatter": (P @ U, 1.0), "B real averages + little scatter": (M, float(np.sqrt(.1 * vm / ve))), "C real averages + real scatter": (M, 1.0)}.items():
                r = Parallel(n_jobs=NJ, backend="multiprocessing")(delayed(draw)(m, E, f, i, s) for i in range(100))
                o[f"{ver} | {name}"] = {**Counter(x[0] for x in r), "median error of the repetition": round(float(np.median([x[1] for x in r])), 2), "median spread of the radius": round(float(np.median([x[2] for x in r])), 2)}
    json.dump(out, open(HERE / "results_followup.json", "w"), indent=1); print(json.dumps(out, indent=1))
