"""E22 · Labelled (supervised-style) circle check per phrasing and layer (CPU only). Discussion: D012, step 1.

Question: where the label-free pipeline finds no circle (phrasings 2/3), does a circle exist when labels ARE used?
Data: E09's saved activations (Llama-3.1-8B trained + 5 random-init seeds; hidden_states 2..32 and 29; last token;
weekdays 4 x 98 prompts, months 4 x 132 prompts; E02's four phrasings).

Per concept x phrasing x layer x labelling (labels = "answer" (true result), "pred" (model's own answer among the values),
"start" (start value / entity)):
- centroids: mean activation per label value (classes with < 2 points are dropped; n_classes reported);
- label_r2: between-class share of the variance (how strongly the label is encoded at all), in PCA(10) space;
- circle: PCA of the centroids; order = adjacent label pairs next to each other along the angle (out of n_classes, cyclic;
  as E02's cyc_score), taken in the BEST of the 6 planes spanned by centroid PCs 1-4 (v2; order_top2 = PC1-PC2 only, as v1);
  plane_var = share of centroid variance in the PC1-PC2 plane,
  radius_cv = sd/mean of the centroid radii in the plane (0 = perfect circle);
- null 1: 200 label permutations -> p for order and label_r2 (NOT a fair null for order: shuffling breaks the balanced
  start x offset design that the real classes have; kept for reference);
- null 2 (the one to use): the 5 random-init models, same labels and same best-of-6-planes procedure -> max order / label_r2.
- v3 "answer_minus_start": the answer circle after subtracting each start value's mean (removes a circle inherited from
  the start-value circle via the design: in months, answer class c never contains start c).
Also, for comparison, the label-free Isomap order (k = 10) of the true answer (as E09/E05).
Run via `sbatch analyze.sbatch`, never on the login node.
"""
import json, os
from pathlib import Path
import numpy as np
from safetensors.torch import load_file
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from joblib import Parallel, delayed
HERE = Path(__file__).parent; X_ = HERE.parent; E09 = X_ / "2026-11-21_E09_weekdays-layers" / "data"
NPERM = 200; MODELS = ["trained"] + [f"random{s}" for s in range(5)]; NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
KOF = {"weekdays": 7, "months": 12}


def prep(X, d=10):
    return PCA(n_components=d, random_state=0).fit_transform(X - X.mean(0))


def cyc_order(angle_by_class, classes):
    """adjacent pairs (cyclic in label order among present classes) that are neighbours along the angle"""
    n = len(classes); pos = {c: i for i, c in enumerate(classes)}
    order = [classes[i] for i in np.argsort(angle_by_class)]
    return int(sum(((pos[order[(i + 1) % n]] - pos[order[i]]) % n) in (1, n - 1) for i in range(n)))


def circle(Z, lab):
    classes = [c for c in np.unique(lab) if (lab == c).sum() >= 2]
    if len(classes) < 3: return dict(n_classes=len(classes), order=None, label_r2=None, plane_var=None, radius_cv=None)
    keep = np.isin(lab, classes); Z = Z[keep]; lab = lab[keep]
    C = np.array([Z[lab == c].mean(0) for c in classes])
    tot = ((Z - Z.mean(0)) ** 2).sum(); within = sum(((Z[lab == c] - C[i]) ** 2).sum() for i, c in enumerate(classes))
    Cc = C - C.mean(0); p = PCA(n_components=min(len(classes), Cc.shape[1])).fit(Cc); P2 = p.transform(Cc)[:, :2]
    ang = np.arctan2(P2[:, 1], P2[:, 0]); rad = np.linalg.norm(P2, axis=1)
    P4 = p.transform(Cc)[:, :4]; best = (-1, None)
    for i in range(P4.shape[1]):
        for j in range(i + 1, P4.shape[1]):
            o = cyc_order(np.arctan2(P4[:, j], P4[:, i]), classes)
            if o > best[0]: best = (o, f"pc{i+1}-pc{j+1}")
    return dict(n_classes=len(classes), order_top2=cyc_order(ang, classes), order=best[0], best_plane=best[1],
                label_r2=round(float(1 - within / tot), 3),
                plane_var=round(float(p.explained_variance_ratio_[:2].sum()), 3), radius_cv=round(float(rad.std() / rad.mean()), 3))


def iso_order(Z, res, K):
    a = Isomap(n_neighbors=10, n_components=2).fit_transform(Z); ang = np.arctan2(a[:, 1], a[:, 0])
    means = np.array([np.angle(np.exp(1j * ang[res == c]).mean()) for c in range(K)])
    return cyc_order(means, list(range(K)))


def cell(Zs, labs, res, K, seed):
    rng = np.random.default_rng(seed); out = {}
    for name, lab in labs.items():
        real = circle(Zs["trained"], lab)
        if real["order"] is not None:
            perm = [circle(Zs["trained"], rng.permutation(lab)) for _ in range(NPERM)]
            real["p_order_perm"] = round((1 + sum(q["order"] >= real["order"] for q in perm)) / (NPERM + 1), 4)
            real["p_r2_perm"] = round((1 + sum(q["label_r2"] >= real["label_r2"] for q in perm)) / (NPERM + 1), 4)
            rnd = [circle(Zs[m], lab) for m in MODELS[1:]]
            real["random_order_max"] = max(q["order"] for q in rnd); real["random_r2_max"] = max(q["label_r2"] for q in rnd)
        out[name] = real
    # v3: answer circle after removing the start value (subtract each start's mean): rules out a circle inherited
    # from the start-value circle through the design (months: answer class c never contains start c).
    def resid(Z, st):
        Z = Z.copy()
        for v in np.unique(st): Z[st == v] -= Z[st == v].mean(0)
        return Z
    lab = labs["answer"]; st = labs["start"]
    real = circle(resid(Zs["trained"], st), lab)
    rnd = [circle(resid(Zs[m], st), lab) for m in MODELS[1:]]
    real["random_order_max"] = max(q["order"] for q in rnd); real["random_r2_max"] = max(q["label_r2"] for q in rnd)
    out["answer_minus_start"] = real
    out["isomap_order_answer"] = iso_order(Zs["trained"], res, K)
    return out


if __name__ == "__main__":
    out = {"note": __doc__}
    for c, K in KOF.items():
        rows = json.load(open(E09 / f"{c}.json"))
        tpl = np.array([r["template"] for r in rows])
        L = {k: np.array([r[v] for r in rows]) for k, v in [("answer", "result"), ("pred", "pred_among_values"), ("start", "entity")]}
        A = {m: load_file(str(E09 / f"{c}_{m}.safetensors")) for m in MODELS}
        keys = sorted(A["trained"], key=lambda k: int(k[1:]))
        jobs = []
        for key in keys:
            for t in range(4):
                m = tpl == t
                Zs = {n: prep(A[n][key].float().numpy()[m]) for n in MODELS}
                jobs.append(((key, t), Zs, {k: v[m] for k, v in L.items()}, L["answer"][m], K, 1000 * t + int(key[1:])))
        res = Parallel(n_jobs=NJ, backend="multiprocessing")(delayed(cell)(*j[1:]) for j in jobs)
        out[c] = {}
        for (key, t), r in zip([j[0] for j in jobs], res):
            out[c].setdefault(key, {})[t] = r
            print(c, key, t, json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("order", "order_top2", "best_plane", "label_r2", "random_order_max", "random_r2_max")}) for k, v in r.items()}), flush=True)
        acc = {t: round(float(np.mean(L["pred"][tpl == t] == L["answer"][tpl == t])), 2) for t in range(4)}
        out[c]["accuracy_per_phrasing"] = acc; print(c, "accuracy", acc, flush=True)
        json.dump(out, open(HERE / "results.json", "w"), indent=1)
    print("saved results.json")
