"""E47 · Saved trips measured again with only the names, scaled to 100 %. Built from E46's rescore.py. CPU, Slurm only."""
import glob
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.stats import ttest_rel
from sklearn.decomposition import PCA

sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.methods.scores import distance_from_behavior_manifold as M  # noqa: E402
from causalab.methods.spline.belief_fit import _prob_to_hellinger, fit_belief_tps_pca, load_output_manifold  # noqa: E402
from causalab.methods.spline.builders import build_spline_manifold  # noqa: E402

torch.set_num_threads(4)
HERE = Path(__file__).resolve().parent
X = HERE.parent
NAMES = {"weekdays": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
         "months": "January February March April May June July August September October November December".split()}
CASES = {
    "weekdays w0": ("weekdays", "2026-12-09_E26_step-swappable-pipeline/artifacts/weekdays_supervised/weekdays"),
    "weekdays w1": ("weekdays", "2026-12-03_E25_supervised-pipeline-wording1/artifacts/weekdays/weekdays"),
    "weekdays w2": ("weekdays", "2026-12-02_E23_supervised-pipeline-wording2/artifacts/weekdays/weekdays"),
    "weekdays w2, right order (E45)": ("weekdays", "2026-12-21_E45_circle-limit-wording2/artifacts/weekdays/weekdays"),
    "weekdays w2 + It will be (E31)": ("weekdays", "2026-12-15_E31_weekdays-wording2-answer-prefix/artifacts/weekdays/weekdays"),
    "months w0": ("months", "2026-11-21_E11_months-supervised-reproduction/artifacts/months"),
    "months w1": ("months", "2026-12-03_E25_supervised-pipeline-wording1/artifacts/months/months"),
    "months w2": ("months", "2026-12-02_E23_supervised-pipeline-wording2/artifacts/months/months"),
    "months w2, order given (E30)": ("months", "2026-12-15_E30_wording2-correct-order/artifacts/months/months"),
    "months w2 + It will be (E24)": ("months", "2026-12-03_E24_months-wording2-answer-prefix/artifacts/months/months")}


def right_order_ruler(avg, K):
    return build_spline_manifold(control_points=torch.arange(K).float()[:, None], centroids=_prob_to_hellinger(avg).float(), intrinsic_dim=1,
                                 ambient_dim=avg.shape[1], smoothness=0.0, device="cpu", periodic_dims=[0], periods=[float(K)], sphere_project=True)


def default_ruler(dists, avg):
    pca = PCA(n_components=3).fit(dists.clamp(min=0).sqrt().numpy())
    with tempfile.TemporaryDirectory() as tmp:
        return fit_belief_tps_pca(avg, pca, 1, 0.0, tmp)["manifold"]


def order_on(ruler, K):
    u = ruler.control_points[:, 0].numpy()
    seq = np.argsort(u)
    closed = bool(ruler.periodic_dims)
    n = K if closed else K - 1
    return closed, int(sum((seq[(i + 1) % K] - seq[i]) % K in (1, K - 1) for i in range(n))), n


def energy(P, ruler):
    W = ruler.centroids.shape[-1]
    a = M._pad_to_simplex(P, W)
    with torch.no_grad():
        d = M.hellinger_distance_to_manifold(a.reshape(-1, W), ruler).reshape(a.shape[:3]).cpu()
    return M._hellinger_to_bhattacharyya(d).sum(1).mean(1).double().numpy()


def right_days(P, pairs, K):
    """Pairs with names in between: how many trips show all of them, and how many show a wrong one (most likely name per step)."""
    top = P.mean(2)[..., :K].argmax(-1).numpy()
    full = wrong = n = 0
    for (i, j), t in zip(pairs, top):
        ways = [[(i + s * k) % K for k in range((s * (j - i)) % K + 1)] for s in (1, -1)]
        m = min(map(len, ways))
        ok = [set(w) for w in ways if len(w) == m]
        n += m > 2
        full += m > 2 and any(w <= set(t) for w in ok)
        wrong += not any(set(t) <= w for w in ok)
    return {"names in between": n, "shows all of them": full, "shows a wrong name": wrong, "of": len(pairs)}


out = {}
for case, (dom, sub) in CASES.items():
    root, K = X / sub, len(NAMES[dom])
    data = [d["input"] for d in json.load(open(root / "subspace/pca_k64/result/train_dataset.json"))]
    dists = load_file(str(root / "output_manifold/per_example_output_dists.safetensors"))["dists"].float()
    true = np.array([NAMES[dom].index(d["result"]) for d in data])
    assert len(dists) == len(data) and dists.shape[1] == K + 1, dists.shape
    only = dists[:, :K] / dists[:, :K].sum(1, keepdim=True)
    avg = {k: torch.stack([v[torch.from_numpy(true == c)].mean(0) for c in range(K)]) for k, v in (("8", dists), ("names", only))}
    saved, _ = load_output_manifold(str(root), "spline_s0.0/result")
    rulers = {("8", "as before"): saved, ("8", "right order"): right_order_ruler(avg["8"], K),
              ("names", "as before"): default_ruler(only, avg["names"]), ("names", "right order"): right_order_ruler(avg["names"], K)}
    r = {"questions": len(data), "share on names": float(dists[:, :K].sum(1).mean()), "one name has more than all other words together": float((dists.argmax(1) < K).float().mean()),
         "the right name has more than all other words together": float((dists.argmax(1).numpy() == true).mean()), "right among the names": float((dists[:, :K].argmax(1).numpy() == true).mean()),
         "ruler: closed, neighbours right, of": {" | ".join(k): order_on(v, K) for k, v in rulers.items()}, "energy": {}, "trips": {}}
    d = Path(glob.glob(f"{root}/path_steering/*/*/*/result")[0])
    P, E = {}, {}
    for mode in ("geometric", "linear"):
        f = d / "paths" / mode
        p = load_file(str(f / "pair_distributions.safetensors"))["pair_distributions"].float()
        pairs = [tuple(q) for q in json.load(open(f / "pairs.json"))["pairs"]][:len(p)]
        ref = load_file(str(d / "criteria/distance_from_behavior_manifold" / mode / "per_pair_scores.safetensors"))["value"][:len(p)].numpy()
        q = p[..., :K]
        P["8", mode], P["names", mode] = p, q / q.sum(-1, keepdim=True)
        r["trips"][mode] = right_days(p, pairs, K)
        for (prob, ruler), obj in rulers.items():
            E[prob, ruler, mode] = energy(P[prob, mode], obj)
        r[f"check {mode}"] = float(np.abs(E["8", "as before", mode] - ref).max())
    r["check ok"] = max(r["check geometric"], r["check linear"]) < 0.01
    for prob, ruler in rulers:
        c, l = E[prob, ruler, "geometric"], E[prob, ruler, "linear"]
        t = ttest_rel(c, l)
        r["energy"][f"{prob} | ruler {ruler}"] = {"curve": float(c.mean()), "line": float(l.mean()), "sd curve": float(c.std(ddof=1)), "sd line": float(l.std(ddof=1)),
                                                 "n": len(c), "curve lower in": int((c < l).sum()), "p": float(t.pvalue), "curve wins": bool(c.mean() < l.mean() and t.pvalue < .01)}
    out[case] = r
    print(f"\n== {case}: check {'OK' if r['check ok'] else 'FAILED'} | share on names {r['share on names']:.2f} | right name above all others {r['the right name has more than all other words together']:.2f}, among names {r['right among the names']:.2f}")
    print("   ruler order", r["ruler: closed, neighbours right, of"], "\n   trips", r["trips"])
    for k, v in r["energy"].items():
        print(f"   {k:28s} curve {v['curve']:.3f}  line {v['line']:.3f}  lower in {v['curve lower in']}/{v['n']}  p={v['p']:.1e}  {'CURVE WINS' if v['curve wins'] else ''}", flush=True)
    json.dump(out, open(HERE / "results.json", "w"), indent=1)
