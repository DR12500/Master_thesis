"""E46 · E44 for the wording 1 runs (E25, E43), plus tests on real name pairs only and split by neighbours. CPU, Slurm only."""
import glob
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.stats import ttest_rel

sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.io.sklearn_pca import load_pca  # noqa: E402
from causalab.methods.scores import distance_from_behavior_manifold as M  # noqa: E402
from causalab.methods.spline.belief_fit import _prob_to_hellinger, fit_belief_tps_pca, load_output_manifold  # noqa: E402
from causalab.methods.spline.builders import build_spline_manifold  # noqa: E402

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent
X = HERE.parent
NAMES = {"weekdays": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
         "months": "January February March April May June July August September October November December".split()}
E25, E43 = "2026-12-03_E25_supervised-pipeline-wording1", "2026-12-18_E43_own-groups-wording1"
E26, E30, E36 = ("2026-12-09_E26_step-swappable-pipeline", "2026-12-15_E30_wording2-correct-order", "2026-12-17_E36_group-by-model-answer")
CASES = {"weekdays_w1": ("weekdays", 1, X / E25 / "artifacts/weekdays/weekdays", X / E43 / "artifacts/weekdays_w1/weekdays"),
         "months_w1": ("months", 1, X / E25 / "artifacts/months/months", X / E43 / "artifacts/months_w1/months"),
         "weekdays_w2": ("weekdays", 2, X / E30 / "artifacts/weekdays/weekdays", X / E36 / "artifacts/weekdays_w2/weekdays"),
         "months_w2": ("months", 2, X / E30 / "artifacts/months/months", X / E36 / "artifacts/months_w2/months"),
         "weekdays_w0": ("weekdays", 0, X / E26 / "artifacts/weekdays_supervised/weekdays", X / E36 / "artifacts/weekdays_w0/weekdays")}


def build(root, per_class, saved, mode):
    """Same ruler as causalab's, from other class averages. Parameter mode: places of the names as saved."""
    if mode == "pca":
        with tempfile.TemporaryDirectory() as tmp:
            return fit_belief_tps_pca(per_class, load_pca(str(root / "output_manifold"), "hellinger_pca"), 1, 0.0, tmp)["manifold"]
    return build_spline_manifold(control_points=saved.control_points.float(), centroids=_prob_to_hellinger(per_class).float(), intrinsic_dim=1,
                                 ambient_dim=per_class.shape[1], smoothness=0.0, device="cpu", periodic_dims=saved.periodic_dims,
                                 periods=saved.periods, sphere_project=True)


def averages(dists, cls, K):
    n = np.bincount(cls, minlength=K)
    assert n.min() > 0, f"empty group {n}"
    return torch.stack([dists[torch.from_numpy(cls == c)].mean(0) for c in range(K)]), n.tolist()


def paths(root, mode):
    d = Path(glob.glob(f"{root}/path_steering/*/*/*/result")[0])
    f = d / "paths" / mode
    P = load_file(str(f / "pair_distributions.safetensors"))["pair_distributions"]
    pairs = [tuple(p) for p in json.load(open(f / "pairs.json"))["pairs"]][:len(P)]
    extra = f / "pair_distributions_extra.safetensors"
    E = next(iter(load_file(str(extra)).values())) if extra.exists() else P[:0]
    c = d / "criteria/distance_from_behavior_manifold" / mode
    saved = [load_file(str(c / f"{n}.safetensors"))["value"] for n in ("per_pair_scores", "per_pair_scores_geodesic")]
    return pairs, P, torch.cat([P, E]), saved


def energies(pairs, P, A, ruler):
    W = ruler.centroids.shape[-1]
    a, p = M._pad_to_simplex(A, W), M._pad_to_simplex(P, W)
    cp = ruler.control_points.cpu()
    ends = torch.stack([torch.stack([cp[i], cp[j]]) for i, j in pairs])
    with torch.no_grad():
        d1 = M.hellinger_distance_to_manifold(a.reshape(-1, W), ruler).reshape(a.shape[:3]).cpu()
        d2 = M._hellinger_to_geodesic_at_t(p, ruler, ends, p.shape[1]).cpu()
    return [M._hellinger_to_bhattacharyya(d).sum(1).mean(1).double().numpy() for d in (d1, d2)]


out = {}
for case, (dom, w, sup, own_run) in CASES.items():
    K, names = len(NAMES[dom]), NAMES[dom]
    rows = json.load(open(X / f"2026-11-21_E09_weekdays-layers/data/{dom}.json"))
    OWN = {r["prompt"]: r["pred_among_values"] for r in rows if r["template"] == w}
    runs, E, info = {"supervised": sup, "own groups": own_run}, {}, {}
    for run, root in runs.items():
        data = [d["input"] for d in json.load(open(root / "subspace/pca_k64/result/train_dataset.json"))]
        dists = load_file(str(root / "output_manifold/per_example_output_dists.safetensors"))["dists"].float()
        true, own = np.array([names.index(d["result"]) for d in data]), np.array([OWN[d["raw_input"]] for d in data])
        assert len(dists) == len(data)
        saved, _ = load_output_manifold(str(root), "spline_s0.0/result")
        mode = json.load(open(root / "output_manifold/spline_s0.0/result/manifold_spline/metadata.json"))["intrinsic_mode"]
        avg_t, _ = averages(dists, true, K)
        avg_o, n_o = averages(dists, own, K)
        rebuilt, own_ruler = build(root, avg_t, saved, mode), build(root, avg_o, saved, mode)
        info[run] = {"mode": mode, "own = correct": float((own == true).mean()), "own = argmax of this run": float((dists[:, :K].argmax(1).numpy() == own).mean()),
                     "own group sizes": n_o, "rebuilt ruler, max difference": float((rebuilt.centroids - saved.centroids).abs().max()),
                     "ruler closed (correct / own)": [bool(rebuilt.periodic_dims), bool(own_ruler.periodic_dims)],
                     "places own ruler": own_ruler.control_points[:, 0].numpy().round(2).tolist(),
                     "probability on the group's name (correct / own ruler)": [float(avg_t.diagonal().mean()), float(avg_o.diagonal().mean())]}
        runs[run] = (root, {"correct": rebuilt, "own": own_ruler})
    # one pair of rulers for both runs: the supervised run's outputs (both runs use the same prompts and model)
    rulers = runs["supervised"][1]
    for run, (root, mine) in runs.items():
        for mode in ("geometric", "linear"):
            pairs, P, A, saved = paths(root, mode)
            chk = energies(pairs, P, A, mine["correct"])
            diff = [float(np.abs(chk[0] - saved[0].numpy()).max()), float(np.abs(chk[1] - saved[1][:len(P)].numpy()).max())]
            info[f"sanity {run} {mode}"] = diff
            for r, ruler in rulers.items():
                E[run, mode, r] = energies(pairs, P, A, ruler)
    ok = all(max(v) < 0.01 for k, v in info.items() if k.startswith("sanity"))
    res = {"info": info, "sanity_ok": ok, "energy": {}, "tests": {}, "price": {}}
    print(f"\n===== {case}: sanity {'OK' if ok else 'FAILED'}")
    for k, v in info.items():
        print("  ", k, v)
    for i, e in enumerate(("normal", "stricter")):
        for r in ("correct", "own"):
            g = lambda run, mode: E[run, mode, r][i]  # noqa: E731
            m = {f"{run} {'curve' if mode == 'geometric' else 'line'}": [float(g(run, mode).mean()), float(g(run, mode).std(ddof=1) / len(g(run, mode)) ** .5)]
                 for run in runs for mode in ("geometric", "linear")}
            res["energy"][f"{e} | ruler {r}"] = m
            t = {f"{run}: curve - line": ttest_rel(g(run, "geometric"), g(run, "linear")) for run in runs}
            t["own curve - supervised curve"] = ttest_rel(g("own groups", "geometric"), g("supervised", "geometric"))
            res["tests"][f"{e} | ruler {r}"] = {k: [float(v.statistic), float(v.pvalue)] for k, v in t.items()}
            s, o, l = m["supervised curve"][0], m["own groups curve"][0], m["supervised line"][0]
            res["price"][f"{e} | ruler {r}"] = (o - s) / (l - s)
            print(f"  {e:8s} ruler {r:7s} n={len(g('supervised', 'linear'))} " + " | ".join(f"{k} {v[0]:.3f}±{v[1]:.3f}" for k, v in m.items())
                  + f" | price {100 * (o - s) / (l - s):.0f} % | p " + ", ".join(f"{v.pvalue:.1e}" for v in t.values()), flush=True)
    pairs = paths(sup, "geometric")[0]
    assert all(paths(root, mode)[0] == pairs for root, _ in runs.values() for mode in ("geometric", "linear"))
    step = np.array([min((j - i) % K, (i - j) % K) for i, j in pairs])
    res["name_pairs"] = {}
    for r in ("correct", "own"):
        for i, e in enumerate(("normal", "stricter")):
            for run in runs:
                c, l = (E[run, mode, r][i][:len(pairs)] for mode in ("geometric", "linear"))
                d = {}
                for part, m in (("all", step > 0), ("neighbours", step == 1), ("others", step > 1), ("not opposite", step < K / 2)):
                    d[part] = {"n": int(m.sum()), "curve": float(c[m].mean()), "line": float(l[m].mean()), "curve lower in": int((c[m] < l[m]).sum()),
                               "p": float(ttest_rel(c[m], l[m]).pvalue)}
                res["name_pairs"][f"{e} | ruler {r} | {run}"] = d
                print(f"  NAME PAIRS {e} ruler {r} {run}: " + " | ".join(f"{q} n={v['n']} {v['curve']:.3f}/{v['line']:.3f} lower in {v['curve lower in']} p={v['p']:.1e}" for q, v in d.items()), flush=True)
    out[case] = res
json.dump(out, open(HERE / "results.json", "w"), indent=1)
