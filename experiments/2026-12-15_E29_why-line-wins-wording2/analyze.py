import glob, json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
X = Path(__file__).resolve().parent.parent
RUNS = {"weekdays_w0": "2026-12-09_E26*/artifacts/weekdays_supervised/weekdays", "weekdays_w2": "2026-12-02_E23*/artifacts/weekdays/weekdays",
        "months_w0": "2026-12-09_E26*/artifacts/months_supervised/months", "months_w2": "2026-12-02_E23*/artifacts/months/months",
        "months_w2_prefix": "2026-12-03_E24*/artifacts/months/months"}
pad = lambda p: np.concatenate([p, np.clip(1 - p.sum(-1, keepdims=True), 0, None)], -1)
bc = lambda p, q: -np.log(np.clip((np.sqrt(p) * np.sqrt(q)).sum(-1), 1e-12, 1))
out = {}
for name, g in RUNS.items():
    root = Path(glob.glob(str(X / g))[0]); ps = next(root.glob("path_steering/**/paths"))
    nat = load_file(str(root / "output_manifold/per_example_output_dists.safetensors"))["dists"]
    cen = pad(load_file(str(root / "baseline/per_class_output_dists.safetensors"))["dists"]); K = cen.shape[1] - 1
    mean = nat.mean(0); h = np.sqrt(cen); D = np.linalg.norm(h[:, None] - h[None], axis=-1) / 2 ** .5
    r = {"natural_mass_on_names": float(1 - nat[:, -1].mean()), "natural_centroid_hellinger": float(D[np.triu_indices(K, 1)].mean()),
         "energy_no_steering_approx": float(50 * min(bc(mean, c) for c in cen))}
    for m in ("geometric", "linear"):
        P = load_file(str(ps / m / "pair_distributions.safetensors"))["pair_distributions"].astype(float)
        J = json.load(open(ps / m / "pairs.json"))["pairs"]; Q = P.mean(2); top = Q.argmax(-1); mass = Q.sum(-1)
        s, t = np.array(J).T; n = np.arange(len(J))
        btw = [len({x for x in top[i]} - {s[i], t[i]}) for i in n]
        r[m] = {"pairs": len(J), "mass_start_mid_end": [round(float(mass[:, k].mean()), 3) for k in (0, 25, -1)],
                "start_top": float((top[:, 0] == s).mean()), "target_top": float((top[:, -1] == t).mean()),
                "p_target_end": float(Q[n, -1, t].mean()), "p_target_start": float(Q[n, 0, t].mean()),
                "mean_other_names_on_the_way": float(np.mean(btw)),
                "energy_to_nearest_class_avg": float(np.mean([[min(bc(q, c) for c in cen) for q in pad(Q[i])] for i in n], axis=0).sum()),
                "max_p_any_name_end": float(Q[:, -1].max(-1).mean()),
                "spread_along_path_hellinger": float((np.linalg.norm(np.sqrt(pad(Q[:, 0])) - np.sqrt(pad(Q[:, -1])), axis=-1) / 2 ** .5).mean())}
    out[name] = r; print(name, json.dumps(r, indent=1))
json.dump(out, open(Path(__file__).parent / "results.json", "w"), indent=1)
