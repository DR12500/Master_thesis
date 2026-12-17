"""Order in which the fitted activation curve visits the classes (position = saved curve coordinate of each path end)."""
from analyze import *
res = {}
for name, g in RUNS.items():
    root = Path(glob.glob(str(X / g))[0]); ps = next(root.glob("path_steering/**/paths"))
    F = load_file(str(ps / "geometric/pair_distributions.safetensors")); J = json.load(open(ps / "geometric/pairs.json")); pr, vals = J["pairs"], J["values"]
    G = F["pair_grid_points"][..., 0].astype(float); K = F["pair_distributions"].shape[-1]; pos = {}
    for i, (s, t) in enumerate(pr): pos.setdefault(s, []).append(G[i, 0]); pos.setdefault(t, []).append(G[i, -1])
    ang = {c: np.angle(np.exp(1j * np.array(v)).mean()) for c, v in pos.items()}
    o = sorted(ang, key=ang.get); ok = sum((o[(i + 1) % K] - o[i]) % K in (1, K - 1) for i in range(len(o)))
    top = F["pair_distributions"].astype(float).mean(2).argmax(-1); wrong = []; step = []
    for i, (s, t) in enumerate(pr):
        d = (t - s) % K; a = {(s + k) % K for k in range(1, d)}; b = {(t + k) % K for k in range(1, K - d)}
        mid = a if d < K / 2 else b if d > K / 2 else a | b; seen = set(top[i].tolist()) - {s, t}
        wrong.append(len(seen - mid)); step.append(len(seen & mid) / len(mid) if mid and d != K / 2 else np.nan)
    e = json.load(open(next(root.glob("path_steering/**/distance_from_behavior_manifold/paired_ttest_geometric_vs_linear.json"))))
    a, b = np.array(e["samples_a"]), np.array(e["samples_b"]); n = len(pr); w = np.array(wrong) > 0
    res[name] = dict(order=[vals[c] if isinstance(vals[c], str) else str(vals[c]) for c in o], neighbours_right=f"{ok}/{K}", raw_range=[float(G.min()), float(G.max())],
        pairs_visiting_a_wrong_name=float(w.mean()), share_of_right_names_visited=float(np.nanmean(step)),
        energy_curve_mean_median=[float(a.mean()), float(np.median(a))], energy_line_mean_median=[float(b.mean()), float(np.median(b))], share_pairs_line_lower=float((b < a).mean()),
        curve_energy_wrong_vs_clean_paths=[float(a[:n][w].mean()) if w.any() else None, float(a[:n][~w].mean()) if (~w).any() else None], line_energy_same_clean_paths=float(b[:n][~w].mean()) if (~w).any() else None)
    print(name, json.dumps(res[name]))
json.dump(res, open(Path(__file__).parent / "results_order.json", "w"), indent=1)
