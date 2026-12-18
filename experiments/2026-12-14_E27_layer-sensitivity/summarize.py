"""E27 · Table of the end metrics per layer (stdlib only, small JSON reads). Usage: python3 summarize.py"""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(H, "../2026-12-09_E26_step-swappable-pipeline/artifacts/weekdays_supervised/weekdays")


def g(path, *keys):
    try:
        with open(path) as f:
            d = json.load(f)
        for k in keys:
            d = d[k]
        return d
    except (OSError, ValueError, KeyError, TypeError):
        return float("nan")


print("layer   acc  curve±se    line±se     t-test p  iso_c iso_l  pull_opt pull_lin")
for L in (24, 26, 28, 30):
    r = REF if L == 28 else os.path.join(H, f"artifacts/L{L}/weekdays")
    s = f"{r}/path_steering/pca_k64/L{L}_last_token/spline_s0.0/result/criteria"
    e = s + "/distance_from_behavior_manifold"
    p = f"{r}/pullback/pca_k64/L{L}_last_token/spline_s0.0/result/metrics/path_recapitulation_k32.json"
    c, l = e + "/geometric/metrics.json", e + "/linear/metrics.json"
    print(f"{L:>5}  {g(r + '/baseline/accuracy.json', 'accuracy'):.2f}  {g(c, 'mean'):.2f}±{g(c, 'se'):.2f}   "
          f"{g(l, 'mean'):.2f}±{g(l, 'se'):.2f}   {g(e + '/paired_ttest_geometric_vs_linear.json', 'p_value'):.1e}   "
          f"{g(s + '/isometry/geometric/metrics.json', 'pearson_r'):.2f}  {g(s + '/isometry/linear/metrics.json', 'pearson_r'):.2f}   "
          f"{g(p, 'optimized', 'r_squared', 'mean'):.2f}     {g(p, 'linear', 'r_squared', 'mean'):.2f}")
