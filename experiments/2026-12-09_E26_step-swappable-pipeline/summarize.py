"""E26 · Print the end metrics of every run in artifacts/ as one table (reads small JSON files only).

Usage: python3 summarize.py            (stdlib only; fine on the login node)
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PS = "path_steering/pca_k64/L28_last_token/spline_s0.0/result/criteria"
PB = "pullback/pca_k64/L28_last_token/spline_s0.0/result/metrics/path_recapitulation_k32.json"


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def fmt(x, se=None):
    if x is None:
        return "-"
    return f"{x:.2f}" if se is None else f"{x:.2f}±{se:.2f}"


rows = []
for run in sorted(glob.glob(os.path.join(HERE, "artifacts", "*"))):
    steps = load(os.path.join(run, "e26_steps.json")) or {}
    t = os.path.join(run, steps.get("domain", ""))  # causalab writes <experiment_root>/<domain>/...
    if not steps or not os.path.isdir(t):
        continue
    acc = load(os.path.join(t, "baseline/accuracy.json"))
    ebc_c = load(os.path.join(t, PS, "distance_from_behavior_manifold/geometric/metrics.json"))
    ebc_l = load(os.path.join(t, PS, "distance_from_behavior_manifold/linear/metrics.json"))
    tt = load(os.path.join(t, PS, "distance_from_behavior_manifold/paired_ttest_geometric_vs_linear.json"))
    iso_c = load(os.path.join(t, PS, "isometry/geometric/metrics.json"))
    iso_l = load(os.path.join(t, PS, "isometry/linear/metrics.json"))
    pb = load(os.path.join(t, PB))
    swaps = ",".join(f"{k}={v}" for k, v in (steps.get("steps") or {}).items() if v != "supervised")
    rows.append([
        os.path.basename(run), swaps or "none",
        fmt(get(acc, "accuracy")),
        fmt(get(ebc_c, "mean"), get(ebc_c, "se")), fmt(get(ebc_l, "mean"), get(ebc_l, "se")),
        "-" if tt is None else f"{tt.get('p_value', float('nan')):.1e} (n={tt.get('n')})",
        fmt(get(iso_c, "pearson_r")), fmt(get(iso_l, "pearson_r")),
        fmt(get(pb, "optimized", "r_squared", "mean")), fmt(get(pb, "linear", "r_squared", "mean")),
    ])

head = ["run", "swaps", "acc", "E_BC curve", "E_BC line", "t-test p", "iso curve", "iso line",
        "pullR2 opt", "pullR2 lin"]
w = [max(len(str(r[i])) for r in rows + [head]) for i in range(len(head))]
for r in [head] + rows:
    print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))
if not rows:
    print("(no runs in artifacts/ yet)")
