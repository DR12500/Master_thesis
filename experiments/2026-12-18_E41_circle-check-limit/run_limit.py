"""E41 · E27's layer 26 run with one change: the circle check for the activation curve accepts up to 0.75.

Patched inside this process only; causalab's files are not changed. Slurm only.
Usage: run_limit.py <experiment_root> [hydra overrides...]
"""
import functools
import runpy
import sys

TOL = 0.75
root, *extra = sys.argv[1:]
sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.methods.spline import train as T  # noqa: E402

orig = T.detect_periodic_dims
calls = []


@functools.wraps(orig)
def detect(control_points, eigenvalues, *a, **k):
    assert not a and not k, "called with other settings than the defaults"
    pairs = orig(control_points, eigenvalues, eigenvalue_tol=TOL)
    calls.append(pairs)
    print(f"[E41] circle check with limit {TOL}: {pairs} (default limit: {orig(control_points, eigenvalues)})", flush=True)
    return pairs


T.detect_periodic_dims = detect
sys.argv = ["run_exp", "--config-name", "runners/weekdays/weekdays_8b_pipeline", f"experiment_root={root}", "~pullback",
            "locate.layers=[26]", "subspace.layers=[26]", "activation_manifold.layers=[26]", *extra]
runpy.run_module("causalab.runner.run_exp", run_name="__main__", alter_sys=True)
print("[E41] calls:", calls, flush=True)
assert calls, "the patched check was never used"
