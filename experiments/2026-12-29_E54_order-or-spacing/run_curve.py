"""E54 · causalab's supervised pipeline on wording D (as E52); only the positions of the months on the STEERING curve change.
Usage (Slurm only, from ~/Master_thesis/causalab): run_curve.py <a|b> <experiment_root>"""
import runpy
import sys

run, root = sys.argv[1:]
assert run in "ab"
sys.path[:0] = ["/home/dominik.rittner/Master_thesis/causalab", "/home/dominik.rittner/Master_thesis/experiments/2026-12-29_E54_order-or-spacing"]
from causalab.methods.spline import train as T  # noqa: E402
from causalab.tasks.natural_domains_arithmetic import config as C  # noqa: E402
from common import positions  # noqa: E402

C.DOMAIN_PRESETS["months"]["template"] = "Q: It is {entity} now. What month is it in {number} months?\nA: It is"
original = T.remap_periodic_to_angle


def changed(control_points, periodic_pairs, eigenvalues=None):
    points, dims, periods = original(control_points, periodic_pairs, eigenvalues)
    assert len(points) == 12 and dims == [0], (points.shape, dims)
    old = points[:, 0].clone()
    points[:, 0] = positions(old, run)
    print(f"[E54] run {run}: old angles {[round(x, 3) for x in old.tolist()]} -> new {[round(x, 3) for x in points[:, 0].tolist()]}", flush=True)
    return points, dims, periods


T.remap_periodic_to_angle = changed  # the ruler (belief_fit.py) has its own import and stays as it is
sys.argv = ["run_exp", "--config-name", "runners/months/months_8b_pipeline", f"experiment_root={root}"]
runpy.run_module("causalab.runner.run_exp", run_name="__main__", alter_sys=True)
