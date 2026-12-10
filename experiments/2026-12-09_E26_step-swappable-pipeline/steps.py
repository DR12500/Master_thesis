"""E26 · Hook points for the label-dependent steps of causalab's manifold-steering pipeline.

Each step has variants. A variant is a function `apply(ctx)` that patches causalab *inside this Python
process only* (causalab's files stay untouched, like E23's DOMAIN_PRESETS patch). The variant
`supervised` is a no-op, i.e. causalab's own behaviour, so a run without swaps reproduces causalab exactly.

Steps (see README "Where labels enter" for file:line):
  grouping  which prompt belongs to which class (class centroids, per-class output distributions)
            hook points: causalab.tasks.loader.Task.intervention_value_index,
                         causalab.methods.spline.train.extract_parameters_from_dataset
  order     the position of each class on the concept sequence (Monday=0, Tuesday=1, ...),
            i.e. causal_model.embeddings[<target variable>] (+ periods)
            hook point: causalab.tasks.natural_domains_arithmetic.causal_models.CREATE_CAUSAL_MODEL
  pairs     which class pairs are steered / pulled back (path_steering, pullback)
            hook point: causalab.analyses.path_steering.main._sample_pairs (only used if #pairs > max_pairs)
  readout   the output space = probabilities of the W label tokens (+ "other"), used by the output
            manifold, E_BC, isometry and pullback. Not swappable here (see README).

Only `supervised` (all steps) and `order=shuffled` are implemented.
"""
from __future__ import annotations

from dataclasses import dataclass

SHUFFLE_SEED = 0


@dataclass
class Ctx:
    domain: str
    target_variable: str = "result"


def _supervised(ctx: Ctx) -> None:
    """causalab's own behaviour: patch nothing."""


# ── order=shuffled ────────────────────────────────────────────────────────────────────────────────
def _order_shuffled(ctx: Ctx) -> None:
    """Give the classes a fixed random order (numpy RandomState(SHUFFLE_SEED), the same permutation
    as causalab's own `activation_manifold.embedding_shuffle_seed`): class i gets position perm[i]
    instead of i. Class identity (grouping, class index, output tokens) is unchanged.

    Second patch: compute_centroids sorts centroid rows by the position value (torch.unique). With a
    shuffled position the rows would no longer be in class-index order, and isometry.py:276-282
    silently pairs activation row i with belief row i. We put the rows back into class-index order so
    the only thing that changes is the order information itself, not this row alignment.
    """
    import numpy as np
    import torch
    from causalab.tasks.natural_domains_arithmetic import causal_models as CM
    from causalab.methods.spline import train as T

    tv = ctx.target_variable
    orig_create = CM.CREATE_CAUSAL_MODEL
    state: dict = {}

    def create_shuffled(task_cfg):
        model = orig_create(task_cfg)
        values = list(model.values[tv])
        perm = np.random.RandomState(SHUFFLE_SEED).permutation(len(values))
        key = lambda v: tuple(v) if isinstance(v, (list, tuple)) else v  # noqa: E731
        pos = {key(v): float(perm[i]) for i, v in enumerate(values)}
        model.embeddings[tv] = lambda v, _p=pos: [_p[key(v)]]
        state["pos_to_class"] = {float(perm[i]): i for i in range(len(values))}
        print(f"[E26] order=shuffled: {tv} positions = "
              f"{[(str(v), int(perm[i])) for i, v in enumerate(values)]}", flush=True)
        return model

    orig_cc = T.compute_centroids

    def compute_centroids_class_order(features, param_tensors):
        cps, cents, meta = orig_cc(features, param_tensors)
        p2c = state.get("pos_to_class")
        if p2c is None or list(param_tensors) != [tv] or cps.shape[1] != 1:
            return cps, cents, meta
        cls = torch.tensor([p2c[float(x)] for x in cps[:, 0].tolist()])
        idx = torch.argsort(cls)
        meta = dict(meta)
        meta["counts"] = [meta["counts"][i] for i in idx.tolist()]
        return cps[idx], cents[idx], meta

    CM.CREATE_CAUSAL_MODEL = create_shuffled
    T.compute_centroids = compute_centroids_class_order


STEPS = {
    "grouping": {"supervised": _supervised},
    "order": {"supervised": _supervised, "shuffled": _order_shuffled},
    "pairs": {"supervised": _supervised},
    "readout": {"supervised": _supervised},
}


def apply_swaps(ctx: Ctx, swaps: dict[str, str]) -> dict[str, str]:
    """Install the chosen variant for every step (default `supervised`). Returns the full choice."""
    unknown = set(swaps) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown step(s) {sorted(unknown)}; steps: {sorted(STEPS)}")
    chosen = {step: swaps.get(step, "supervised") for step in STEPS}
    for step, variant in chosen.items():
        if variant not in STEPS[step]:
            raise ValueError(f"step {step!r} has no variant {variant!r}; has {sorted(STEPS[step])}")
        STEPS[step][variant](ctx)
    return chosen
