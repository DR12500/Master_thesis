"""E55 · The recipe: PCA -> small groups -> diffusion maps -> line / loop / neither. No labels anywhere in this file."""
import warnings
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")


def coords(C, k):
    """Diffusion maps as in E28 (bandwidth = distance to the k-th neighbour, alpha = 1, t = 1), first two coordinates, unit spread."""
    D = cdist(C, C); s = np.maximum(np.sort(D, 1)[:, min(k, len(C) - 1)], 1e-9)
    W = np.exp(-D ** 2 / np.outer(s, s)); q = W.sum(1); W = W / np.outer(q, q)
    d = W.sum(1); w, V = np.linalg.eigh(W / np.sqrt(np.outer(d, d)))
    Y = np.nan_to_num(V[:, ::-1][:, 1:3] / np.sqrt(d)[:, None])            # dividing by sqrt(d) = by the constant first vector
    return (Y - Y.mean(0)) / (Y.std(0) + 1e-12)


def repeat_error(Y):
    """Dsilva et al. 2018, eqs. 10-12: predict coordinate 2 from coordinate 1, local linear, leave one out, width = median distance / 3."""
    x, y = Y[:, 0], Y[:, 1]; n = len(x); D = np.abs(x[:, None] - x[None]); e = max(np.median(D[np.triu_indices(n, 1)]) / 3, 1e-9)
    W = np.exp(-D ** 2 / e ** 2); np.fill_diagonal(W, 0)
    dx = x[None] - x[:, None]; S0, S1, S2 = W.sum(1), (W * dx).sum(1), (W * dx ** 2).sum(1); T0, T1 = W @ y, (W * dx) @ y
    det = S0 * S2 - S1 ** 2; ok = det > 1e-10 * np.maximum(S0 * S2, 1e-300)
    p = np.where(ok, (S2 * T0 - S1 * T1) / np.where(ok, det, 1), np.where(S0 > 1e-12, T0 / np.maximum(S0, 1e-12), y.mean()))
    return float(np.sqrt(((y - p) ** 2).sum() / (y ** 2).sum()))


def features(X, d, groups, k, seed=0, Z=None, cache=None):
    """X: points x directions. Returns error of the repetition, spread of the radius, and the two coordinates of every point."""
    if Z is None: Z = PCA(min(d, *X.shape), random_state=0).fit_transform(X - X.mean(0))
    Z = Z[:, :d]
    if groups and groups < len(Z):
        km = cache.get((d, groups)) if cache is not None else None                    # same groups for every k, computed once
        if km is None: km = KMeans(groups, n_init=20, random_state=seed).fit(Z)
        if cache is not None: cache[(d, groups)] = km
        Y, g = coords(km.cluster_centers_, k), km.labels_
    else: Y, g = coords(Z, k), np.arange(len(Z))
    r = np.linalg.norm(Y, axis=1)
    return repeat_error(Y), float(r.std() / r.mean()), Y[g]


def verdict(err, spread, lim_line, lim_loop):
    return "line" if err < lim_line else "loop" if spread < lim_loop else "neither"
