"""match() and neighbours() as in cluster.py, without running it."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA


def match(g, y, K):
    T = np.zeros((K, K), int)
    np.add.at(T, (g, y), 1)
    a, b = linear_sum_assignment(-T)
    return dict(zip(a.tolist(), b.tolist())), T


def neighbours(centres, names, K):
    Z = PCA(2).fit_transform(centres)
    seq = [names[i] for i in np.argsort(np.arctan2(Z[:, 1], Z[:, 0]))]
    return int(sum((seq[(i + 1) % K] - seq[i]) % K in (1, K - 1) for i in range(K)))
