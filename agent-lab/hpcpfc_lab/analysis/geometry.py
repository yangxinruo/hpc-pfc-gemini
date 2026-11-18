"""Geometry of recorded PFC states (v3.x direction 1, step 2): PCA, effective dimension, and comparisons between
networks on matched steps (linear CKA, orthogonal Procrustes). Pure numpy; inputs are (n_samples, n_features).

Effective dimension: the participation ratio PR = (sum lambda)^2 / sum lambda^2 of the covariance eigenvalues, and
the number of components that explain 90% of the variance. PFC adds noise sigma eps_t to z at every step, so part of
the variance is the injected noise; noise_floor() is the variance per direction one step of it adds (sigma^2), and
n_above() counts the eigenvalues above a floor.

Matching steps between two records of the same episode set (match_steps): the episodes are the same for every
network, so a row (episode, t) means the same task situation in both when both networks have been through the same
inputs up to t. For two networks of the same kind that is the case up to the first step where their executed
commands differ (from then on the pointer, hence the input, differs); in the study and the delay it is always the
case (real moves drive MEC, both read the same percepts). Rows after a divergence are left out.
"""

from __future__ import annotations

import numpy as np


def pca(X: np.ndarray, n: int | None = None) -> dict:
    """PCA of the rows of X: mean (d,), components (n, d) (rows, unit), variance (n,) (eigenvalues, descending),
    total variance."""
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    var = s ** 2 / max(len(X) - 1, 1)
    n = len(var) if n is None else min(int(n), len(var))
    return {"mean": mu, "components": Vt[:n], "variance": var[:n], "total": float(var.sum()), "all_variance": var}


def project(X: np.ndarray, p: dict, n: int = 3) -> np.ndarray:
    return (np.asarray(X, dtype=np.float64) - p["mean"]) @ p["components"][:n].T


def participation_ratio(var: np.ndarray) -> float:
    var = np.asarray(var, dtype=np.float64)
    return float(var.sum() ** 2 / (var ** 2).sum())


def n_for_fraction(var: np.ndarray, frac: float = 0.9) -> int:
    c = np.cumsum(var) / np.sum(var)
    return int(np.searchsorted(c, frac) + 1)


def noise_floor(sigma: float) -> float:
    """Variance per direction of one step of PFC's noise."""
    return float(sigma) ** 2


def n_above(var: np.ndarray, floor: float) -> int:
    return int((np.asarray(var) > floor).sum())


def dimension_summary(X: np.ndarray, sigma: float = 0.0) -> dict:
    p = pca(X)
    v = p["all_variance"]
    return {"n": int(len(X)), "total_var": p["total"], "pr": participation_ratio(v), "n90": n_for_fraction(v, 0.9),
            "n_above_noise": n_above(v, noise_floor(sigma)) if sigma > 0 else None,
            "var_frac": (v / v.sum()).tolist()}


def _center(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return X - X.mean(axis=0)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al. 2019) between the rows of X (n, d1) and Y (n, d2): ||Y'X||_F^2 /
    (||X'X||_F ||Y'Y||_F) after centering; 1 = the same up to rotation and isotropic scaling."""
    X, Y = _center(X), _center(Y)
    xy = np.linalg.norm(Y.T @ X) ** 2
    return float(xy / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def procrustes_similarity(X: np.ndarray, Y: np.ndarray, k: int | None = 10) -> float:
    """Orthogonal Procrustes similarity of the rows of X and Y: each centered, reduced to its top k principal
    components (None: all, zero-padded to the same width) and scaled to unit Frobenius norm; the result is
    max_R tr(R' X' Y) = the nuclear norm of X'Y, in [0, 1] (1 = the same up to rotation and scale)."""
    def reduce(A):
        A = _center(A)
        if k is not None:
            _, _, Vt = np.linalg.svd(A, full_matrices=False)
            A = A @ Vt[:k].T
        return A / np.linalg.norm(A)
    A, B = reduce(X), reduce(Y)
    if A.shape[1] != B.shape[1]:
        w = max(A.shape[1], B.shape[1])
        A = np.pad(A, ((0, 0), (0, w - A.shape[1])))
        B = np.pad(B, ((0, 0), (0, w - B.shape[1])))
    return float(np.linalg.svd(A.T @ B, compute_uv=False).sum())


def match_steps(a, b, query: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Rows of records a and b (same episode set) that are the same task situation (module docstring): indices
    (ia, ib) into their step arrays, in episode / step order. query False: only the study and the delay. Two records
    of PFC alone match on every step they both have (its commands move nothing)."""
    if a.n_ep != b.n_ep or not np.array_equal(a.ep["tokens"], b.ep["tokens"]):
        raise ValueError("the records are not of the same episode set")
    both_alone = a.meta["kind"] == "alone" and b.meta["kind"] == "alone"
    ia, ib = [], []
    for e in range(a.n_ep):
        sa, sb = a.steps_of(e), b.steps_of(e)
        T = min(sa.stop - sa.start, sb.stop - sb.start)
        tq = int(a.ep["t_query"][e])
        if not query:
            n = min(T, tq)
        elif both_alone:
            n = T
        else:
            same = a.st["cmd"][sa][:T] == b.st["cmd"][sb][:T]
            same[:tq] = True                     # PFC's command has no effect before the query
            bad = np.flatnonzero(~same)
            # z_t depends on the input up to t: inputs differ from the step after the first different command
            n = T if len(bad) == 0 else int(bad[0]) + 1
        ia.append(np.arange(sa.start, sa.start + n))
        ib.append(np.arange(sb.start, sb.start + n))
    return np.concatenate(ia), np.concatenate(ib)


def bin_means(X: np.ndarray, keys: np.ndarray, min_count: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the rows of X per distinct row of keys (n, k): (unique keys (m, k), means (m, d)), keys with at least
    min_count rows."""
    keys = np.asarray(keys)
    uk, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(uk), X.shape[1]))
    np.add.at(sums, inv, np.asarray(X, dtype=np.float64))
    keep = cnt >= min_count
    return uk[keep], sums[keep] / cnt[keep, None]
