"""Activity slots (v3.x direction 1, step 4; Whittington et al. 2025, "A tale of two algorithms", and El-Gaby et al.
2024's structured memory buffers): does PFC hold the objects of a route in its activity, and if so in which frame.

Content. Every episode draws fresh object vectors, so an object can only be decoded from z if z carries the vector
itself. A ridge map (decode.py) from features (z, x or the untrained z) to the 128-dimensional object vector of a
route slot is fitted on some episodes and, on held-out episodes, the predicted vector is identified among that
episode's own L objects by cosine (chance 1 / L). The markers BEGIN / END are not candidates (fixed vectors).

Frames (Whittington 2025): a slot is a subspace holding one element. Two hypotheses for which element:
    absolute   slot j holds the j-th object of the route, wherever PFC is in the list
    relative   a slot holds the object at lag m from where PFC currently is (study: the landmark seen last; replay:
               the item due now), so contents move from slot to slot as PFC advances (a "conveyor belt")
Both are tested by generalization across time: a decoder for coordinate u (slot j, or lag m) trained at time bin a is
tested on held-out episodes at time bin b for the same coordinate. Under the absolute hypothesis the absolute frame
generalizes off the diagonal and the relative frame does not; under the relative one, the reverse.

Slot subspaces (an encoding model): z_t = sum_j A_j R_p e_j + b over the object slots j of an episode (R_p: PFC's own
32-dimensional reading of a percept), fitted by ridge on the rows of one time bin and one L; the column space of A_j is
slot j's subspace in z. Reported: each slot's share of z's variance and the overlap of two slots' top-k subspaces
(mean squared cosine of the principal angles; k / n_z for random subspaces).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hpcpfc_lab.analysis.decode import ALPHAS


def episode_folds(n_ep: int, folds: int = 5, seed: int = 0) -> np.ndarray:
    """(n_ep,) fold of each episode, balanced, at random."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.arange(n_ep) % folds)


def identify(P: np.ndarray, E_route: np.ndarray, eps: np.ndarray, slots: np.ndarray, L: np.ndarray) -> np.ndarray:
    """(n,) bool: the predicted vector P[i] is closest (cosine) to the object of slot slots[i] among episode eps[i]'s
    objects 1 .. L[i]."""
    out = np.zeros(len(P), dtype=bool)
    Pn = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    for Lv in np.unique(L):
        m = L == Lv
        cand = E_route[eps[m], 1:Lv + 1].astype(np.float64)                    # (n, L, N_s)
        cand /= np.linalg.norm(cand, axis=-1, keepdims=True)
        cos = np.einsum("nd,nld->nl", Pn[m], cand)
        out[m] = cos.argmax(axis=1) + 1 == slots[m]
    return out


def _fit(F, Y):
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(F, Y)


def content_cv(F: np.ndarray, E_route: np.ndarray, rows: np.ndarray, eps: np.ndarray, slots: np.ndarray,
               L: np.ndarray, fold: np.ndarray) -> dict:
    """Cross-validated content decoding on the given rows (one target slot per row): accuracy, chance (mean 1 / L)
    and the mean cosine between prediction and target. fold: the fold of each episode."""
    hits = np.zeros(len(rows), dtype=bool)
    cos = np.zeros(len(rows))
    Y = E_route[eps, slots].astype(np.float32)
    for f in np.unique(fold):
        tr, te = fold[eps] != f, fold[eps] == f
        if tr.sum() < 10 or te.sum() == 0:
            continue
        P = _fit(F[rows[tr]], Y[tr]).predict(F[rows[te]])
        hits[te] = identify(P, E_route, eps[te], slots[te], L[te])
        cos[te] = (P * Y[te]).sum(1) / np.maximum(np.linalg.norm(P, axis=1) * np.linalg.norm(Y[te], axis=1), 1e-12)
    return {"acc": float(hits.mean()), "chance": float(np.mean(1.0 / L)), "cos": float(cos.mean()), "n": int(len(rows))}


def content_cross_time(F: np.ndarray, E_route: np.ndarray, bins: list[tuple], fold: np.ndarray,
                       min_rows: int = 30) -> np.ndarray:
    """M[a, b]: decoders fitted on bin a's training-fold rows, identification accuracy on bin b's held-out rows.
    bins: [(rows, eps, slots, L)] per time bin, all for the same coordinate. NaN where a bin is too small."""
    nb = len(bins)
    hit = np.zeros((nb, nb))
    cnt = np.zeros((nb, nb))
    for f in np.unique(fold):
        for a, (ra, ea, sa, La) in enumerate(bins):
            tr = fold[ea] != f
            if tr.sum() < min_rows:
                continue
            m = _fit(F[ra[tr]], E_route[ea[tr], sa[tr]].astype(np.float32))
            for b, (rb, eb, sb, Lb) in enumerate(bins):
                te = fold[eb] == f
                if te.sum() == 0:
                    continue
                hit[a, b] += identify(m.predict(F[rb[te]]), E_route, eb[te], sb[te], Lb[te]).sum()
                cnt[a, b] += te.sum()
    with np.errstate(invalid="ignore"):
        M = hit / cnt
    small = np.array([len(r) < min_rows for r, _, _, _ in bins])
    M[small, :] = np.nan
    M[:, small] = np.nan
    return M


def slot_encoding(Z: np.ndarray, X_slots: np.ndarray, alpha: float = 1.0) -> dict:
    """Encoding model z = sum_j A_j u_j + b. Z (n, n_z); X_slots (n, J, d_u) the per-slot features u_j (R_p e_j).
    Returns A (J, n_z, d_u), the variance of z explained by each slot alone (share of z's total variance), and the
    held-in R^2 of the full model."""
    n, J, d = X_slots.shape
    X = X_slots.reshape(n, J * d)
    m = Ridge(alpha=alpha).fit(X, Z)
    A = m.coef_.reshape(Z.shape[1], J, d).transpose(1, 0, 2)
    Zc = Z - Z.mean(0)
    total = float((Zc ** 2).sum())
    share = []
    for j in range(J):
        part = (X_slots[:, j] - X_slots[:, j].mean(0)) @ A[j].T
        share.append(float((part ** 2).sum() / total))
    resid = Zc - (X - X.mean(0)) @ m.coef_.T
    return {"A": A, "share": np.array(share), "r2": 1 - float((resid ** 2).sum()) / total}


def slot_encoding_cv(Z: np.ndarray, X_slots: np.ndarray, fold: np.ndarray) -> dict:
    """The encoding model of slot_encoding, cross-validated: fitted (RidgeCV over ALPHAS) on the training folds,
    scored on the held-out rows. share_j = sum <A_j u_j, z_c> / sum |z_c|^2 over held-out rows (the part of z's
    held-out variance along slot j's predicted contribution; about 0 for a slot z does not encode, negative possible),
    r2 the held-out R^2 of the full model. fold: (n,) fold of each row. A: the model fitted on all rows."""
    n, J, d = X_slots.shape
    X = X_slots.reshape(n, J * d)
    num = np.zeros(J)
    den = 0.0
    sse = 0.0
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        m = RidgeCV(alphas=ALPHAS).fit(X[tr], Z[tr])
        A = m.coef_.reshape(Z.shape[1], J, d).transpose(1, 0, 2)
        zc = Z[te] - Z[tr].mean(0)
        xc = X_slots[te] - X_slots[tr].mean(0)
        parts = np.einsum("njd,jzd->njz", xc, A)
        num += np.einsum("njz,nz->j", parts, zc)
        den += float((zc ** 2).sum())
        sse += float(((Z[te] - m.predict(X[te])) ** 2).sum())
    full = RidgeCV(alphas=ALPHAS).fit(X, Z)
    return {"A": full.coef_.reshape(Z.shape[1], J, d).transpose(1, 0, 2), "share": num / den, "r2": 1 - sse / den,
            "alpha": float(full.alpha_)}


def subspace_overlap(A: np.ndarray, k: int) -> np.ndarray:
    """(J, J): mean squared cosine of the principal angles between the top-k left singular subspaces of A_j and A_j'
    (columns in z space). 1 on the diagonal; about k / n_z for random subspaces."""
    J = A.shape[0]
    U = [np.linalg.svd(A[j], full_matrices=False)[0][:, :k] for j in range(J)]
    out = np.zeros((J, J))
    for i in range(J):
        for j in range(J):
            out[i, j] = float((np.linalg.svd(U[i].T @ U[j], compute_uv=False) ** 2).mean())
    return out
