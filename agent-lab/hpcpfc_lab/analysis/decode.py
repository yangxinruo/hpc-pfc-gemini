"""Linear decoding from recorded PFC states (v3.x direction 1, step 3), cross-validated by episode.

Decoders are ridge maps on standardized features: a ridge classifier (one-vs-all least squares) for categorical
variables, ridge regression for continuous ones and for vectors (item content). The ridge penalty is chosen inside
each training fold over ALPHAS (sklearn's efficient leave-one-out). Rows of one episode are never split between
training and test (GroupKFold over episodes), so neighbouring time steps of an episode cannot leak.

Scores: categorical -> accuracy on the held-out rows, with the chance level of always saying the most frequent
training class; continuous -> R^2 over the held-out rows (pooled over folds); vectors -> the held-out predictions
(the caller scores them, e.g. slots.identify).

Every decoding is meant to be run on the three feature sets of the plan (user 2026-11-18): the trained PFC's z, the
input x of the same step, and the untrained GRU's z under the same inputs. A variable is held by PFC's activity
beyond what the step's input carries only when z beats x; it needs training only when z also beats the untrained z.

cross_time(): a decoder trained on the rows of one time bin and tested on the rows of every other bin (held-out
episodes), the generalization matrix of King & Dehaene (2014).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeClassifierCV, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
FOLDS = 5


def _model(kind: str, alphas=ALPHAS):
    if kind == "class":
        return make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=alphas))
    if kind in ("reg", "vec"):
        return make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    raise ValueError(f"unknown kind {kind!r}")


def subsample(n: int, groups: np.ndarray, max_rows: int | None, seed: int = 0) -> np.ndarray:
    """Row indices: all, or max_rows of them drawn at random (sorted)."""
    if max_rows is None or n <= max_rows:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_rows, replace=False))


def cv_decode(F: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str, folds: int = FOLDS,
              max_rows: int | None = 40000, seed: int = 0) -> dict:
    """Cross-validated decoding of y (n,) or (n, k) from F (n, d), folds by group. Returns the score (module
    docstring), the number of rows and groups, and for "vec" the held-out predictions with their row indices."""
    rows = subsample(len(y), groups, max_rows, seed)
    F, y, groups = np.asarray(F, dtype=np.float32)[rows], np.asarray(y)[rows], np.asarray(groups)[rows]
    n_groups = len(np.unique(groups))
    if n_groups < folds:
        raise ValueError(f"{n_groups} episodes, fewer than {folds} folds")
    pred = np.zeros(y.shape, dtype=np.float64 if kind != "class" else y.dtype)
    chance_hits = 0
    for tr, te in GroupKFold(n_splits=folds).split(F, y, groups):
        m = _model(kind).fit(F[tr], y[tr])
        pred[te] = m.predict(F[te])
        if kind == "class":
            vals, cnt = np.unique(y[tr], return_counts=True)
            chance_hits += int((y[te] == vals[cnt.argmax()]).sum())
    out = {"n": int(len(y)), "groups": int(n_groups)}
    if kind == "class":
        out.update(acc=float((pred == y).mean()), chance=chance_hits / len(y), n_classes=int(len(np.unique(y))))
    elif kind == "reg":
        out.update(r2=float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    else:
        out.update(pred=pred, rows=rows)
    return out


def score_of(res: dict) -> float:
    return res["acc"] if "acc" in res else res["r2"]


def cross_time(F: np.ndarray, y: np.ndarray, groups: np.ndarray, bins: np.ndarray, bin_values, kind: str,
               folds: int = FOLDS, min_rows: int = 20) -> dict:
    """Generalization across time bins: M[i, j] = score of the decoder trained on the training-fold rows of bin
    bin_values[i] and tested on the held-out rows of bin bin_values[j] (pooled over folds). Categorical: accuracy;
    continuous: R^2. NaN where a bin has fewer than min_rows rows."""
    F, y, groups, bins = np.asarray(F, dtype=np.float32), np.asarray(y), np.asarray(groups), np.asarray(bins)
    nb = len(bin_values)
    hit = np.zeros((nb, nb))
    sse = np.zeros((nb, nb))
    cnt = np.zeros((nb, nb))
    keep = np.isin(bins, bin_values)
    for tr, te in GroupKFold(n_splits=folds).split(F[keep], y[keep], groups[keep]):
        tr, te = np.flatnonzero(keep)[tr], np.flatnonzero(keep)[te]
        for i, bi in enumerate(bin_values):
            ti = tr[bins[tr] == bi]
            if len(ti) < min_rows or (kind == "class" and len(np.unique(y[ti])) < 2):
                continue
            m = _model(kind).fit(F[ti], y[ti])
            for j, bj in enumerate(bin_values):
                tj = te[bins[te] == bj]
                if len(tj) == 0:
                    continue
                p = m.predict(F[tj])
                if kind == "class":
                    hit[i, j] += (p == y[tj]).sum()
                else:
                    sse[i, j] += ((p - y[tj]) ** 2).sum()
                cnt[i, j] += len(tj)
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "class":
            M = hit / cnt
        else:
            var = np.array([np.var(y[bins == b]) if (bins == b).any() else np.nan for b in bin_values])
            M = 1 - sse / cnt / var[None, :]
    counts = np.array([(bins == b).sum() for b in bin_values])
    M[:, counts < min_rows] = np.nan
    M[counts < min_rows, :] = np.nan
    return {"matrix": M, "bins": list(bin_values), "counts": counts.tolist()}
