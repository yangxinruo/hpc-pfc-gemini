"""Decoders (hpcpfc_lab.analysis.decode) and activity-slot tools (hpcpfc_lab.analysis.slots) on synthetic states
whose answers are known: a state that stores slot contents in fixed subspaces, a state that stores nothing."""

import numpy as np
import pytest

from hpcpfc_lab.analysis.decode import cross_time, cv_decode
from hpcpfc_lab.analysis.slots import (content_cross_time, content_cv, episode_folds, identify, slot_encoding,
                                       slot_encoding_cv, subspace_overlap)

N_S, L, N_EP = 32, 4, 300


def synthetic(seed=0, n_z=64, shift=False):
    """Episodes of L objects (slots 1 .. L; slot 0 and L + 1 are markers); per episode T = L steps; z_t holds slot j
    in subspace Q_j (absolute), or the object at lag m = j - t in subspace Q_m (relative, shift=True). Each slot keeps
    an 8-dimensional projection P e of the 32-dimensional object, so identification among L objects is below 1.
    Returns E, Z, rows (episode, t) and P."""
    rng = np.random.default_rng(seed)
    E = rng.choice([-1.0, 1.0], size=(N_EP, L + 2, N_S)) / np.sqrt(N_S)
    Q = np.linalg.qr(rng.normal(size=(n_z, n_z)))[0][:, :L * 8].reshape(n_z, L, 8).transpose(1, 0, 2)
    P = rng.normal(size=(8, N_S)) / np.sqrt(N_S)                  # what the network keeps of a vector
    rows, Z = [], []
    for e in range(N_EP):
        for t in range(L):
            z = 0.05 * rng.normal(size=n_z)
            for j in range(1, L + 1):
                k = (j - 1 - t) % L if shift else j - 1
                z += 3.0 * Q[k] @ (P @ E[e, j])
            Z.append(z)
            rows.append((e, t))
    return E, np.array(Z), np.array(rows), P


def test_identify_and_content_cv():
    E, Z, rows, _ = synthetic()
    eps = rows[:, 0]
    Ls = np.full(len(eps), L)
    assert identify(E[eps, 2], E, eps, np.full(len(eps), 2), Ls).all()
    assert not identify(E[eps, 2], E, eps, np.full(len(eps), 3), Ls).any()
    fold = episode_folds(N_EP, 5)
    assert np.bincount(fold).tolist() == [N_EP // 5] * 5
    r = np.flatnonzero(rows[:, 1] == 0)
    good = content_cv(Z, E, r, eps[r], np.full(len(r), 2), Ls[r], fold)
    assert good["acc"] > 0.8 and good["chance"] == pytest.approx(1 / L)
    noise = np.random.default_rng(3).normal(size=Z.shape)
    bad = content_cv(noise, E, r, eps[r], np.full(len(r), 2), Ls[r], fold)
    assert bad["acc"] < 0.4


@pytest.mark.parametrize("shift", [False, True])
def test_frames_by_cross_time(shift):
    """Absolute slots generalize across time in the absolute frame; shifting slots in the relative frame."""
    E, Z, rows, _ = synthetic(shift=shift)
    eps, t = rows[:, 0], rows[:, 1]
    fold = episode_folds(N_EP, 5)

    def bins_for(frame, u):
        out = []
        for tt in range(L):
            r = np.flatnonzero(t == tt)
            j = np.full(len(r), u) if frame == "absolute" else np.full(len(r), (u + tt) % L + 1)
            out.append((r, eps[r], j, np.full(len(r), L)))
        return out

    off = ~np.eye(L, dtype=bool)
    absolute = np.mean([content_cross_time(Z, E, bins_for("absolute", u), fold)[off].mean() for u in range(1, L + 1)])
    relative = np.mean([content_cross_time(Z, E, bins_for("relative", u), fold)[off].mean() for u in range(L)])
    if shift:
        assert relative > 0.8 and absolute < 0.6
    else:
        assert absolute > 0.8 and relative < 0.6


def test_encoding_finds_the_slot_subspaces():
    E, Z, rows, Rp = synthetic(n_z=64)          # the encoding features are what the network keeps (P e)
    first = rows[:, 1] == 0
    U = np.einsum("ejn,dn->ejd", E[rows[first, 0], 1:L + 1], Rp)
    enc = slot_encoding(Z[first], U, alpha=1e-3)
    assert enc["r2"] > 0.95 and np.allclose(enc["share"], 0.25, atol=0.05)
    ov = subspace_overlap(enc["A"], 8)
    assert np.allclose(np.diag(ov), 1.0) and ov[~np.eye(L, dtype=bool)].max() < 0.05


def test_cv_decode_and_cross_time():
    rng = np.random.default_rng(0)
    n, groups = 4000, np.repeat(np.arange(400), 10)
    y = rng.integers(0, 3, n)
    t = np.tile(np.arange(10), 400)
    F = np.zeros((n, 6))
    F[np.arange(n), y] = 1.0                    # stable code of y
    F[:, 3] = np.where(t < 5, 1.0, -1.0) * (y - 1)   # a code that flips sign halfway
    F += 0.3 * rng.normal(size=F.shape)
    r = cv_decode(F, y, groups, "class")
    assert r["acc"] > 0.9 and r["chance"] < 0.4
    c = cross_time(F[:, 3:4], y, groups, t, list(range(10)), "class")
    M = c["matrix"]
    assert np.nanmean(M[:5, :5]) > np.nanmean(M[:5, 5:]) + 0.2       # the flipped code does not transfer
    reg = cv_decode(F, y.astype(float), groups, "reg")
    assert reg["r2"] > 0.7


def test_cross_validated_encoding_is_zero_without_content():
    E, Z, rows, Rp = synthetic(n_z=64)
    first = rows[:, 1] == 0
    U = np.einsum("ejn,dn->ejd", E[rows[first, 0], 1:L + 1], Rp)
    fold = episode_folds(int(first.sum()), 5)
    enc = slot_encoding_cv(Z[first], U, fold)
    assert enc["r2"] > 0.9 and np.allclose(enc["share"], 0.25, atol=0.05)
    noise = np.random.default_rng(5).normal(size=Z[first].shape)
    held_in = slot_encoding(noise, U, alpha=1.0)["share"]
    held_out = slot_encoding_cv(noise, U, fold)
    assert held_in.sum() > 0.05                       # the in-sample fit invents slots in pure noise (~ p / n) ...
    assert np.abs(held_out["share"]).max() < 0.02 and held_out["r2"] < 0.02   # ... the held-out one does not
