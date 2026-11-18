"""PCA / dimension / similarity helpers (hpcpfc_lab.analysis.geometry) and event alignment
(hpcpfc_lab.analysis.events) on synthetic data and a tiny record."""

import numpy as np
import pytest

from hpcpfc_lab.analysis import events
from hpcpfc_lab.analysis.geometry import (bin_means, linear_cka, match_steps, n_for_fraction, participation_ratio,
                                          pca, procrustes_similarity)
from hpcpfc_lab.analysis.record import Record


def test_dimension_measures():
    assert participation_ratio(np.ones(7)) == pytest.approx(7.0)
    assert participation_ratio(np.array([1.0, 0, 0])) == pytest.approx(1.0)
    assert n_for_fraction(np.array([5.0, 3.0, 1.0, 1.0]), 0.8) == 2
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 3)) @ np.diag([3.0, 1.0, 0.1]) @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
    p = pca(np.pad(X, ((0, 0), (0, 2))))
    np.testing.assert_allclose(p["variance"][:3], [9.0, 1.0, 0.01], rtol=0.1)
    assert p["variance"][3] < 1e-20


def test_similarities_are_invariant_to_rotation_and_scale():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 6)) @ np.diag([4, 3, 2, 1, 0.5, 0.2])
    Q = np.linalg.qr(rng.normal(size=(8, 8)))[0][:6]          # an isometry into 8 dimensions
    Y = 3.0 * X @ Q + 1.5
    assert linear_cka(X, Y) == pytest.approx(1.0)
    assert procrustes_similarity(X, Y, k=None) == pytest.approx(1.0)
    assert procrustes_similarity(X, Y, k=3) == pytest.approx(1.0)
    noise = rng.normal(size=(500, 8))
    assert linear_cka(X, noise) < 0.2 and procrustes_similarity(X, noise, k=6) < 0.6


def test_bin_means():
    X = np.arange(12, dtype=float).reshape(6, 2)
    keys = np.array([[0, 1], [0, 1], [1, 0], [1, 0], [1, 0], [2, 2]])
    uk, m = bin_means(X, keys, min_count=2)
    assert uk.tolist() == [[0, 1], [1, 0]]
    np.testing.assert_allclose(m, [[1, 2], [6, 7]])


def tiny_record(cmds, kind="main", t_query=3, t_act=3) -> Record:
    """Episodes of the given command sequences (one list per episode)."""
    T = np.array([len(c) for c in cmds])
    st = {"ep": np.concatenate([np.full(t, e) for e, t in enumerate(T)]),
          "t": np.concatenate([np.arange(t) for t in T]), "cmd": np.concatenate(cmds).astype(np.int8)}
    N = len(st["t"])
    st["phase"] = np.where(st["t"] < t_query, 0, 2).astype(np.int8)
    st["perc_slot"] = np.where(st["t"] == 1, 0, -1).astype(np.int8)
    st["scored"] = np.zeros(N, dtype=bool)
    ep = {"T": T, "start": np.concatenate([[0], np.cumsum(T)[:-1]]), "tokens": np.zeros((len(T), 4)),
          "t_query": np.full(len(T), t_query), "t_act": np.full(len(T), t_act)}
    return Record(meta={"kind": kind}, ep=ep, st=st)


def test_match_steps_stops_after_the_first_different_command():
    a = tiny_record([[4, 4, 4, 0, 0, 5, 4], [4, 4, 4, 1, 1]])
    b = tiny_record([[0, 1, 2, 0, 1, 5, 4], [4, 4, 4, 1, 1]])    # differ in the study (no effect) and at t = 4
    ia, ib = match_steps(a, b)
    assert ia.tolist() == [0, 1, 2, 3, 4, 7, 8, 9, 10, 11] and np.array_equal(ia, ib)
    ia, _ = match_steps(a, b, query=False)
    assert ia.tolist() == [0, 1, 2, 7, 8, 9]
    a.meta["kind"] = b.meta["kind"] = "alone"
    assert len(match_steps(a, b)[0]) == a.N


def test_event_alignment():
    rec = tiny_record([[4, 4, 4, 5, 0, 5, 4], [4, 4, 4, 4, 5]])
    assert events.query_step(rec).tolist() == [-3, -2, -1, 0, 1, 2, 3, -3, -2, -1, 0, 1]
    assert events.study_hop(rec).tolist() == [-1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3]
    assert events.arrived(rec).tolist() == [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0]
    mask = np.zeros(rec.N, dtype=bool)
    mask[[2, 5, 9]] = True
    vals = np.arange(rec.N) * 10
    assert events.carry(rec, vals, mask).tolist() == [-1, -1, 20, 20, 20, 50, 50, -1, -1, 90, 90, 90]
