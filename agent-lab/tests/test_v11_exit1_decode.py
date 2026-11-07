"""Exit-1 decoding check (hpcpfc_lab.model.exit1_decode): features, pair sampling, a short probe run; the stage-B
targets (M3)."""

import numpy as np
import pytest

from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.model.exit1_decode import (STAGE_B, DecodeParams, derived_answer, mec_phase_features, place_features,
                                           sample_pairs, sample_points, train_and_test)

GRID = GridCode((3, 4, 5), 2)
PRM = DecodeParams()


def test_features():
    f = mec_phase_features(GRID)
    assert f.shape == (3600, 12)
    pos = GRID.all_positions()
    at = lambda x, y: f[(pos[:, 0] == x) & (pos[:, 1] == y)][0]
    assert np.allclose(at(7, 3)[:4], at(10, 3)[:4])           # x + 3: the period-3 module's phases are unchanged
    assert not np.allclose(at(7, 3)[4:6], at(10, 3)[4:6])     # the period-4 module's x phase changes
    p = place_features(GRID, 3, 1.5)
    assert p.shape == (3600, 400) and np.isclose(p.max(), 1.0)
    assert (p.max(axis=1) > 0.5).all()                         # every position is near some field centre


@pytest.mark.parametrize("target", ["order", "displacement"])
@pytest.mark.parametrize("region", [(0, 30), (30, 60)])
def test_pairs_stay_in_region(target, region):
    rng = np.random.default_rng(0)
    a, b, y, dx = sample_pairs(rng, 5000, target, region, 60, PRM)
    pa, pb = GRID.unflatten(a), GRID.unflatten(b)
    for p in (pa, pb):
        assert ((p[:, 0] >= region[0]) & (p[:, 0] < region[1])).all()
    assert (pb[:, 0] - pa[:, 0] == dx).all()
    if target == "order":
        assert (pa[:, 1] == pb[:, 1]).all() and (dx != 0).all() and (np.abs(dx) <= PRM.order_max_dx).all()
        assert (y == (dx > 0)).all()
    else:
        dy = (pb[:, 1] - pa[:, 1] + 30) % 60 - 30
        assert (y[:, 0] == dx + PRM.disp_max).all() and (y[:, 1] == dy + PRM.disp_max).all()


def test_mec_phase_probe_learns_displacement():
    prm = DecodeParams(steps=300, n_eval=2000)
    r = train_and_test(mec_phase_features(GRID), "mec_phase", None, "displacement", prm, 60, 0)
    assert r["acc_train"] > 0.5


@pytest.mark.parametrize("target", ["order", "displacement", "order_dx"])
def test_sample_points_repeats_m1_pairs(target):
    a, b, y, dx = sample_pairs(np.random.default_rng(3), 500, target, (0, 30), 60, PRM)
    pts, y2, mags = sample_points(np.random.default_rng(3), 500, target, (0, 30), 60, PRM)
    assert (pts[0] == a).all() and (pts[1] == b).all() and (y2 == y).all() and (mags == np.abs(dx)).all()


@pytest.mark.parametrize("target", STAGE_B)
@pytest.mark.parametrize("region", [(0, 30), (30, 60)])
def test_stage_b_points(target, region):
    m = PRM.disp_max
    pts, y, gap = sample_points(np.random.default_rng(1), 4000, target, region, 60, PRM)
    P = [GRID.unflatten(p) for p in pts]
    assert len(P) == (3 if target.startswith("near") else 2)
    for p in P:
        assert ((p[:, 0] >= region[0]) & (p[:, 0] < region[1])).all()
    wrap = lambda d: (d + 30) % 60 - 30
    if target.startswith("near"):
        dX, dY = wrap(P[1] - P[0]), wrap(P[2] - P[0])
        assert (np.abs(dX) <= m).all() and (np.abs(dY) <= m).all()
        dist = np.abs(dX).sum(axis=1), np.abs(dY).sum(axis=1)
        assert (dist[0] != dist[1]).all() and (gap == np.abs(dist[0] - dist[1])).all()
        truth = (dist[0] > dist[1]).astype(int)
        if target == "near":
            assert (y == truth).all()
        else:
            assert (y == np.concatenate([dX, dY], axis=1) + m).all()
            assert (derived_answer(target, y, m) == truth).all()
    else:
        d = wrap(P[0] - P[1])
        assert (np.abs(d) <= m).all() and (np.abs(d[:, 0]) != np.abs(d[:, 1])).all()
        if target == "direction":
            assert set(np.unique(y)) == {0, 1, 2, 3}
            east = y == 0
            assert (d[east, 0] > np.abs(d[east, 1])).all()
        else:
            assert (y == d + m).all()


def test_derived_answer_ties_are_wrong():
    m = PRM.disp_max
    assert derived_answer("near_disp", np.array([[1, 0, 0, 1]]) + m, m)[0] == -1
    assert derived_answer("direction_disp", np.array([[2, -2]]) + m, m)[0] == -1
    assert derived_answer("direction_disp", np.array([[-3, 2]]) + m, m)[0] == 1


@pytest.mark.parametrize("target", STAGE_B)
def test_stage_b_probe_runs(target):
    prm = DecodeParams(steps=20, n_eval=200)
    r = train_and_test(mec_phase_features(GRID), "mec_phase", None, target, prm, 60, 0)
    assert 0 <= r["acc_test"] <= 1 and "acc_test_by_gap" in r
    if target.endswith("_disp"):
        assert "acc_derived_test" in r
