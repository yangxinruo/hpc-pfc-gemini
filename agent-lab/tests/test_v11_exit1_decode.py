"""Exit-1 decoding check (hpcpfc_lab.model.exit1_decode): features, pair sampling, a short probe run."""

import numpy as np
import pytest

from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.model.exit1_decode import DecodeParams, mec_phase_features, place_features, sample_pairs, train_and_test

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
