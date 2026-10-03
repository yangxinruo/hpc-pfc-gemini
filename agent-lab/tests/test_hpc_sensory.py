import numpy as np
import pytest

import vhash_original as vh
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.scaffold import Scaffold
from hpcpfc_lab.hpc.sensory import SensoryBinding, pinv, random_patterns, recall_from_cue, recall_from_grid

RING = GridCode((9, 16, 25), dim=1)
NP, NS = 400, 3600   # Fig. 3 setting


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    sc = Scaffold.random(RING, NP, 0.6, 0.5, rng)
    sc.train_hebbian(np.arange(RING.n_pos))
    sbook = random_patterns(NS, RING.n_pos, rng)
    return sc, sbook


def bind(sc, sbook, n_patts):
    return SensoryBinding.fit(sbook[:, :n_patts], sc.place_of_positions(np.arange(n_patts)))


def test_random_patterns_are_pm1():
    s = random_patterns(50, 20, np.random.default_rng(1))
    assert set(np.unique(s)) == {-1.0, 1.0}


def test_binding_matches_original_pseudotrain(model):
    sc, sbook = model
    n = 300
    pbook = sc.place(RING.codebook())[None]
    b = bind(sc, sbook, n)
    np.testing.assert_allclose(b.W_ps, vh.pseudotrain_Wps(pbook, sbook, n)[0], rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(b.W_sp, vh.pseudotrain_Wsp(sbook, pbook, n)[0], rtol=1e-8, atol=1e-12)


def test_W_ps_maps_items_exactly_to_place_states(model):
    """Construction: Ns >= Npatts and random +-1 columns are independent, so W_ps s_k = p_k."""
    sc, sbook = model
    n = 500
    b = bind(sc, sbook, n)
    np.testing.assert_allclose(b.W_ps @ sbook[:, :n], sc.place_of_positions(np.arange(n)), atol=1e-9)


@pytest.mark.parametrize("n_patts", [201, 801])
def test_cue_recall_matches_original_dynamics(model, n_patts):
    sc, sbook = model
    gbook = RING.codebook()
    pbook = sc.place(gbook)[None]
    b = bind(sc, sbook, n_patts)
    err_pc, _, _, _, err_l1 = vh.dynamics_gs_vectorized_patts(
        sbook[None], 1, sbook, pbook, gbook, sc.W_gp[None], sc.W_pg[None],
        b.W_sp[None], b.W_ps[None], [3, 4, 5], 0, 0.5, n_patts)
    out = recall_from_cue(sc, b, sbook[:, :n_patts], n_iter=1)
    np.testing.assert_allclose(np.mean(np.abs(out["s"] - sbook[:, :n_patts])) / 2, err_l1, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(out["p"] - pbook[0, :, :n_patts]) / NP, err_pc[0], atol=1e-12)


def test_clean_cue_recall_exact_below_Np(model):
    """Construction: Npatts <= Np, so the pseudo-inverse readout W_sp is exact (baseline: 0 errors up to 401)."""
    sc, sbook = model
    n = 381
    out = recall_from_cue(sc, bind(sc, sbook, n), sbook[:, :n], n_iter=1)
    np.testing.assert_array_equal(out["s"], sbook[:, :n])


def test_errors_grow_above_Np(model):
    """Memory continuum: baseline bit error 0.080 at Npatts = 601 and 0.208 at 1001."""
    sc, sbook = model
    errs = []
    for n in (601, 1001):
        out = recall_from_cue(sc, bind(sc, sbook, n), sbook[:, :n], n_iter=1)
        errs.append(np.mean(out["s"] != sbook[:, :n]))
    assert 0.05 < errs[0] < 0.11
    assert 0.17 < errs[1] < 0.25


def test_recall_from_grid_exact_below_Np(model):
    """Position -> item, the path the CA1 prediction s^ = D h uses."""
    sc, sbook = model
    n = 300
    out = recall_from_grid(sc, bind(sc, sbook, n), RING.encode(np.arange(n)))
    np.testing.assert_array_equal(out["s"], sbook[:, :n])


def test_rank_cutoff_gives_the_min_norm_split_for_duplicated_items():
    """A duplicated item makes S rank-deficient. Here the zero singular value comes out
    at ~1.06e-15 relative, just above numpy's legacy cutoff (1e-15), so the legacy
    pseudo-inverse splits the pair unevenly; the matrix_rank tolerance gives 1/2, 1/2."""
    S = random_patterns(300, 150, np.random.default_rng(0))
    S[:, 100] = S[:, 3]
    legacy = pinv(S, "legacy") @ S[:, 3]
    rank = pinv(S, "rank") @ S[:, 3]
    assert abs(legacy[3] - 0.5) > 0.1
    np.testing.assert_allclose(rank[[3, 100]], [0.5, 0.5], atol=1e-10)
    np.testing.assert_allclose(np.delete(rank, [3, 100]), 0, atol=1e-10)


def test_cutoffs_agree_without_duplicates():
    S = random_patterns(300, 150, np.random.default_rng(0))
    np.testing.assert_allclose(pinv(S, "rank"), pinv(S, "legacy"), atol=1e-12)
    with pytest.raises(ValueError):
        pinv(S, "nope")
