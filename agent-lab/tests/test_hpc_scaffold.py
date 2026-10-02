import numpy as np
import pytest

import vhash_original as vh
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.scaffold import Scaffold, random_W_pg, sparse_mask

RING = GridCode((9, 16, 25), dim=1)
FIXED_POINT_TOL = 0.003   # Vector-HaSH's num_correct criterion on ||p - p_true|| / Np


def fixed_point_fraction(sc: Scaffold, pos, n_iter: int = 1) -> float:
    p_true = sc.place_of_positions(pos)
    p, _ = sc.iterate(p_true, n_iter)
    err = np.linalg.norm(p - p_true, axis=0) / sc.n_place
    return float(np.mean(err < FIXED_POINT_TOL))


@pytest.fixture(scope="module")
def ring_scaffold_400():
    """Fig. 3 setting: Np = 400, c = 0.6, theta = 0.5, W_gp trained on all 3600 positions."""
    sc = Scaffold.random(RING, 400, 0.6, 0.5, np.random.default_rng(0))
    sc.train_hebbian(np.arange(RING.n_pos))
    return sc


@pytest.mark.parametrize("n_place,n_grid,c", [(400, 50, 0.6), (342, 99, 0.1)])
def test_mask_keeps_exp_minus_pruned_fraction(n_place, n_grid, c):
    """Pruning with replacement keeps ~exp(-(1-c)) of the connections, not c."""
    rng = np.random.default_rng(1)
    kept = np.mean([sparse_mask(n_place, n_grid, c, rng).mean() for _ in range(20)])
    prune = int((1 - c) * n_place * n_grid)
    expected = (1 - 1 / (n_place * n_grid)) ** prune
    assert abs(kept - expected) < 0.005
    assert abs(kept - c) > 0.05


def test_random_W_pg_reproduces_notebook_draws():
    """With a RandomState, the draws equal the notebook's global-RNG code."""
    Np, Ng, c = 400, 50, 0.60
    np.random.seed(3)
    Wpg = np.random.randn(1, Np, Ng)
    prune = int((1 - c) * Np * Ng)
    mask = np.ones((Np, Ng))
    mask[np.random.randint(low=0, high=Np, size=prune), np.random.randint(low=0, high=Ng, size=prune)] = 0
    ref = np.multiply(mask, Wpg)[0]
    np.testing.assert_array_equal(random_W_pg(Np, Ng, c, np.random.RandomState(3)), ref)


@pytest.mark.parametrize("n_patts", [700, 3600])
def test_place_and_hebbian_match_original(ring_scaffold_400, n_patts):
    sc = ring_scaffold_400
    gbook = RING.codebook()
    pbook_ref = vh.nonlin(np.einsum("ijk,kl->ijl", sc.W_pg[None], gbook), 0.5)
    np.testing.assert_allclose(sc.place(gbook), pbook_ref[0], rtol=1e-12, atol=1e-13)
    W_gp = Scaffold(RING, sc.W_pg, 0.5).train_hebbian(np.arange(n_patts))
    np.testing.assert_allclose(W_gp, vh.train_gcpc(pbook_ref, gbook, n_patts)[0], rtol=1e-10, atol=1e-13)


def test_hebbian_chunking_does_not_change_result(ring_scaffold_400):
    sc = Scaffold(RING, ring_scaffold_400.W_pg, 0.5)
    a = sc.train_hebbian(np.arange(1000), chunk=10**6).copy()
    b = sc.train_hebbian(np.arange(1000), chunk=97)
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)


def test_iterate_matches_gcpc_vectorized():
    """Fig. 2 cleanup (Np = 350, Niter = 2, W_gp on the first 1001 positions)."""
    sc = Scaffold.random(RING, 350, 0.6, 0.5, np.random.default_rng(4))
    sc.train_hebbian(np.arange(1001))
    gbook = RING.codebook()
    pbook = sc.place(gbook)[None]
    ref = vh.gcpc_vectorized(pbook, pbook, 2, sc.W_gp[None], sc.W_pg[None], gbook, [3, 4, 5], 350, 0.5)[0]
    p, _ = sc.iterate(pbook[0], 2)
    np.testing.assert_allclose(np.linalg.norm(p - pbook[0], axis=0) / 350, ref, rtol=1e-9, atol=1e-12)


def test_trained_positions_are_fixed_points(ring_scaffold_400):
    """Baseline (Fig. 2 basin, zero noise): p(correct) = 0.999."""
    assert fixed_point_fraction(ring_scaffold_400, np.arange(RING.n_pos)) > 0.99


def test_control_too_few_place_cells():
    """Control: with Np = 25 most stored states are not fixed points (baseline 0.185 at k = 101)."""
    sc = Scaffold.random(RING, 25, 0.6, 0.5, np.random.default_rng(5))
    sc.train_hebbian(np.arange(101))
    assert fixed_point_fraction(sc, np.arange(101), n_iter=2) < 0.5


def test_noisy_place_states_are_cleaned_up(ring_scaffold_400):
    """Baseline basin: p(correct) = 0.990 at |noise|/|p| = 1 (Fig. 2, Np = 400)."""
    sc = ring_scaffold_400
    rng = np.random.default_rng(6)
    p_true = sc.place(RING.codebook())
    noise = rng.standard_normal(p_true.shape) / np.sqrt(sc.n_place)
    p_init = p_true + 1.0 * noise * np.mean(np.linalg.norm(p_true, axis=0))
    p, _ = sc.iterate(p_init, 1)
    assert np.mean(np.linalg.norm(p - p_true, axis=0) < 1e-6) > 0.97


def test_same_code_works_on_2d_torus():
    """2D, periods (3, 4, 5): same state set as the ring, so the scaffold also cleans up."""
    torus = GridCode((3, 4, 5), dim=2)
    sc = Scaffold.random(torus, 400, 0.6, 0.5, np.random.default_rng(7))
    sc.train_hebbian(torus.all_positions())
    assert fixed_point_fraction(sc, torus.all_positions()) > 0.99
