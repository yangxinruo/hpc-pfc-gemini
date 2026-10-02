import numpy as np
import pytest

import vhash_original as vh
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.path_integration import integrate, shift, shift_matrix

RING = GridCode((9, 16, 25), dim=1)
TORUS = GridCode((3, 4, 5, 7), dim=2)


@pytest.mark.parametrize("v", [1, -1, 7, -40, 3601, 0])
def test_ring_shift_moves_position(v):
    x = np.arange(RING.n_pos)
    np.testing.assert_array_equal(RING.decode(shift(RING, RING.encode(x), v)), (x + v) % RING.n_pos)


@pytest.mark.parametrize("v", [(1, 0), (0, -1), (-1, 1), (13, -29), (421, 840)])
def test_torus_shift_moves_position(v):
    rng = np.random.default_rng(0)
    pos = rng.integers(0, TORUS.side, size=(500, 2))
    out = TORUS.decode(shift(TORUS, TORUS.encode(pos), v))
    np.testing.assert_array_equal(out, (pos + np.array(v)) % TORUS.side)


@pytest.mark.parametrize("grid,v1,v2", [(RING, 5, -12), (TORUS, (2, -3), (-7, 11))])
def test_shift_composes_and_inverts(grid, v1, v2):
    rng = np.random.default_rng(1)
    g = rng.standard_normal((grid.n_grid, 4))  # any vector, not only one-hot states
    np.testing.assert_array_equal(shift(grid, shift(grid, g, v1), v2),
                                  shift(grid, g, np.add(v1, v2)))
    np.testing.assert_array_equal(shift(grid, shift(grid, g, v1), np.negative(v1)), g)


def test_ring_full_lap_is_identity():
    g = RING.encode(np.arange(10))
    np.testing.assert_array_equal(shift(RING, g, RING.n_pos), g)


@pytest.mark.parametrize("grid,v", [(RING, 3), (RING, -8), (TORUS, (1, 0)), (TORUS, (-2, 5))])
def test_shift_matrix_is_permutation_equal_to_shift(grid, v):
    W = shift_matrix(grid, v)
    np.testing.assert_array_equal(W.sum(axis=0), 1)
    np.testing.assert_array_equal(W.sum(axis=1), 1)
    g = grid.encode(np.zeros((3, grid.dim), dtype=int) + np.arange(3)[:, None])
    np.testing.assert_array_equal(W @ g, shift(grid, g, v))


@pytest.mark.parametrize("axis,direction", [(0, 1), (0, -1), (1, 1), (1, -1)])
def test_matches_vector_hash_Wgg(axis, direction):
    """Same axis / sign convention as path_integration_Wgg_2d."""
    v = [0, 0]
    v[axis] = direction
    ref = vh.path_integration_Wgg_2d([3, 4, 5, 7], 99, axis=axis, direction=direction)
    np.testing.assert_array_equal(shift_matrix(TORUS, v), ref)


def test_ring_matches_vector_hash_shift_matrix_per_module():
    """1D: one step is shift_matrix(period, 1) applied in every module."""
    W = shift_matrix(RING, 1)
    for p, sl in zip(RING.periods, RING.module_slices()):
        np.testing.assert_array_equal(W[sl, sl], vh.shift_matrix(p, 1))


def test_integrate_follows_trajectory():
    rng = np.random.default_rng(2)
    steps = rng.integers(-1, 2, size=(50, 2))
    start = np.array([100, 400])
    states = integrate(TORUS, TORUS.encode(start)[:, 0], steps)
    expected = (start + np.vstack([[0, 0], np.cumsum(steps, axis=0)])) % TORUS.side
    np.testing.assert_array_equal(TORUS.decode(states), expected)
