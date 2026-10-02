import numpy as np
import pytest

import vhash_original as vh
from hpcpfc_lab.hpc.grid import GridCode

RING_FIG23 = (9, 16, 25)      # Fig. 2-3 notebooks: gen_gbook([3,4,5]**2)
TORUS_SMALL = (3, 4, 5)        # 2D, 60 x 60
TORUS_ROOMS = (3, 4, 5, 7)     # 11Rooms notebook, 420 x 420


def test_sizes():
    ring = GridCode(RING_FIG23, dim=1)
    assert (ring.n_grid, ring.side, ring.n_pos) == (50, 3600, 3600)
    torus = GridCode(TORUS_ROOMS, dim=2)
    assert (torus.n_grid, torus.side, torus.n_pos) == (99, 420, 420 * 420)


def test_rejects_bad_periods():
    with pytest.raises(ValueError):
        GridCode((4, 6), dim=1)       # not coprime
    with pytest.raises(ValueError):
        GridCode((3, 5), dim=3)


def test_ring_codebook_matches_gen_gbook():
    ring = GridCode(RING_FIG23, dim=1)
    ref = vh.gen_gbook(list(RING_FIG23), 50, 3600)
    np.testing.assert_array_equal(ring.codebook(), ref)


def test_torus_codebook_matches_gen_gbook_2d():
    torus = GridCode(TORUS_SMALL, dim=2)
    ref = vh.gen_gbook_2d(list(TORUS_SMALL), 50, 60).reshape(50, 3600)
    np.testing.assert_array_equal(torus.codebook(), ref)


@pytest.mark.parametrize("periods,dim", [(RING_FIG23, 1), (TORUS_SMALL, 2)])
def test_one_active_cell_per_module_and_unique_states(periods, dim):
    grid = GridCode(periods, dim)
    book = grid.codebook()
    for sl in grid.module_slices():
        np.testing.assert_array_equal(book[sl].sum(axis=0), 1)
    assert len(np.unique(book, axis=1).T) == grid.n_pos


def test_ring_and_torus_with_squared_periods_have_same_states():
    """Fig. 2-3 numbers apply to both readings: same 3600 states, different order."""
    ring = {tuple(c) for c in GridCode(RING_FIG23, 1).codebook().T.astype(int)}
    torus = {tuple(c) for c in GridCode(TORUS_SMALL, 2).codebook().T.astype(int)}
    assert ring == torus


def test_encode_decode_roundtrip_ring():
    ring = GridCode(RING_FIG23, dim=1)
    x = np.arange(ring.n_pos)
    np.testing.assert_array_equal(ring.decode(ring.encode(x)), x)
    np.testing.assert_array_equal(ring.decode(ring.encode(x + 5 * ring.n_pos)), x)  # wraps


def test_encode_decode_roundtrip_torus():
    torus = GridCode(TORUS_ROOMS, dim=2)
    rng = np.random.default_rng(0)
    pos = rng.integers(0, torus.side, size=(2000, 2))
    np.testing.assert_array_equal(torus.decode(torus.encode(pos)), pos)
    np.testing.assert_array_equal(torus.decode_index(torus.encode(pos)), pos[:, 0] * 420 + pos[:, 1])
    np.testing.assert_array_equal(torus.decode(torus.encode(pos - 3 * 420)), pos)


@pytest.mark.parametrize("periods,dim", [(RING_FIG23, 1), (TORUS_SMALL, 2)])
def test_cleanup_keeps_clean_states(periods, dim):
    grid = GridCode(periods, dim)
    book = grid.codebook()
    np.testing.assert_array_equal(grid.cleanup(book), book)


def test_cleanup_is_module_wise_argmax_like_gridCAN_2d():
    ring = GridCode(RING_FIG23, dim=1)
    rng = np.random.default_rng(1)
    gin = rng.standard_normal((50, 300))
    ref = vh.gridCAN_2d(gin[None], [3, 4, 5])[0]
    np.testing.assert_array_equal(ring.cleanup(gin), ref)


def test_cleanup_recovers_noisy_states():
    ring = GridCode(RING_FIG23, dim=1)
    rng = np.random.default_rng(2)
    x = rng.integers(0, ring.n_pos, size=500)
    noisy = ring.encode(x) + 0.1 * rng.standard_normal((50, 500))  # 1 vs noise: > 7 sd margin
    np.testing.assert_array_equal(ring.decode(ring.cleanup(noisy)), x)


def test_cleanup_ties_go_to_lowest_index():
    ring = GridCode((2, 3), dim=1)
    g = ring.cleanup(np.ones(5))
    np.testing.assert_array_equal(g, [1, 0, 1, 0, 0])
