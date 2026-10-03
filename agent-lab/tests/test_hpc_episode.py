"""EpisodeMemory: path integration + one-shot binding + queries in both directions.

The exactness checks here hold by construction (A1-A4 in hpcpfc_lab.hpc.t0_check):
a failure means an interface / indexing bug, not a property of the model.
"""

import numpy as np
import pytest

from hpcpfc_lab.hpc.episode import EpisodeMemory, ring_distance, scaffold_fixed_points
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.path_integration import integrate
from hpcpfc_lab.hpc.routes import Box, box_route, random_walk, velocities
from hpcpfc_lab.hpc.scaffold import Scaffold
from hpcpfc_lab.hpc.sensory import SensoryBinding, random_patterns, recall_from_cue, recall_from_grid

RING = GridCode((9, 16, 25), dim=1)
TORUS = GridCode((3, 4, 5), dim=2)    # same grid states as RING
# Np = 150 leaves some non-fixed points on the test routes (10-16), so the A3 test
# is not vacuous, while L = 100 <= Np keeps the position -> item readout exact.
NP, NS = 150, 300


def build_scaffold(grid, seed=0):
    sc = Scaffold.random(grid, NP, 0.6, 0.5, np.random.default_rng(seed))
    sc.train_hebbian(grid.all_positions())
    return sc


@pytest.fixture(scope="module", params=["ring", "torus"])
def setup(request):
    grid, box = (RING, Box(1, 100, (37,))) if request.param == "ring" else (TORUS, Box(2, 10, (5, 41)))
    sc = build_scaffold(grid)
    route = box_route(box)
    items = random_patterns(NS, len(route), np.random.default_rng(1))
    mem = EpisodeMemory.encode_walk(sc, route[0], velocities(route), items)
    return grid, box, sc, route, items, mem


# --- A1: path integration --------------------------------------------------------

def test_path_integrated_states_equal_encoding(setup):
    grid, _, _, route, _, mem = setup
    np.testing.assert_array_equal(mem.g_route, grid.encode(route))
    np.testing.assert_array_equal(mem.route, route)


def test_random_walk_states_equal_encoding(setup):
    grid, box, *_ = setup
    walk = random_walk(box, 500, np.random.default_rng(2))
    g = integrate(grid, grid.encode(walk[0])[:, 0], velocities(walk))
    np.testing.assert_array_equal(g, grid.encode(walk))


@pytest.mark.parametrize("grid", [RING, TORUS])
def test_full_lap_returns_to_start(grid):
    start = grid.unflatten([17])[0]
    for v in ([1] if grid.dim == 1 else [(1, 0), (0, 1), (-1, 0)]):
        g = integrate(grid, grid.encode(start)[:, 0], [v] * grid.side)
        np.testing.assert_array_equal(g[:, -1], g[:, 0])
        assert not np.array_equal(g[:, 1], g[:, 0])


# --- A2: position -> item ----------------------------------------------------------

def test_position_to_item_exact_below_Np(setup):
    _, _, _, _, items, mem = setup
    assert np.linalg.matrix_rank(mem.p_route) == mem.n_items
    np.testing.assert_array_equal(mem.predict_items(mem.g_route), items)
    np.testing.assert_array_equal(mem.nearest_item(mem.predict_items(mem.g_route)), np.arange(mem.n_items))


def test_position_to_item_along_a_new_route(setup):
    grid, box, _, _, items, mem = setup
    walk = random_walk(box, 300, np.random.default_rng(3))
    g = integrate(grid, grid.encode(walk[0])[:, 0], velocities(walk))
    np.testing.assert_array_equal(mem.predict_items(g), items[:, mem.route_index(grid.flatten(walk))])


# --- A3: item -> position ----------------------------------------------------------

def test_cue_recall_errors_are_exactly_the_non_fixed_points(setup):
    _, _, sc, _, items, mem = setup
    out = mem.recall(items, n_iter=1)
    wrong = out["route_idx"] != np.arange(mem.n_items)
    fixed = scaffold_fixed_points(sc, mem.route_flat)
    assert (~fixed).sum() > 0, "no non-fixed points on the route: the test would be vacuous"
    np.testing.assert_array_equal(wrong, ~fixed)


# --- A4: item -> walk -> item --------------------------------------------------------

def test_cue_then_walk_reads_the_item_k_steps_away(setup):
    grid, box, sc, route, items, mem = setup
    out = mem.recall(items, n_iter=1)
    fixed = scaffold_fixed_points(sc, mem.route_flat)
    for v in ([1, 10, -7] if grid.dim == 1 else [(1, 0), (0, 1), (3, -2)]):
        target = route + np.asarray(v)
        inside = box.contains(target) & fixed
        assert inside.sum() > 0
        s = mem.walk_from_recall(out["g"][:, inside], v)
        np.testing.assert_array_equal(s, items[:, mem.route_index(grid.flatten(target[inside]))])


# --- cross-checks with the codebook-based functions --------------------------------

def test_matches_codebook_based_binding_and_recall(setup):
    grid, _, sc, route, items, mem = setup
    binding = SensoryBinding.fit(items, sc.place(grid.codebook()[:, grid.flatten(route)]))
    np.testing.assert_allclose(mem.binding.W_ps, binding.W_ps)
    np.testing.assert_allclose(mem.binding.W_sp, binding.W_sp)
    np.testing.assert_array_equal(mem.predict_items(mem.g_route),
                                  recall_from_grid(sc, binding, grid.encode(route))["s"])
    np.testing.assert_array_equal(mem.recall(items, 1)["s"], recall_from_cue(sc, binding, items, 1)["s"])


def test_control_without_scaffold_is_exact_for_clean_cues(setup):
    _, _, _, _, items, mem = setup
    np.testing.assert_array_equal(mem.recall_without_scaffold(items), items)


# --- helpers -----------------------------------------------------------------------

def test_fixed_points_are_the_same_states_in_ring_and_torus():
    """Same W_pg (same seed, same shapes) and the same state set: identical non-fixed states."""
    sets = []
    for grid in (RING, TORUS):
        sc = build_scaffold(grid, seed=5)
        nonfixed = np.flatnonzero(~scaffold_fixed_points(sc))
        sets.append({tuple(ph) for ph in grid.phases(grid.unflatten(nonfixed)).T})
    assert len(sets[0]) > 0
    assert sets[0] == sets[1]


def test_ring_distance():
    assert ring_distance(RING, [0, 0, 5], [3, 3599, 1805]).tolist() == [3, 1, 1800]
    a, b = TORUS.flatten([[0, 0], [59, 2]]), TORUS.flatten([[1, 58], [0, 0]])
    assert ring_distance(TORUS, a, b).tolist() == [3, 3]


def test_encode_walk_rejects_revisits():
    sc = build_scaffold(RING)
    with pytest.raises(ValueError, match="revisits"):
        EpisodeMemory.encode_walk(sc, 0, [1, -1], random_patterns(10, 3, np.random.default_rng(0)))
