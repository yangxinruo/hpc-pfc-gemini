import numpy as np
import pytest

from hpcpfc_lab.hpc.routes import (Box, box_route, positions_from_velocities, random_walk, snake_2d,
                                   track_1d, velocities)
from hpcpfc_lab.hpc.vhash_replay import snake_route


def test_track_1d():
    np.testing.assert_array_equal(track_1d(4, start=7), [7, 8, 9, 10])
    np.testing.assert_array_equal(velocities(track_1d(5)), [1, 1, 1, 1])


@pytest.mark.parametrize("fast_axis", [0, 1])
def test_snake_visits_every_cell_once_with_unit_steps(fast_axis):
    side, lower = 6, (3, 11)
    route = snake_2d(side, lower, fast_axis)
    assert route.shape == (side * side, 2)
    assert len({tuple(p) for p in route}) == side * side
    assert np.all(Box(2, side, lower).contains(route))
    assert np.all(np.abs(velocities(route)).sum(axis=1) == 1)


def test_snake_matches_11rooms_route():
    np.testing.assert_array_equal(snake_2d(10, (30, 30)), snake_route(10, (30, 30)))


def test_box_route_dispatch():
    np.testing.assert_array_equal(box_route(Box(1, 5, (2,))), track_1d(5, 2))
    np.testing.assert_array_equal(box_route(Box(2, 4, (1, 2))), snake_2d(4, (1, 2)))


def test_box_lower_broadcasts_in_2d():
    assert Box(2, 3, (0,)).lower == (0, 0)
    with pytest.raises(ValueError):
        Box(1, 3, (0, 0))


@pytest.mark.parametrize("route", [track_1d(9, -3), snake_2d(5, (2, -1), fast_axis=1)])
def test_positions_from_velocities_inverts_velocities(route):
    np.testing.assert_array_equal(positions_from_velocities(route[0], velocities(route)), route)


def test_box_contains():
    box = Box(2, 3, (1, 1))
    assert box.contains([[1, 1], [3, 3]]).tolist() == [True, True]
    assert box.contains([[0, 1], [4, 2], [2, 4]]).tolist() == [False, False, False]
    assert Box(1, 4, (2,)).contains([1, 2, 5, 6]).tolist() == [False, True, True, False]


@pytest.mark.parametrize("box", [Box(1, 7, (3,)), Box(2, 5, (10, 20))])
def test_random_walk_stays_in_box_with_unit_steps(box):
    walk = random_walk(box, 300, np.random.default_rng(0))
    assert len(walk) == 301
    assert np.all(box.contains(walk))
    steps = np.abs(velocities(walk)).reshape(300, -1).sum(axis=1)
    assert np.all(steps == 1)
    np.testing.assert_array_equal(walk, random_walk(box, 300, np.random.default_rng(0)))


def test_random_walk_rejects_bad_start():
    with pytest.raises(ValueError):
        random_walk(Box(1, 5), 3, np.random.default_rng(0), start=9)
