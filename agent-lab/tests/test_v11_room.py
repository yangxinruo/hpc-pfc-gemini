"""Stage B room episodes (hpcpfc_lab.tasks.room)."""

import numpy as np
import pytest

from hpcpfc_lab.hpc.routes import snake_2d
from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import MOVES, STAY
from hpcpfc_lab.tasks.room import (DIR_VEC, ROOM_RULES, answer_blocks, answer_mask, answer_offsets, delay_walk,
                                   direction_of, make_room_batch, n_answers, oracle_steps, unit_move_index)
from hpcpfc_lab.tasks.seq import X_SHOWN_Q, Y_SHOWN_Q, make_rng
from hpcpfc_lab.tasks.seq import answer_mask as seq_answer_mask
from hpcpfc_lab.tasks.seq import n_answers as seq_n_answers

N_ITEMS, SIDE = 100, 60
FLOOR = special_tokens(N_ITEMS)["FLOOR"]


def batch(rule, n=5, K=4, D=5, B=64, seed=0, region=(0, 30), items=(0, 80)):
    return make_room_batch(rule, n, K, D, B, make_rng(seed, 7, n, K, D), N_ITEMS, SIDE, region, items)


@pytest.mark.parametrize("rule", ROOM_RULES)
@pytest.mark.parametrize("n,K,D", [(5, 2, 0), (5, 24, 5), (9, 16, 20)])
def test_schedule(rule, n, K, D):
    b = batch(rule, n, K, D)
    assert b.T == n * n + D + oracle_steps(rule, n) + 4
    # real moves from the study start reproduce the snake and end on "me"
    route = snake_2d(n)
    assert (b.route == route).all()
    pos = np.broadcast_to(route[0], (b.B, 2)).copy()
    assert (b.move[0] == STAY).all()
    for t in range(1, b.t_query):
        pos = pos + np.array(MOVES)[b.move[t]]
        if t < n * n:
            assert (pos == route[t]).all()
        else:
            assert (pos == b.walk[:, t - n * n + 1]).all()
    assert (pos == b.me).all()
    assert ((b.walk >= 0) & (b.walk < n)).all()
    assert (b.move[b.t_query:] == -1).all()
    # every study cell is seen and written, nothing afterwards is written
    assert (b.obs[:n * n] == b.cells[:, route[:, 0] * n + route[:, 1]].T).all()
    assert b.write[:n * n].all() and not b.write[n * n:].any()
    assert (b.obs[n * n:b.t_query] == -1).all()
    # only the last query step is scored
    assert (b.target[:-1] == -1).all() and (b.target[-1, :, 0] >= 0).all()


@pytest.mark.parametrize("K", [2, 8, 24])
def test_layout(K):
    b = batch("B0", n=5, K=K, items=(80, 100))
    objects = b.cells != FLOOR
    assert (objects.sum(axis=1) == K).all()
    for row in b.cells:
        obj = row[row != FLOOR]
        assert len(np.unique(obj)) == K
        assert (obj < N_ITEMS).all()
    if K <= 20:
        assert ((b.cells[objects] >= 80) & (b.cells[objects] < 100)).all()
    assert b.n_from_set == min(K, 20)


def test_room_in_region():
    for region in ((0, 30), (30, 60)):
        b = batch("B1", n=9, region=region, B=256)
        assert (b.lower[:, 0] >= region[0]).all() and (b.lower[:, 0] + 9 <= region[1]).all()
        assert (b.lower[:, 1] >= 0).all() and (b.lower[:, 1] < SIDE).all()


def test_delay_walk_stays_inside_and_moves():
    rng = np.random.default_rng(0)
    w = delay_walk(rng, np.zeros((500, 2), dtype=np.int64), 5, 30)
    assert ((w >= 0) & (w < 5)).all()
    assert (np.abs(np.diff(w, axis=1)).sum(axis=-1) == 1).all()
    assert len(np.unique(w[:, -1], axis=0)) > 5


def test_shown_items():
    for rule in ("B1", "B2", "B3", "B4"):
        b = batch(rule)
        rows = np.arange(b.B)
        assert (b.obs[b.t_query + X_SHOWN_Q] == b.cells[rows, b.x_cell]).all()
        if rule in ("B3", "B4"):
            assert (b.obs[b.t_query + Y_SHOWN_Q] == b.cells[rows, b.y_cell]).all()
            assert (b.x_cell != b.y_cell).all()
        else:
            assert (b.obs[b.t_query + 1:] == -1).all()
        assert (b.cells[rows, b.x_cell] != FLOOR).all()


def test_targets_match_geometry():
    off = answer_offsets(N_ITEMS, 8)
    rows = np.arange(64)
    b = batch("B0", D=5)
    assert (b.target[-1, :, 0] == b.item_at(b.me)).all()
    b = batch("B1", n=9)
    disp = b.local(b.x_cell) - b.me
    assert (b.target[-1, :, 0] == off["dx"] + 8 + disp[:, 0]).all()
    assert (b.target[-1, :, 1] == off["dy"] + 8 + disp[:, 1]).all()
    b = batch("B2", n=7, K=16)
    end = b.local(b.x_cell) + b.k[:, None] * DIR_VEC[b.d]
    assert ((end >= 0) & (end < 7)).all() and (b.k >= 1).all()
    assert (b.target[-1, :, 0] == b.item_at(end)).all()
    b = batch("B3", n=7, K=8)
    dx = np.abs(b.local(b.x_cell) - b.me).sum(axis=1)
    dy = np.abs(b.local(b.y_cell) - b.me).sum(axis=1)
    assert (dx != dy).all()
    assert (b.target[-1, :, 0] == off["near"] + (dx > dy)).all()
    b = batch("B4", n=7, K=8)
    d = b.local(b.x_cell) - b.local(b.y_cell)
    assert (np.abs(d[:, 0]) != np.abs(d[:, 1])).all()
    assert (b.target[-1, :, 0] == off["dirs"] + direction_of(d)).all()
    assert rows.size == b.B


def test_few_objects_redraw():
    # with K = 2 some layouts admit no valid B3 / B4 question; they are drawn again
    for rule in ("B3", "B4"):
        b = batch(rule, n=5, K=2, D=0, B=512)
        assert (b.x_cell >= 0).all() and (b.y_cell >= 0).all()


def test_b2_covers_every_direction_and_k():
    b = batch("B2", n=5, K=24, B=4000)
    centre = (b.local(b.x_cell) == 2).all(axis=1)
    pairs = set(zip(b.d[centre].tolist(), b.k[centre].tolist()))
    assert pairs == {(d, k) for d in range(4) for k in (1, 2)}


def test_answer_classes():
    off = answer_offsets(N_ITEMS, 8)
    assert off["near"] == N_ITEMS + 3 and off["dirs"] == seq_n_answers(N_ITEMS)      # B3 on A4's two classes
    assert n_answers(N_ITEMS, 8) == off["end"] == seq_n_answers(N_ITEMS) + 4 + 17 + 17
    masks = {r: answer_mask(r, N_ITEMS, 8) for r in ROOM_RULES}
    assert (masks["B3"][:seq_n_answers(N_ITEMS)] == seq_answer_mask("A4", N_ITEMS)).all()
    assert not (masks["B1"] & masks["B3"]).any() and not (masks["B3"] & masks["B4"]).any()
    assert not masks["B0"][seq_n_answers(N_ITEMS) - 2:].any()      # no binary class for item rules
    assert len(answer_blocks("B1", N_ITEMS, 8)) == 2


def test_direction_and_moves():
    assert (direction_of(np.array([[3, 1], [-3, 2], [1, 4], [0, -2]])) == [0, 1, 2, 3]).all()
    assert (unit_move_index(DIR_VEC) == np.arange(4)).all()
    with pytest.raises(ValueError):
        unit_move_index(np.array([[1, 1]]))


def test_deterministic():
    a, b = batch("B3", seed=3), batch("B3", seed=3)
    assert (a.cells == b.cells).all() and (a.walk == b.walk).all() and (a.target == b.target).all()


def test_bad_arguments():
    with pytest.raises(ValueError):
        batch("B0", n=5, K=26)
    with pytest.raises(ValueError):
        make_room_batch("B0", 11, 4, 0, 4, make_rng(0), N_ITEMS, SIDE, (0, 30), (0, 80), disp_max=8)
    with pytest.raises(ValueError):
        batch("A1")
