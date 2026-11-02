"""Stage A episode generation (hpcpfc_lab.tasks.seq)."""

import numpy as np
import pytest

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.tasks.seq import (PLUS_X, RULES, X_SHOWN_Q, Y_SHOWN_Q, answer_mask, binary_index, make_batch, make_rng,
                                  n_answers, oracle_steps)

V, SIDE = 100, 60
SP = special_tokens(V)


def batch(rule, L=6, D=3, B=50, region=(0, 30), items=(0, 80), seed=0):
    return make_batch(rule, L, D, B, make_rng(seed, 7), V, SIDE, region, items)


@pytest.mark.parametrize("rule", RULES)
def test_study_and_delay_schedule(rule):
    b = batch(rule)
    L, D = b.L, b.D
    assert (b.tokens[:, 0] == SP["BEGIN"]).all() and (b.tokens[:, -1] == SP["END"]).all()
    assert (b.obs[:L + 2] == b.tokens.T).all() and b.write[:L + 2].all() and not b.write[L + 2:].any()
    assert (b.move[0] == STAY).all() and (b.move[1:L + 2] == PLUS_X).all()
    assert (b.move[L + 2:b.t_query] == STAY).all() and (b.obs[L + 2:b.t_query] == -1).all()
    assert (b.move[b.t_query:] == -1).all()
    assert b.T_q == oracle_steps(rule, L) + 4 and b.T == L + 2 + D + b.T_q
    # objects distinct within an episode, from the requested set
    objs = b.tokens[:, 1:-1]
    assert all(len(set(r)) == L for r in objs) and ((objs >= 0) & (objs < 80)).all()


def test_regions_and_positions():
    for region in ((0, 30), (30, 60)):
        b = batch("A1", L=24, region=region, B=200)
        last = b.start[:, 0] + b.L + 1
        assert (b.start[:, 0] >= region[0]).all() and (last < region[1]).all()
        assert ((b.start[:, 1] >= 0) & (b.start[:, 1] < SIDE)).all()
    p = b.slot_position(np.full(b.B, 3))
    assert (p[:, 0] == b.start[:, 0] + 3).all() and (p[:, 1] == b.start[:, 1]).all()


def test_small_item_set_is_filled_from_outside():
    b = batch("A1", L=24, items=(80, 100), B=30)
    assert b.n_from_set == 20
    objs = b.tokens[:, 1:-1]
    assert all(len(set(r)) == 24 for r in objs)
    assert all(set(range(80, 100)) <= set(r) for r in objs)


def test_query_display_and_targets():
    b = batch("A2")
    rows = np.arange(b.B)
    assert (b.obs[b.t_query + X_SHOWN_Q] == b.tokens[rows, b.x_slot]).all()
    assert not b.write[b.t_query:].any()
    assert (b.target[-1] == b.tokens[rows, b.x_slot + 1]).all() and (b.target[:-1] == -1).all()

    b = batch("A4")
    assert (b.x_slot != b.y_slot).all()
    assert (b.obs[b.t_query + Y_SHOWN_Q] == b.tokens[rows, b.y_slot]).all()
    first = np.where(b.x_slot < b.y_slot, binary_index(V, 0), binary_index(V, 1))
    assert (b.target[-1] == first).all()
    assert answer_mask("A4", V)[first].all() and not answer_mask("A4", V)[:V + 3].any()

    b = batch("A3")
    assert ((b.k >= 1) & (b.k <= b.L)).all() and (b.target[-1] == b.tokens[rows, b.k]).all()

    b = batch("A1")
    tq, L = b.t_query, b.L
    for j in range(1, L + 2):
        assert (b.target[tq + j + 1] == b.tokens[:, j]).all()
    assert (b.target >= 0).sum(axis=0).tolist() == [L + 1] * b.B

    b = batch("A5")
    for j in range(1, L + 2):
        assert (b.target[tq + j] == b.tokens[:, L + 1 - j]).all()
    assert n_answers(V) == V + 5


def test_same_key_same_episodes():
    a, b = batch("A3", seed=3), batch("A3", seed=3)
    assert (a.tokens == b.tokens).all() and (a.start == b.start).all() and (a.k == b.k).all()
