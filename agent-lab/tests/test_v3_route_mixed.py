"""Mixed batches of route episodes (hpcpfc_lab.tasks.route_mixed) and the optional forced count of B2 questions."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.tasks.route import RULES, TOKEN_DIM, RouteParams, make_route_batch
from hpcpfc_lab.tasks.route_mixed import merge_routes, route_combos, sample_route_groups, sample_route_mixed
from hpcpfc_lab.tasks.seq import make_rng

RP = RouteParams()
N_ITEMS = 100


@pytest.fixture(scope="module")
def E():
    return build_model(preset_config("v3.3", n_a=16), 0).cortex.E.numpy()


def groups_of(E, specs, B=3, seed=0):
    return [make_route_batch(rule, L, delay, B, make_rng(seed, 5, i), N_ITEMS, RP, region, items, E)
            for i, (rule, L, delay, region, items) in enumerate(specs)]


SPECS = [("A1", 4, 5, "train", "train"), ("A2", 2, 0, "test", "test"), ("B0", 3, 2, "train", "train"),
         ("B2", 6, 20, "train", "test")]


def test_merge_is_left_aligned_and_padded(E):
    groups = groups_of(E, SPECS)
    mb = merge_routes(groups, E)
    assert mb.T == max(g.T for g in groups) and mb.B == sum(g.B for g in groups)
    assert mb.token.shape == (mb.T, mb.B, TOKEN_DIM)
    for g, sl in zip(groups, mb.slices):
        assert np.array_equal(mb.obs[:g.T, sl], g.obs) and np.array_equal(mb.move[:g.T, sl], g.move)
        assert np.array_equal(mb.write[:g.T, sl], g.write) and np.array_equal(mb.token[:g.T, sl], g.token)
        assert np.array_equal(mb.start[sl], g.start)
        # padding: a real "stay", nothing seen or written, a zero token, no phase
        assert (mb.obs[g.T:, sl] == -1).all() and (mb.move[g.T:, sl] == STAY).all()
        assert not mb.write[g.T:, sl].any() and not mb.token[g.T:, sl].any()
        assert mb.valid[:g.T, sl].all() and not mb.valid[g.T:, sl].any()
        steps = np.arange(mb.T)[:, None]
        assert np.array_equal(mb.query[:, sl], (steps >= g.t_query) & (steps < g.T) & np.ones((1, g.B), dtype=bool))
        assert np.array_equal(mb.act[:, sl], (steps >= g.t_act) & (steps < g.T) & np.ones((1, g.B), dtype=bool))
    # the step that shows X is in the query phase but not driven by PFC
    shown = mb.query & ~mb.act
    for g, sl in zip(groups, mb.slices):
        assert shown[:, sl].sum() == g.n_show * g.B
    assert np.array_equal(mb.group_index(), np.repeat(np.arange(len(groups)), 3))


def test_merge_embeddings(E):
    groups = groups_of(E, SPECS)
    mb = merge_routes(groups, E)
    assert mb.E.shape == (mb.B, N_ITEMS + 3, E.shape[1])
    for g, sl in zip(groups, mb.slices):
        if g.E is None:     # a fixed item set gets the model's embedding
            assert np.array_equal(mb.E[sl], np.broadcast_to(E, (g.B,) + E.shape))
        else:
            assert np.array_equal(mb.E[sl], g.E)
    with pytest.raises(ValueError, match="fixed embedding"):
        merge_routes(groups)
    fixed_only = merge_routes([g for g in groups if g.E is None])
    assert fixed_only.E is None


def test_step_input_matches_the_groups(E):
    groups = groups_of(E, SPECS)
    mb = merge_routes(groups, E)
    for t in (0, 10, min(g.T for g in groups) - 1, mb.T - 1):
        inp = mb.step_input(t)
        assert inp.t == t and inp.E.shape[0] == mb.B
        for g, sl in zip(groups, mb.slices):
            if t < g.T:
                ref = g.step_input(t)
                assert torch.equal(inp.obs[sl], ref.obs) and torch.equal(inp.move[sl], ref.move)
                assert torch.equal(inp.write[sl], ref.write) and torch.equal(inp.token[sl], ref.token)
                assert torch.equal(inp.query[sl], ref.query)
            else:
                assert not inp.query[sl].any() and (inp.move[sl] == STAY).all()


def test_merge_rejects_nothing_and_mixed_vocabularies(E):
    with pytest.raises(ValueError, match="no groups"):
        merge_routes([])
    a = make_route_batch("A1", 2, 0, 2, make_rng(0, 1), N_ITEMS, RP, "train", "test")
    b = make_route_batch("A1", 2, 0, 2, make_rng(0, 2), 50, RouteParams(item_sets={"train": (0, 50), "test": (40, 50)}),
                         "train", "test")
    with pytest.raises(ValueError, match="n_items"):
        merge_routes([a, b])


def test_route_combos_use_segments_for_b0():
    combos = route_combos(("A1", "B0"), (2, 8), RP)
    assert combos == [("A1", 2, 0), ("A1", 2, 5), ("A1", 2, 20), ("A1", 8, 0), ("A1", 8, 5), ("A1", 8, 20),
                      ("B0", 2, 1), ("B0", 2, 2), ("B0", 2, 3), ("B0", 8, 1), ("B0", 8, 2), ("B0", 8, 3)]


def test_sample_groups_draws_every_episode(E):
    combos = route_combos(RULES, (2, 3, 4, 6, 8), RP)
    groups = sample_route_groups(make_rng(0, 7), combos, 64, N_ITEMS, RP, "train", "train", E, (1, 6))
    assert sum(g.B for g in groups) == 64
    assert len({(g.rule, g.L, g.segments if g.rule == "B0" else g.D) for g in groups}) == len(groups)
    assert all(g.E is not None for g in groups)                 # the training set is resampled per episode
    assert all((g.k <= 6).all() and (g.k >= 1).all() for g in groups if g.rule == "A3")
    mb = sample_route_mixed(make_rng(0, 7), combos, 64, N_ITEMS, RP, "train", "train", E, (1, 6))
    assert mb.B == 64 and [g.rule for g in mb.groups] == [g.rule for g in groups]      # the same draw


def test_b2_forced_count(E):
    rng = lambda: make_rng(0, 9)
    default = make_route_batch("B2", 6, 0, 8, rng(), N_ITEMS, RP, "train", "test")
    same = make_route_batch("B2", 6, 0, 8, rng(), N_ITEMS, RP, "train", "test", n_far=4)     # ceil(0.5 * 8)
    assert np.array_equal(default.route, same.route) and np.array_equal(default.x_slot, same.x_slot)
    assert default.far.sum() >= 4
    assert make_route_batch("B2", 6, 0, 8, rng(), N_ITEMS, RP, "train", "test", n_far=8).far.all()
    assert not make_route_batch("B2", 2, 0, 8, rng(), N_ITEMS, RP, "train", "test", n_far=8).far.any()  # none at L = 2
    with pytest.raises(ValueError, match="n_far"):
        make_route_batch("B2", 6, 0, 8, rng(), N_ITEMS, RP, "train", "test", n_far=9)


def test_b2_forced_fraction_of_small_groups(E):
    """Groups of one episode: the forced count is 0 or 1 at random, so about half the episodes are forced (the
    ceiling would force all of them). Unforced questions are far only now and then (v3-M1: 0.16 at L = 6)."""
    combos = [("B2", 6, 0), ("B2", 6, 5), ("B2", 6, 20)]
    far = []
    for i in range(60):
        for g in sample_route_groups(make_rng(1, 11, i), combos, 2, N_ITEMS, RP, "train", "test"):
            far += g.far.tolist()
    assert 0.35 < np.mean(far) < 0.8
