"""Route tasks of task spec v2.0 (hpcpfc_lab.tasks.route): sites, routes, schedules, questions, token, scoring."""

import numpy as np
import pytest

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import JUMP, MOVES, STAY
from hpcpfc_lab.tasks.route import (DIR_OFFSET, DIR_VEC, K_INDEX, PHASES, RULE_OFFSET, RULES, TOKEN_DIM, RouteParams,
                                    b2_questions, carried_walk, make_route_batch, n_answers, none_index, oracle_steps,
                                    random_route, route_headings, score)
from hpcpfc_lab.tasks.seq import make_rng

V = 100
RP = RouteParams()
SP = special_tokens(V)
E = np.random.default_rng(0).choice([-1.0, 1.0], size=(V + 3, 16)) / 4.0


def batch(rule, L, delay=5, B=24, seed=0, region="train", items="test", **kw):
    return make_route_batch(rule, L, delay, B, make_rng(seed, RULES.index(rule), L), V, RP, region, items, E, **kw)


def test_sites_and_regions():
    assert RP.cells([[0, 0], [7, 3]]).tolist() == [[2, 2], [58, 26]]
    assert RP.regions == {"train": (0, 4), "test": (4, 8)}
    assert RP.cells([3, 0])[0] == 26 and RP.cells([4, 0])[0] == 34          # x <= 26 trains, x >= 34 tests
    assert RP.hop_steps == 7
    with pytest.raises(ValueError):
        RouteParams(regions={"train": (0, 9)})


@pytest.mark.parametrize("cols", [(0, 4), (4, 8)])
@pytest.mark.parametrize("n", [4, 10, 14])
def test_random_route_is_a_self_avoiding_walk_inside_the_region(cols, n):
    rng = np.random.default_rng(n)
    for _ in range(30):
        r = random_route(rng, n, cols, 8)
        assert r.shape == (n, 2)
        assert len({tuple(p) for p in r}) == n                                # no site twice
        assert (np.abs(np.diff(r, axis=0)).sum(axis=1) == 1).all()            # neighbouring sites
        assert (r[:, 0] >= cols[0]).all() and (r[:, 0] < cols[1]).all() and (r[:, 1] >= 0).all() and (r[:, 1] < 8).all()
    with pytest.raises(ValueError):
        random_route(rng, 33, cols, 8)


def test_route_headings():
    r = np.array([[[0, 0], [1, 0], [1, 1]]])
    v_in, v_out = route_headings(r)
    assert v_in[0].tolist() == [[0, 0], [1, 0], [0, 1]] and v_out[0].tolist() == [[1, 0], [0, 1], [0, 0]]


@pytest.mark.parametrize("region", ["train", "test"])
def test_study_schedule(region):
    L, D = 3, 5
    b = batch("A1", L, D, region=region)
    gap = RP.site_gap
    assert b.n_study == 1 + gap * (L + 1) == 33 and b.t_query == 38 and b.t_act == 38 and b.n_show == 0
    assert b.T == b.t_query + oracle_steps("A1", L, RP) + RP.query_slack
    seen_at = [0] + [gap * l for l in range(1, L + 2)]
    for t in range(b.n_study):                                # items only on the landmark steps
        if t in seen_at:
            assert (b.obs[t] == b.tokens[:, seen_at.index(t)]).all()
        else:
            assert (b.obs[t] == -1).all()
    assert (b.obs[b.n_study:] == -1).all()
    assert (b.tokens[:, 0] == SP["BEGIN"]).all() and (b.tokens[:, -1] == SP["END"]).all()
    assert (b.move[0] == STAY).all() and (b.move[b.n_study:b.t_query] == STAY).all() and (b.move[b.t_query:] == -1).all()
    assert b.write[:b.n_study].all() and not b.write[b.n_study:].any()
    # the real moves walk the route cell by cell: one cell per step, on each landmark at its step
    pos = b.start.copy()
    assert (pos == RP.cells(b.route[:, 0])).all()
    for t in range(1, b.n_study):
        step = np.asarray(MOVES)[b.move[t]]
        assert (np.abs(step).sum(axis=1) == 1).all()
        pos = pos + step
        if t in seen_at:
            assert (pos == b.slot_cells(np.full(b.B, seen_at.index(t)))).all()
    assert (pos == b.me).all()                                # the study ends on END
    lo, hi = RP.regions[region]
    assert (b.route[..., 0] >= lo).all() and (b.route[..., 0] < hi).all()


@pytest.mark.parametrize("rule", RULES)
def test_show_step_and_query_length(rule):
    b = batch(rule, 4, 2 if rule == "B0" else 5)
    shown = rule in ("A2", "B2")
    assert b.n_show == int(shown) and b.t_act == b.t_query + int(shown)
    assert b.T_q == b.n_show + oracle_steps(rule, 4, RP, b.cols) + RP.query_slack
    if shown:                                                 # X is seen, not written, and the task holds the step
        assert (b.obs[b.t_query] == b.tokens[np.arange(b.B), b.x_slot]).all()
        assert (b.move[b.t_query] == STAY).all() and not b.write[b.t_query].any()
        assert ((b.x_slot >= 1) & (b.x_slot <= b.L)).all()
    else:
        assert (b.obs[b.t_query:] == -1).all()
    assert (b.move[b.t_act:] == -1).all() and (b.obs[b.t_act:] == -1).all()
    assert b.step_input(b.t_query).query.all() and not b.step_input(b.t_query - 1).query.any()


def test_order_answers():
    L = 5
    b = batch("A1", L)
    assert (b.answers == b.tokens).all() and (b.n_ans == L + 2).all()
    b = batch("A5", L)
    assert (b.answers == b.tokens[:, ::-1]).all()
    b = batch("A2", L, B=200)
    assert (b.answers[:, 0] == b.tokens[np.arange(200), b.x_slot + 1]).all()
    assert (b.answers[b.x_slot == L, 0] == SP["END"]).all() and (b.x_slot == L).any() and (b.x_slot == 1).any()
    b = batch("A3", L, B=200)
    assert (b.answers[:, 0] == b.tokens[np.arange(200), b.k]).all() and set(b.k) == set(range(1, L + 1))
    b = batch("A3", L, B=200, k_range=(1, 3))
    assert set(b.k) == {1, 2, 3}
    with pytest.raises(ValueError):
        batch("A3", 2, k_range=(3, 6))


@pytest.mark.parametrize("segments", [1, 2, 3])
def test_b0_carried_delay(segments):
    L = 6
    b = batch("B0", L, segments, B=300)
    gap = RP.site_gap
    assert b.D == gap * segments and b.segments == segments and b.walk.shape == (300, segments + 1, 2)
    assert (b.walk[:, 0] == b.route[:, -1]).all()
    assert (np.abs(np.diff(b.walk, axis=1)).sum(axis=-1) == 1).all()                      # neighbouring sites
    assert (b.walk[..., 0] >= b.cols[0]).all() and (b.walk[..., 0] < b.cols[1]).all()
    assert (b.walk[..., 1] >= 0).all() and (b.walk[..., 1] < RP.n_sites).all()
    pos = RP.cells(b.route[:, -1])
    for t in range(b.n_study, b.t_query):                     # the delay's real moves carry the animal along the walk
        assert not b.write[t].any() and (b.obs[t] == -1).all()
        pos = pos + np.asarray(MOVES)[b.move[t]]
    assert (pos == b.me).all() and (b.me == RP.cells(b.walk[:, -1])).all()
    for i in range(b.B):                                      # the answer is what the stop site holds, or "nothing"
        hit = [s for s in range(L + 2) if (b.route[i, s] == b.walk[i, -1]).all()]
        assert b.answers[i, 0] == (b.tokens[i, hit[0]] if hit else none_index(V))
        assert b.answer_slot[i] == (hit[0] if hit else -1)
    frac = (b.answer_slot >= 0).mean()
    assert 0.15 < frac < 0.85                                 # both outcomes are common
    with pytest.raises(ValueError):
        batch("B0", L, 0)


@pytest.mark.parametrize("L", [2, 3, 6, 12])
def test_b2_questions(L):
    b = batch("B2", L, B=120)
    for i in range(b.B):
        occ = {tuple(p): s for s, p in enumerate(b.route[i])}
        p = b.route[i, b.x_slot[i]] + DIR_VEC[b.d[i]]
        while tuple(p) not in occ:                            # walk from X towards d to the first landmark
            assert b.cols[0] <= p[0] < b.cols[1] and 0 <= p[1] < RP.n_sites
            p = p + DIR_VEC[b.d[i]]
        assert occ[tuple(p)] == b.answer_slot[i] and b.answers[i, 0] == b.tokens[i, b.answer_slot[i]]
        assert 1 <= b.x_slot[i] <= L
        assert b.far[i] == (abs(b.answer_slot[i] - b.x_slot[i]) > 1)
        assert (b.x_slot[i], b.d[i], b.answer_slot[i]) in [q[:3] for q in b2_questions(b.route[i], b.cols, RP.n_sites)]
    if L == 2:
        assert not b.far.any()                                # with two objects every answer is a route neighbour
    else:
        assert b.far.mean() >= RP.b2_far_frac


def test_b2_span_bounds_the_walk():
    for L in RP.lengths:
        rng = np.random.default_rng(L)
        worst = max(q[3] for _ in range(300) for q in b2_questions(random_route(rng, L + 2, (0, 4), 8), (0, 4), 8))
        assert worst <= min(max(1, L - 2), 7)
        assert oracle_steps("B2", L, RP, (0, 4)) == RP.site_gap * min(max(1, L - 2), 7) - RP.read_radius + 3


def test_oracle_steps():
    assert oracle_steps("A1", 2, RP) == oracle_steps("A5", 2, RP) == 2 + 7 * 3
    assert oracle_steps("A3", 8, RP) == 2 + 7 * 8 and oracle_steps("A2", 8, RP) == 9 and oracle_steps("B0", 8, RP) == 1
    with pytest.raises(ValueError):
        oracle_steps("A4", 2, RP)


def test_token():
    b = batch("B2", 4)
    assert b.token.shape == (b.T, b.B, TOKEN_DIM) and TOKEN_DIM == 14
    assert (b.token[:b.n_study, :, PHASES.index("study")] == 1).all()
    assert (b.token[b.n_study:b.t_query, :, PHASES.index("delay")] == 1).all()
    assert (b.token[b.t_query:, :, PHASES.index("query")] == 1).all()
    assert (b.token[:, :, :len(PHASES)].sum(axis=-1) == 1).all()
    assert (b.token[:b.t_query, :, RULE_OFFSET:] == 0).all()                  # the rule comes with the query
    q = b.token[b.t_query:]
    assert (q[:, :, RULE_OFFSET + RULES.index("B2")] == 1).all() and (q[:, :, RULE_OFFSET:K_INDEX].sum(axis=-1) == 1).all()
    assert (q[:, np.arange(b.B), DIR_OFFSET + b.d] == 1).all() and (q[:, :, DIR_OFFSET:].sum(axis=-1) == 1).all()
    b = batch("A3", 6)
    assert np.allclose(b.token[b.t_query:, :, K_INDEX], b.k / RP.k_scale) and (b.token[:, :, DIR_OFFSET:] == 0).all()
    assert (batch("A1", 3).token[:, :, K_INDEX:] == 0).all()


def test_items_and_embeddings():
    b = batch("A1", 12, items="test")
    assert b.E is None and b.n_from_set == 12
    objs = b.tokens[:, 1:-1]
    assert (objs >= 80).all() and (objs < 100).all()
    assert all(len(set(r)) == 12 for r in objs)               # distinct objects
    b = batch("A1", 6, items="train")
    assert b.E.shape == (b.B, V + 3, E.shape[1])
    assert (b.E[:, V:] == E[V:]).all()                        # the markers keep the model's rows
    assert not np.allclose(b.E[0, :V], b.E[1, :V]) and not np.allclose(b.E[0, :V], E[:V])
    assert b.step_input(0).E.shape == b.E.shape and batch("A1", 6, items="test").step_input(0).E is None
    with pytest.raises(ValueError):
        make_route_batch("A1", 3, 0, 4, make_rng(0), V, RP, "train", "train")          # needs the model's E


def test_same_rng_same_batch():
    a, b = batch("B2", 6, seed=3), batch("B2", 6, seed=3)
    for name in ("route", "tokens", "x_slot", "d", "answers", "obs", "move", "token"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert not np.array_equal(a.route, batch("B2", 6, seed=4).route)


def test_unknown_rule():
    with pytest.raises(ValueError):
        batch("A4", 3)
    assert n_answers(V) == V + 3 and none_index(V) == SP["FLOOR"]


def _arrays(b):
    return np.full((b.T, b.B), 0), np.full((b.T, b.B), -1)          # every command +x, no answer


def test_score_replay_takes_the_answers_after_each_jump():
    b = batch("A1", 3, B=4)
    t0, n = b.t_act, b.L + 2
    cmd, pred = _arrays(b)
    jumps = t0 + 3 * np.arange(n)                             # a jump every third step, the report one step later
    cmd[jumps] = JUMP
    pred[jumps + 1] = b.answers.T
    s = score(b, cmd, pred)
    assert s["episode_correct"].all() and s["lenient_correct"].all() and (s["n_given"] == n).all()
    assert (s["answer_step"] == jumps[-1] + 1).all()
    # an answer on a step that follows no jump is not scored
    pred2 = pred.copy()
    pred2[t0 + 2, 0] = 7
    assert score(b, cmd, pred2)["episode_correct"].all()
    # one more jump back to the landmark just reported repeats its report: wrong as scored, right when repeats drop
    cmd3, pred3 = cmd.copy(), pred.copy()
    cmd3[jumps[1] + 1, 0] = JUMP
    pred3[jumps[1] + 2, 0] = b.answers[0, 1]
    s = score(b, cmd3, pred3)
    assert not s["episode_correct"][0] and s["lenient_correct"][0] and s["episode_correct"][1:].all()
    # a jump whose next step gives no answer: wrong as scored; lenient skips the missing answer
    cmd4 = cmd.copy()
    cmd4[jumps[1] + 1, 1] = JUMP
    s = score(b, cmd4, pred)
    assert not s["episode_correct"][1] and s["lenient_correct"][1]
    # a wrong item, a missing report and a jump before t_act
    pred5 = pred.copy()
    pred5[jumps[2] + 1, 2] = (b.answers[2, 2] + 1) % V
    s = score(b, cmd, pred5)
    assert not s["episode_correct"][2] and not s["lenient_correct"][2]
    cmd6 = cmd.copy()
    cmd6[jumps[-1], 3] = 0
    assert not score(b, cmd6, pred)["episode_correct"][3]
    cmd7, pred7 = cmd.copy(), pred.copy()
    cmd7[t0 - 2] = JUMP
    pred7[t0 - 1] = 5
    assert score(b, cmd7, pred7)["episode_correct"].all()


def test_score_single_takes_the_first_stay():
    b = batch("A2", 4, B=3)
    t0 = b.t_act
    cmd, pred = _arrays(b)
    pred[:] = (b.answers[:, 0] + 1) % V                       # a wrong answer on every step ...
    cmd[t0 + 5] = STAY
    pred[t0 + 5] = b.answers[:, 0]                            # ... but the right one on the stop
    cmd[t0 + 7] = STAY                                        # later stops do not count
    s = score(b, cmd, pred)
    assert s["episode_correct"].all() and (s["answer_step"] == t0 + 5).all() and (s["n_given"] == 1).all()
    cmd[t0 + 2, 0] = STAY                                     # an earlier stop is the answer
    s = score(b, cmd, pred)
    assert not s["episode_correct"][0] and s["answer_step"][0] == t0 + 2 and s["episode_correct"][1:].all()
    cmd2, _ = _arrays(b)                                      # never stopping is wrong
    s = score(b, cmd2, pred)
    assert not s["episode_correct"].any() and (s["answer_step"] == -1).all()
    cmd3, _ = _arrays(b)                                      # the show step (before t_act) is not a stop
    cmd3[b.t_query] = STAY
    assert not score(b, cmd3, pred)["episode_correct"].any()


def test_carried_walk_stays_in_the_region():
    rng = np.random.default_rng(0)
    w = carried_walk(rng, np.tile([[4, 0]], (500, 1)), 3, (4, 8), 8)
    assert (w[..., 0] >= 4).all() and (w[..., 1] >= 0).all() and len({tuple(p) for p in w[:, 1]}) == 2
