"""B1, B3, B4 on the route environment (hpcpfc_lab.tasks.route_space, route_space_oracle): questions, schedules,
answers, token, scoring, and the scripted controller through the complete step()."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.tasks.route import DIRECTIONS, PHASES, RULES, TOKEN_DIM, RouteParams, make_route_batch
from hpcpfc_lab.tasks.route import n_answers as route_n_answers
from hpcpfc_lab.tasks.route_space import (ME_RULES, N_SHOWN, NEAR, ORACLE_STEPS, SPACE_RULES, TOKEN_DIM_SPACE,
                                          SpaceParams, answer_blocks, answer_offsets, b3_questions, b4_questions,
                                          delays_of, direction_of, disp_max, make_space_batch, manhattan, n_answers,
                                          score)
from hpcpfc_lab.tasks.route_space_oracle import (SpaceOracle, SpaceOraclePFC, answers_given, run_and_score,
                                                 visits_read)
from hpcpfc_lab.tasks.route_train import lattice_h
from hpcpfc_lab.tasks.seq import make_rng

V = 100
RP = RouteParams()
SPP = SpaceParams()
TOK = special_tokens(V)
OFF = answer_offsets(V, RP)
E = np.random.default_rng(0).choice([-1.0, 1.0], size=(V + 3, 16)) / 4.0


def batch(rule, L, delay=1, B=48, seed=0, region="train", items="test", **kw):
    rng = make_rng(seed, 70, SPACE_RULES.index(rule), L, delay)
    return make_space_batch(rule, L, delay, B, rng, V, RP, SPP, region, items, E, **kw)


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.3", n_a=16), 0)


def test_answer_layout():
    assert disp_max(RP) == (3, 7)
    assert OFF == {"items": 0, "near": V + 3, "dirs": V + 5, "dx": V + 9, "dy": V + 16, "end": V + 31}
    assert OFF["near"] == route_n_answers(V)                       # the new classes follow the route tasks' items
    assert n_answers(V, RP) == V + 3 + len(NEAR) + len(DIRECTIONS) + 7 + 15
    assert [(s.start, s.stop) for s in answer_blocks("B1", V, RP)] == [(V + 9, V + 16), (V + 16, V + 31)]
    assert [(s.start, s.stop) for s in answer_blocks("B3", V, RP)] == [(V + 3, V + 5)]
    assert [(s.start, s.stop) for s in answer_blocks("B4", V, RP)] == [(V + 5, V + 9)]
    with pytest.raises(ValueError):
        answer_blocks("B2", V, RP)
    d = np.array([[2, 1], [-3, 0], [1, 4], [0, -2]])
    assert [DIRECTIONS[i] for i in direction_of(d)] == ["east", "west", "north", "south"]
    assert manhattan(d).tolist() == [3, 3, 5, 2]


def test_the_plans_example():
    # the example given to the user: BEGIN (1,2) -> A (1,3) -> B (2,3) -> END (2,2), carried to the empty site (3,1)
    route = np.array([[1, 2], [1, 3], [2, 3], [2, 2]])
    me = np.array([3, 1])
    assert (route[1] - me).tolist() == [-2, 2]                                         # B1 with X = A
    assert manhattan(route[1] - me) == 4 and manhattan(route[2] - me) == 3             # B3: Y = B is nearer
    assert (1, 2) in b3_questions(route, me) and (2, 1) in b3_questions(route, me)
    assert DIRECTIONS[direction_of(route[1] - route[2])] == "west"                     # B4 with X = A, Y = B
    assert b4_questions(route) == [(1, 2), (2, 1)]
    # a tie (B3) and equal axes (B4) are not asked: here the objects in slots 1 and 3 are both 1 site from "me"
    assert b3_questions(np.array([[2, 0], [1, 0], [0, 0], [0, 1], [1, 1]]), np.array([1, 1])) == [(1, 2), (2, 1), (2, 3),
                                                                                                 (3, 2)]
    assert b4_questions(np.array([[0, 0], [1, 0], [1, 1], [2, 1], [2, 0]])) == [(1, 2), (2, 1), (2, 3), (3, 2)]


@pytest.mark.parametrize("rule", SPACE_RULES)
@pytest.mark.parametrize("region", ["train", "test"])
def test_schedule(rule, region):
    L = 4
    delay = 2 if rule in ME_RULES else 5
    b = batch(rule, L, delay, region=region)
    gap = RP.site_gap
    n_study = 1 + gap * (L + 1)
    D = gap * delay if rule in ME_RULES else delay
    assert (b.n_study, b.D, b.t_query, b.n_show) == (n_study, D, n_study + D, N_SHOWN[rule])
    assert b.t_act == b.t_query + N_SHOWN[rule] and b.T == b.t_act + ORACLE_STEPS[rule] + RP.query_slack
    assert b.write[:n_study].all() and not b.write[n_study:].any()
    assert (b.move[:b.t_act] >= 0).all() and (b.move[b.t_act:] == -1).all()            # PFC drives from t_act on
    assert (b.move[b.t_query:b.t_act] == STAY).all()                                   # the show steps are held
    rows = np.arange(b.B)
    assert np.array_equal(b.obs[b.t_query], b.tokens[rows, b.x_slot])
    if rule != "B1":
        assert np.array_equal(b.obs[b.t_query + 1], b.tokens[rows, b.y_slot]) and (b.x_slot != b.y_slot).all()
        assert ((b.y_slot >= 1) & (b.y_slot <= L)).all()
    assert ((b.x_slot >= 1) & (b.x_slot <= L)).all()                                   # objects, not BEGIN or END
    assert (b.obs[n_study:b.t_query] == -1).all() and (b.obs[b.t_act:] == -1).all()
    lo, hi = RP.regions[region]
    assert (b.route[..., 0] >= lo).all() and (b.route[..., 0] < hi).all() and (b.walk[..., 0] >= lo).all()
    # the delay: a walk over neighbouring sites from END (B1, B3), or "stay" on END (B4)
    assert np.array_equal(b.walk[:, 0], b.route[:, -1])
    if rule in ME_RULES:
        assert b.walk.shape == (b.B, delay + 1, 2) and (np.abs(np.diff(b.walk, axis=1)).sum(-1) == 1).all()
        assert (b.move[n_study:b.t_query] < STAY).all()
    else:
        assert b.walk.shape == (b.B, 1, 2) and (b.move[n_study:b.t_query] == STAY).all()
    assert np.array_equal(b.me, RP.cells(b.walk[:, -1]))


def test_answers_and_flags():
    rows = np.arange(48)
    b = batch("B1", 6, 3)
    me = b.walk[:, -1]
    assert np.array_equal(b.disp, b.route[rows, b.x_slot] - me)
    assert np.array_equal(b.answers[:, 0] - OFF["dx"] - 3, b.disp[:, 0])
    assert np.array_equal(b.answers[:, 1] - OFF["dy"] - 7, b.disp[:, 1])
    on = (b.route == me[:, None]).all(-1)
    assert np.array_equal(b.me_slot >= 0, on.any(1)) and (b.me_slot < 0).any() and (b.me_slot >= 0).any()
    assert np.array_equal(b.route[rows, b.me_slot][b.me_slot >= 0], me[b.me_slot >= 0]) and not b.shortcut.any()
    assert b.visit_cells().shape == (48, 2, 2)

    b = batch("B3", 6, 3)
    dx, dy = manhattan(b.route[rows, b.x_slot] - b.walk[:, -1]), manhattan(b.route[rows, b.y_slot] - b.walk[:, -1])
    assert (dx != dy).all() and np.array_equal(b.answers[:, 0] - OFF["near"], (dy < dx).astype(int))
    assert (b.answers[:, 1] == -1).all() and np.array_equal(b.disp_y, b.route[rows, b.y_slot] - b.walk[:, -1])
    assert np.array_equal(b.shortcut, (dx < dy) == (b.x_slot > b.y_slot)) and 0 < b.shortcut.mean() < 1
    assert b.visit_cells().shape == (48, 3, 2)

    b = batch("B4", 6, 5)
    d = b.route[rows, b.x_slot] - b.route[rows, b.y_slot]
    assert (np.abs(d[:, 0]) != np.abs(d[:, 1])).all() and np.array_equal(b.disp, d)
    assert np.array_equal(b.answers[:, 0] - OFF["dirs"], direction_of(d)) and (b.me_slot == 7).all()
    assert np.array_equal(b.shortcut, np.abs(b.x_slot - b.y_slot) == 1) and 0 < b.shortcut.mean() < 1
    # with two objects B3 at "me" = END and B4 are always the shortcut
    assert batch("B3", 2, 0).shortcut.all() and batch("B4", 2, 0).shortcut.all()
    assert (batch("B1", 3, 0).me_slot == 4).all()                                      # no walk: "me" is END


def test_token_and_delays():
    assert TOKEN_DIM_SPACE == TOKEN_DIM + 3
    for i, rule in enumerate(SPACE_RULES):
        b = batch(rule, 3, 1)
        tok = b.token
        assert tok.shape == (b.T, b.B, TOKEN_DIM_SPACE)
        assert (tok[:b.n_study, :, PHASES.index("study")] == 1).all()
        assert (tok[b.t_query:, :, PHASES.index("query")] == 1).all()
        assert (tok[b.t_query:, :, TOKEN_DIM + i] == 1).all() and tok[:b.t_query, :, TOKEN_DIM:].sum() == 0
        assert tok[:, :, len(PHASES):TOKEN_DIM].sum() == 0                             # none of the six old rules
        assert tok.sum(axis=-1).max() == 2
    assert delays_of("B1", RP, SPP) == (0, 1, 2, 3) == delays_of("B3", RP, SPP) and delays_of("B4", RP, SPP) == RP.delays
    with pytest.raises(ValueError):
        batch("B3", 1)
    with pytest.raises(ValueError):
        make_space_batch("A1", 3, 0, 4, make_rng(0), V, RP)
    with pytest.raises(ValueError):
        SpaceParams(me_segments=())


def test_the_old_rules_are_untouched():
    # tasks.route draws the same episodes as before this module existed (same random stream, same token)
    a = make_route_batch("B2", 4, 5, 8, make_rng(3, 1), V, RP, "train", "test", E)
    assert a.token.shape[-1] == TOKEN_DIM == 14 and RULES == ("A1", "A2", "A3", "A5", "B0", "B2")
    assert a.route[0].tolist() == make_route_batch("B2", 4, 5, 8, make_rng(3, 1), V, RP, "train", "test", E).route[0].tolist()


def test_score():
    b = batch("B1", 3, 1, B=4)
    T, t0 = b.T, b.t_act
    cmd = np.full((T, 4), JUMP)
    pred = np.full((T, 4, 2), -1)
    cmd[t0 + 1, 0] = STAY                       # right on both heads
    pred[t0 + 1, 0] = b.answers[0]
    cmd[t0 + 1, 1] = STAY                       # dy wrong
    pred[t0 + 1, 1] = [b.answers[1, 0], b.answers[1, 1] + (1 if b.answers[1, 1] < OFF["end"] - 1 else -1)]
    cmd[t0, 2] = STAY                           # stopped at once without an answer; the right one comes too late
    cmd[t0 + 2, 2] = STAY
    pred[t0 + 2, 2] = b.answers[2]
    s = score(b, cmd, pred)                     # episode 3 never stops
    assert s["episode_correct"].tolist() == [True, False, False, False]
    assert s["answer_step"].tolist() == [t0 + 1, t0 + 1, t0, -1]
    assert s["head_correct"][1].tolist() == [True, False]
    b3 = batch("B3", 3, 1, B=2)
    cmd = np.full((b3.T, 2), STAY)
    pred = np.full((b3.T, 2, 2), -1)
    pred[b3.t_act, 0, 0] = b3.answers[0, 0]
    pred[b3.t_act, 1, 0] = OFF["near"] + (1 - (b3.answers[1, 0] - OFF["near"]))
    assert score(b3, cmd, pred)["episode_correct"].tolist() == [True, False]
    y = torch.zeros(3, n_answers(V, RP))
    y[0, OFF["dx"] + 2] = y[0, OFF["dy"] + 9] = y[1, OFF["dx"]] = 1.0
    assert answers_given(y, answer_blocks("B1", V, RP)).tolist() == [[OFF["dx"] + 2, OFF["dy"] + 9],
                                                                     [OFF["dx"], -1], [-1, -1]]


@pytest.mark.parametrize("rule", SPACE_RULES)
@pytest.mark.parametrize("region", ["train", "test"])
def test_controller_through_the_model(model, rule, region):
    H = lattice_h(model)
    delay = 3 if rule in ME_RULES else 5
    Em = model.cortex.E.numpy()
    b = make_space_batch(rule, 6, delay, 32, make_rng(1, 71, SPACE_RULES.index(rule)), model.cfg.n_items, RP, SPP,
                         region, "train", Em)
    orc = SpaceOracle(b, model)
    rec, sc = run_and_score(model, SpaceOraclePFC(model, orc), b, H)
    assert sc["episode_correct"].all()
    assert (sc["answer_step"] - b.t_act + 1 == ORACLE_STEPS[rule]).all() and (orc.done_q == ORACLE_STEPS[rule] - 1).all()
    # the r PFC reads at t_act, t_act + 1, ... is r at "me", X (, Y): exactly on those lattice points
    assert np.array_equal(visits_read(b, rec), b.visit_cells())
    assert max(rec.h_dev[b.t_act - 1 + i].max() for i in range(b.n_show + 1)) < 1e-9
    assert orc.visited.all() and (rec.cmd[b.t_act] == JUMP).all()
    rows = np.arange(b.B)
    assert np.array_equal(rec.cue[b.t_act], b.tokens[rows, b.x_slot])                  # the first jump cues X
    if rule != "B1":
        assert np.array_equal(rec.cue[b.t_act + 1], b.tokens[rows, b.y_slot])
    if rule in ME_RULES:                                                               # some stop sites are empty
        empty = b.me_slot < 0
        assert empty.any() and (rec.blank[b.t_act - 1][empty] > 0.5).all() and (rec.blank[b.t_act - 1][~empty] < 0.5).all()


class _Wrong:
    """A PFC that follows the controller but executes another command at one step (a move, or a jump to BEGIN)."""

    def __init__(self, inner, t_wrong, cmd, cue):
        self.inner, self.t_wrong, self.cmd, self.cue = inner, t_wrong, cmd, cue

    def __call__(self, st, inp):
        out = self.inner(st, inp)
        if inp.t != self.t_wrong:
            return out
        B, dt = out.cmd_logits.shape[0], out.cmd_logits.dtype
        return PFCOut(onehot_logits(torch.full((B,), self.cmd), N_COMMANDS, dtype=dt),
                      onehot_logits(torch.full((B,), self.cue), out.cue_logits.shape[-1], dtype=dt),
                      torch.zeros_like(out.y))

    def observe(self, t, out):
        self.inner.observe(t, out)


@pytest.mark.parametrize("rule", SPACE_RULES)
@pytest.mark.parametrize("wrong", [(0, 0), (1, 0), (0, JUMP), (1, JUMP)])
def test_controller_goes_on_after_a_wrong_command(model, rule, wrong):
    q, cmd = wrong
    Em = model.cortex.E.numpy()
    delay = 2 if rule in ME_RULES else 0
    b = make_space_batch(rule, 5, delay, 16, make_rng(2, 72, SPACE_RULES.index(rule)), model.cfg.n_items, RP, SPP,
                         "train", "train", Em)
    orc = SpaceOracle(b, model)
    pfc = _Wrong(SpaceOraclePFC(model, orc), b.t_act + q, cmd, special_tokens(model.cfg.n_items)["BEGIN"])
    rec, sc = run_and_score(model, pfc, b)
    # a move or a jump elsewhere costs one step: the jump by content is asked again and lands from anywhere
    assert sc["episode_correct"].all() and (sc["answer_step"] - b.t_act + 1 == ORACLE_STEPS[rule] + 1).all()


def test_shortcut_share_variant():
    from hpcpfc_lab.tasks.route_space import is_shortcut, shortcut_feasible

    route = np.array([[1, 2], [1, 3], [2, 3], [2, 2]])                     # the plan's example, "me" on (3, 1)
    assert is_shortcut("B3", route, np.array([3, 1]), 2, 1) and is_shortcut("B3", route, np.array([3, 1]), 1, 2)
    assert not is_shortcut("B3", route, np.array([0, 3]), 1, 2) and is_shortcut("B4", route, None, 1, 2)
    assert not shortcut_feasible("B4", 2, 0) and not shortcut_feasible("B3", 2, 0)
    assert shortcut_feasible("B3", 2, 1) and shortcut_feasible("B4", 3, 0)
    with pytest.raises(ValueError):
        SpaceParams(shortcut_share={"B1": 0.5})
    with pytest.raises(ValueError):
        SpaceParams(shortcut_share={"B3": 1.5})
    assert SpaceParams.from_dict({"shortcut_share": {"B3": 0.5, "B4": 0}}).shortcut_share == {"B3": 0.5, "B4": 0.0}

    def make(rule, L, delay, share, seed=5, B=200):
        sp = SpaceParams(shortcut_share=share)
        return make_space_batch(rule, L, delay, B, make_rng(seed, 73, L, delay), V, RP, sp, "train", "test", E)

    assert not make("B4", 6, 0, {"B4": 0.0}).shortcut.any() and make("B4", 6, 0, {"B4": 1.0}).shortcut.all()
    assert not make("B3", 6, 2, {"B3": 0.0}).shortcut.any() and make("B3", 6, 2, {"B3": 1.0}).shortcut.all()
    assert 0.4 < make("B3", 6, 2, {"B3": 0.5}, B=600).shortcut.mean() < 0.6           # balanced
    assert make("B3", 6, 2, {}, B=600).shortcut.mean() > 0.65                          # as drawn: mostly shortcuts
    b = make("B3", 4, 0, {"B3": 0.0})                                                  # still valid questions
    rows = np.arange(b.B)
    dx, dy = manhattan(b.route[rows, b.x_slot] - b.walk[:, -1]), manhattan(b.route[rows, b.y_slot] - b.walk[:, -1])
    assert (dx != dy).all() and np.array_equal(b.answers[:, 0] - OFF["near"], (dy < dx).astype(int))
    # where no other kind exists the episodes are drawn as without the variant, with the same random numbers
    for rule, delay in (("B4", 0), ("B3", 0)):
        a, c = make(rule, 2, delay, {rule: 0.0}), make(rule, 2, delay, {})
        assert a.shortcut.all() and np.array_equal(a.route, c.route) and np.array_equal(a.x_slot, c.x_slot)
    # the variant on one rule leaves the other rules' episodes as they are
    a, c = make("B4", 5, 5, {"B3": 0.5}), make("B4", 5, 5, {})
    assert np.array_equal(a.route, c.route) and np.array_equal(a.x_slot, c.x_slot) and np.array_equal(a.tokens, c.tokens)
