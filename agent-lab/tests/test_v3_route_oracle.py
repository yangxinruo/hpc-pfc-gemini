"""Scripted controllers of the route tasks through the complete step(), HPC alone, the PFC-alone lesion and recovery
(hpcpfc_lab.tasks.route_oracle, route_episode)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY, move_index
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.tasks.route import REPLAY_RULES, RULES, RouteParams, make_route_batch, oracle_steps, route_headings
from hpcpfc_lab.tasks.route_episode import run, run_and_score
from hpcpfc_lab.tasks.route_oracle import (ControllerParams, HPCAloneRoute, RouteOracle, RouteOraclePFC,
                                           RoutePerturbPFC, readouts)
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.v3_m1_check import prefix_read

RP = RouteParams()


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.3"), 0)


def batch(model, rule, L, delay=None, B=12, seed=0, region="train", items="test", **kw):
    delay = (2 if rule == "B0" else 5) if delay is None else delay
    return make_route_batch(rule, L, delay, B, make_rng(seed, 77, RULES.index(rule), L), model.cfg.n_items, RP, region,
                            items, model.cortex.E.numpy(), **kw)


def oracle_run(model, b):
    orc = RouteOracle(b, model)
    rec, sc = run_and_score(model, RouteOraclePFC(model, orc), b)
    return orc, rec, sc


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("L,region,items", [(2, "train", "train"), (7, "test", "test")])
def test_ceiling(model, rule, L, region, items):
    b = batch(model, rule, L, region=region, items=items)
    orc, rec, sc = oracle_run(model, b)
    assert sc["episode_correct"].all()
    assert (orc.done_q >= 0).all() and (orc.done_q + 1 <= oracle_steps(rule, L, RP, b.cols)).all()
    assert orc.n_off.sum() == 0 and orc.n_lost.sum() == 0 and not orc.stuck.any()


@pytest.mark.parametrize("rule,delay", [("A5", 0), ("A3", 20), ("B2", 0)])
def test_ceiling_longest_route_and_delays(model, rule, delay):
    b = batch(model, rule, 12, delay, B=8)
    orc, rec, sc = oracle_run(model, b)
    assert sc["episode_correct"].all() and (orc.done_q + 1 <= oracle_steps(rule, 12, RP, b.cols)).all()


@pytest.mark.parametrize("rule,delay", [("A1", 0), ("A2", 0), ("B0", 3), ("B2", 5)])
def test_study_leaves_the_route_headings(model, rule, delay):
    """Cells are allocated in route order; each holds the heading it was entered and left with. END has no departure
    heading whatever follows the study (a delay, the show step, B0's carried walk), and nothing is written later."""
    L = 5
    b = batch(model, rule, L, delay)
    _, rec, _ = oracle_run(model, b)
    mem = rec.final.mem
    v_in, v_out = route_headings(b.route)
    assert torch.equal(mem.V_in[:, :L + 2], torch.as_tensor(v_in)) and torch.equal(mem.V_out[:, :L + 2], torch.as_tensor(v_out))
    assert (mem.V_out[:, L + 1] == 0).all() and (mem.V_in[:, 0] == 0).all()
    assert mem.n_used.tolist() == [L + 2] * b.B
    stored = model.cortex.nearest(mem.K_x[:, :L + 2].reshape(-1, model.n_s)).reshape(b.B, -1).numpy()
    assert (stored == b.tokens).all()                         # the fixed embedding (item set "test")


def test_controller_gets_only_what_pfc_reads(model):
    b = batch(model, "A1", 3, B=2)
    st = model.init_state(b.start)
    assert set(vars(readouts(st))) == {"x_perc", "x_rec", "blank", "v_in", "v_out"}
    # label() works on a bare namespace of those five readouts: no MEC state, no CA3 code, no exit 1, no memory
    orc = RouteOracle(b, model)
    rd = SimpleNamespace(x_perc=st.x_perc, x_rec=st.x_rec, blank=st.blank, v_in=st.v_in, v_out=st.v_out)
    assert orc.label(b.t_query - 1, rd) is None
    lab = orc.label(b.t_act, rd)
    assert (lab.cmd == JUMP).all() and (lab.cue == b.tokens[:, 0]).all() and lab.cue_used.all()


def test_replay_answers_follow_the_jumps(model):
    b = batch(model, "A1", 4)
    orc, rec, sc = oracle_run(model, b)
    for i in range(b.B):
        jumps = np.flatnonzero(rec.cmd[b.t_act:, i] == JUMP) + b.t_act
        assert len(jumps) == b.L + 2                          # one jump per landmark: the first, then one per hop
        assert (rec.pred[jumps + 1, i] == b.answers[i]).all()
        assert (rec.cue[jumps, i] == b.tokens[i]).all()       # each jump is cued with the landmark it lands on
        assert (rec.pos[jumps, i] == RP.cells(b.route[i])).all()
        others = np.setdiff1d(np.arange(b.t_act, b.T), jumps + 1)
        assert (rec.pred[others, i] == -1).all()              # no answer on any other step
    hops = [q2 - q1 for r in orc.reports for (q1, _), (q2, _) in zip(r[:-1], r[1:])]
    assert set(hops) <= {6, 7}                                # read 3 cells ahead towards -x / -y, 2 towards +x / +y


def test_backward_replay_walks_the_route_in_reverse(model):
    b = batch(model, "A5", 4)
    _, rec, sc = oracle_run(model, b)
    assert sc["episode_correct"].all()
    for i in range(b.B):
        jumps = np.flatnonzero(rec.cmd[b.t_act:, i] == JUMP) + b.t_act
        assert (rec.pos[jumps, i] == RP.cells(b.route[i, ::-1])).all()


@pytest.mark.parametrize("rule", ["A2", "A3", "B0", "B2"])
def test_single_answers_are_given_on_the_stop(model, rule):
    b = batch(model, rule, 6)
    orc, rec, sc = oracle_run(model, b)
    assert sc["episode_correct"].all()
    for i in range(b.B):
        stop = sc["answer_step"][i]
        assert stop == b.t_act + orc.done_q[i]
        assert (rec.cmd[b.t_act:stop, i] != STAY).all() and (rec.cmd[stop:, i] == STAY).all()
        assert rec.pred[stop, i] == b.answers[i, 0]
    if rule == "B2":                                          # it stops on the first landmark towards d
        assert (rec.pos[-1] == b.slot_cells(b.answer_slot)).all() and b.far.any()
    if rule == "A3":
        assert (rec.pos[-1] == b.slot_cells(b.k)).all()
    if rule == "B0":
        assert (rec.pos[b.t_query - 1:] == b.me).all()


def test_shown_object_is_read_one_step_later(model):
    b = batch(model, "A2", 5)
    orc, rec, _ = oracle_run(model, b)
    assert (orc.x_item == b.tokens[np.arange(b.B), b.x_slot]).all()
    assert (rec.cmd[b.t_act] == JUMP).all() and (rec.cue[b.t_act] == orc.x_item).all()
    assert (rec.pos[b.t_query] == b.me).all()                 # the show step is held: the pointer stays on END


def test_lost_rule_from_the_readouts(model):
    """lost_after blank steps in a row while following a route: jump back to the landmark just left."""
    b = batch(model, "A1", 3, B=2)
    cp = ControllerParams(lost_after=4)
    orc = RouteOracle(b, model, cp)
    E = model.cortex.E
    B = b.B
    zero2, one = torch.zeros(B, 2, dtype=E.dtype), torch.ones(B, dtype=E.dtype)

    def rd(item=None, v_out=(0.0, 0.0)):
        x = torch.zeros(B, model.n_s, dtype=E.dtype) if item is None else E[torch.as_tensor(item)]
        return SimpleNamespace(x_perc=torch.zeros(B, model.n_s, dtype=E.dtype), x_rec=x,
                               blank=one if item is None else 0 * one, v_in=zero2,
                               v_out=torch.as_tensor([v_out] * B, dtype=E.dtype))

    def do(lab):                                              # execute the label as it is
        orc.observe(t, SimpleNamespace(cmd=onehot_logits(torch.as_tensor(lab.cmd), N_COMMANDS),
                                       cue=onehot_logits(torch.as_tensor(lab.cue), model.cortex.n_vocab)))

    t = b.t_act
    lab = orc.label(t, rd())
    assert (lab.cmd == JUMP).all() and (lab.cue == b.tokens[:, 0]).all()
    do(lab)
    t += 1
    lab = orc.label(t, rd(b.tokens[:, 0], (0.0, 1.0)))        # on BEGIN, heading +y: report it and walk
    assert (lab.cmd == move_index((0, 1))).all() and (lab.answer == b.tokens[:, 0]).all()
    do(lab)
    for k in range(cp.lost_after - 1):
        t += 1
        lab = orc.label(t, rd())
        assert (lab.cmd == move_index((0, 1))).all() and (lab.answer == -1).all()
        do(lab)
    t += 1
    lab = orc.label(t, rd())
    assert (lab.cmd == JUMP).all() and (lab.cue == b.tokens[:, 0]).all() and (orc.n_lost == 1).all()
    do(lab)
    t += 1
    lab = orc.label(t, rd(b.tokens[:, 0], (0.0, 1.0)))        # back on BEGIN: reported again, walk again
    assert (lab.cmd == move_index((0, 1))).all() and (lab.answer == b.tokens[:, 0]).all() and (orc.count == 0).all()
    do(lab)
    t += 1
    lab = orc.label(t, rd(b.tokens[:, 1]))                    # the next landmark comes into reach: jump to it
    assert (lab.cmd == JUMP).all() and (lab.cue == b.tokens[:, 1]).all()


class Forced:
    """The scripted controller, except at step q after t_act, where cmd / cue are forced."""

    def __init__(self, model, orc, q, cmd, cue):
        self.inner, self.orc, self.q, self.cmd, self.cue = RouteOraclePFC(model, orc), orc, q, cmd, cue

    def __call__(self, st, inp):
        out = self.inner(st, inp)
        if inp.t - self.orc.batch.t_act != self.q:
            return out
        B, dt = st.x_rec.shape[0], st.x_rec.dtype
        return PFCOut(onehot_logits(torch.full((B,), self.cmd), N_COMMANDS, dtype=dt),
                      onehot_logits(torch.as_tensor(self.cue), out.cue_logits.shape[-1], dtype=dt), out.y)

    def observe(self, t, out):
        self.orc.observe(t, out)


@pytest.mark.parametrize("rule,q,cmd,slot", [
    ("A1", 4, 2, None),        # replay: one step sideways (+y) in the middle of a walk
    ("A1", 9, JUMP, -1),       # replay: a jump to END in the middle
    ("A1", 0, 0, None),        # +x instead of the first jump
    ("A5", 3, 1, None),        # backward replay: a step -x
    ("A3", 0, 3, None),        # -y instead of the jump to BEGIN
    ("A3", 10, JUMP, 0),       # a jump back to BEGIN while counting
    ("A2", 0, JUMP, 0),        # a jump to BEGIN instead of X
    ("A2", 3, 3, None),        # a step -y on the way
    ("B2", 2, JUMP, -1),       # a jump to END on the way
    ("B2", 1, STAY, None),     # see below: a stop is the answer
])
def test_recovery_cases(model, rule, q, cmd, slot):
    b = batch(model, rule, 6, B=16, extra_slack=30)
    cue = np.zeros(b.B, dtype=np.int64) if slot is None else b.tokens[:, slot]
    orc = RouteOracle(b, model)
    rec, sc = run_and_score(model, Forced(model, orc, q, cmd, cue), b)
    if cmd == STAY:            # a stop before the answer is known is a wrong answer by the scoring rule
        assert not sc["episode_correct"].any()
        return
    assert (orc.done_q >= 0).all() and not orc.stuck.any()
    assert (rec.cmd[b.t_act + q] == cmd).all()                # the forced command was executed
    if rule in REPLAY_RULES:
        assert sc["lenient_correct"].all()
        if q > 0:              # the jump back repeats a report: wrong under the spec's scoring
            changed = orc.n_off > 0
            assert changed.any() and not sc["episode_correct"][changed].any()
    else:
        assert sc["episode_correct"].all()


def test_perturbation_wrapper_never_stops_and_always_differs(model):
    b = batch(model, "A3", 6, B=40, extra_slack=30)
    ref = RouteOracle(b, model)
    ref_rec = run(model, RouteOraclePFC(model, ref), b)
    rng = np.random.default_rng(0)
    q_star = rng.integers(0, np.maximum(ref.done_q, 1))
    orc = RouteOracle(b, model)
    pert = RoutePerturbPFC(RouteOraclePFC(model, orc), b, q_star, rng)
    rec, sc = run_and_score(model, pert, b)
    rows = np.arange(b.B)
    assert (pert.new_cmd != STAY).all() and (pert.new_cmd >= 0).all()
    assert (rec.cmd[b.t_act + q_star, rows] == pert.new_cmd).all()
    assert (ref_rec.cmd[b.t_act + q_star, rows] != pert.new_cmd).all()
    assert sc["episode_correct"].all()
    assert set(np.unique(pert.new_cmd)) >= {JUMP} and len(np.unique(pert.new_cmd)) > 2


def test_hpc_alone(model):
    b = batch(model, "B0", 6, B=40)
    assert run_and_score(model, HPCAloneRoute(model, b, "here"), b)[1]["episode_correct"].all()
    assert (b.answer_slot >= 0).any() and (b.answer_slot < 0).any()           # stored and empty stop sites
    assert not run_and_score(model, HPCAloneRoute(model, b, "begin_plus_x"), b)[1]["episode_correct"].any()
    for rule in ("A1", "A5", "A3"):
        b = batch(model, rule, 6)
        for variant in ("here", "begin_plus_x"):
            assert not run_and_score(model, HPCAloneRoute(model, b, variant), b)[1]["episode_correct"].any()
    b = batch(model, "A2", 6, B=40)                           # "here" answers END: right only when X is the last
    rec, sc = run_and_score(model, HPCAloneRoute(model, b, "here"), b)
    assert (sc["episode_correct"] == (b.x_slot == b.L)).all()
    assert (rec.pos[b.t_query:] == b.me).all()
    rec, _ = run_and_score(model, HPCAloneRoute(model, b, "begin_plus_x"), b)
    assert (rec.pos[b.t_act] == RP.cells(b.route[:, 0])).all()                # the jump to BEGIN
    with pytest.raises(ValueError):
        HPCAloneRoute(model, b, "follow")


@pytest.mark.parametrize("delay", [0, 20])
def test_begin_plus_x_reads_the_route_until_it_turns(model, delay):
    """The +x driver reads BEGIN and then the landmarks of the leading +x segments, whatever the delay was (the
    answer at t_act itself, read on END before the jump, is not part of what it reads along its walk)."""
    b = batch(model, "A1", 5, delay, B=60)
    rec, _ = run_and_score(model, HPCAloneRoute(model, b, "begin_plus_x"), b)
    got = prefix_read(b, rec.pred)
    steps = np.diff(b.route, axis=1)
    plus_x = (steps == [1, 0]).all(axis=-1)
    lead = np.where(plus_x.all(axis=1), b.L + 1, np.argmin(plus_x, axis=1))        # leading segments along +x
    assert (got >= 1 + lead).all() and (got >= 1).all()       # at least BEGIN and those; it may meet more by chance
    assert got.mean() < 3


def test_pfc_alone_lesion(model):
    lesioned = build_model(model.cfg.replace(lesion="pfc_alone"), 0)
    b = batch(lesioned, "A2", 5)
    seen = []

    class Recorder(RouteOraclePFC):
        def __call__(self, st, inp):
            seen.append((inp.t, [float(v.abs().sum()) for v in (st.x_rec, st.r, st.n, st.blank, st.v_in, st.v_out)],
                         float(st.x_perc.abs().sum())))
            return super().__call__(st, inp)

    orc = RouteOracle(b, lesioned)
    rec, sc = run_and_score(lesioned, Recorder(lesioned, orc), b)
    for t, hpc, perc in seen:
        if t >= b.t_query:
            assert hpc == [0.0] * 6                           # nothing from HPC in the query phase
        elif t > 1:
            assert hpc[1] > 0
        if t == b.t_act:
            assert perc > 0                                   # x_perc is not lesioned: X is still read
    assert (orc.x_item == b.tokens[np.arange(b.B), b.x_slot]).all()
    assert (rec.pos[b.t_query:] == rec.pos[b.t_query - 1]).all()              # commands do not move MEC
    assert not sc["episode_correct"].any()
    assert oracle_run(model, b)[2]["episode_correct"].all()   # the same episodes without the lesion


def test_oracle_needs_the_v33_memory():
    m = build_model(preset_config("v3.2"), 0)
    b = make_route_batch("A1", 2, 0, 2, make_rng(0), m.cfg.n_items, RP, "train", "test")
    with pytest.raises(ValueError):
        RouteOracle(b, m)
