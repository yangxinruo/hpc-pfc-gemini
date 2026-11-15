"""v3-M2's gradient diagnostic (tasks/route_grad.py): the controller's walk variant align = "none", query_step
against step(), the compact memory, the scripted reader, Delta and d on small batches, the summaries and criteria.
The full checks on three seeds: scripts/v3_m2_grad_check.py."""

import dataclasses

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY
from hpcpfc_lab.tasks import route_grad as rg
from hpcpfc_lab.tasks.route import RouteParams, none_index
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOracle, RouteOraclePFC
from hpcpfc_lab.tasks.seq import make_rng

RP, CP = RouteParams(), ControllerParams()
GP = rg.GradParams(probes=(rg.Probe("A2", 3),), batch=4, betas_x=(None, 4.0), betas_h=(None, 8.0))


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.3"), 0)


def _base(model, rule, align, L=3, key=0):
    batch = rg.probe_batch(model, RP, GP, rg.Probe(rule, L), make_rng(0, 7, key))
    return rg.own_run(model, batch, rg.controller_for(CP, GP, align), GP)


def test_parameters():
    assert CP.align == "jump"
    with pytest.raises(ValueError):
        ControllerParams(align="walk")
    with pytest.raises(ValueError):
        rg.GradParams(probes=(rg.Probe("B0", 2),))
    assert rg.controller_for(CP, GP, "jump") == CP
    none = rg.controller_for(CP, GP, "none")
    assert (none.align, none.lost_after) == ("none", GP.none_lost_after)
    assert [rg.variant_key(v) for v in GP.variants] == ["exact", "bx4", "bh8", "bx4_bh8"]


def test_config_file_spells_out_the_defaults():
    cfg, rp, cp, gp, seeds, raw = rg.load_config("configs/v3/m2_grad.json")
    assert cfg == preset_config("v3.3") and rp == RP and cp == CP and gp == rg.GradParams() and seeds == [0, 1, 2]
    assert set(raw["check"]["rules"]) == {p.rule for p in gp.probes}


@pytest.mark.parametrize("rule", ["A1", "A3", "A5", "B2"])
def test_unaligned_controller_is_right_without_aligning_jumps(model, rule):
    base = _base(model, rule, "none")
    assert base.valid.all() and (base.n_lost == 0).all()
    assert (base.n_jumps == 1).all()                              # only the first jump
    assert (base.n_reader_right == base.n_events).all()
    aligned = _base(model, rule, "jump")
    assert aligned.valid.all() and (aligned.n_jumps > 1).all()
    assert (aligned.n_reader_right == aligned.n_events).all()


def test_aligned_events_are_the_scored_answers(model):
    for rule in ("A1", "A2"):
        batch = rg.probe_batch(model, RP, GP, rg.Probe(rule, 3), make_rng(0, 7, 0))
        rec, sc = run_and_score(model, RouteOraclePFC(model, RouteOracle(batch, model, CP)), batch)
        base = _base(model, rule, "jump")
        assert sc["episode_correct"].all() and base.valid.all()
        # the event states are read by the answers that score() takes
        assert np.array_equal(base.last_event + batch.t_act, sc["answer_step"])
        assert (base.n_events == batch.n_ans).all()


@pytest.mark.parametrize("rule,align", [("A2", "jump"), ("A1", "none")])
def test_query_step_equals_step_and_compact_memory(model, rule, align):
    batch = rg.probe_batch(model, RP, GP, rg.Probe(rule, 3), make_rng(0, 7, 1))
    res = rg.check_step_equality(model, batch, rg.controller_for(CP, GP, align))
    assert res["bit_identical"] and res["steps"] > 5
    assert res["compact_max_abs_diff"] < 1e-12


def test_compact_tile_take(model):
    base = _base(model, "A2", "jump")
    st = base.st0
    assert st.mem.n_a == 5 and bool(st.mem.used.all())             # L + 2 cells of N_a = 512
    t = rg.tile(st, 3)
    assert t.g.shape[0] == 12 and torch.equal(t.g[3:6], st.g[1:2].expand(3, -1))
    assert torch.equal(t.mem.K_x[4], st.mem.K_x[1])
    k = rg.take(st, torch.tensor([2, 0]))
    assert torch.equal(k.h, st.h[[2, 0]]) and torch.equal(k.mem.V_g, st.mem.V_g[[2, 0]])


def test_reader_logits(model):
    n = model.cfg.n_items
    none = none_index(n)
    E = model.cortex.E
    x = torch.stack([E[3], torch.zeros_like(E[3])])
    blank = torch.tensor([0.0, 1.0], dtype=E.dtype)
    y = rg.reader_logits(model, x, blank, None, 10.0, none)
    assert y.shape == (2, n + 3)
    assert y[0].argmax() == 3 and y[1].argmax() == none
    assert torch.allclose(y[:, none], 10.0 * blank) and torch.isclose(y[0, 3], torch.tensor(10.0, dtype=E.dtype))
    E_ep = E.unsqueeze(0).expand(2, -1, -1)
    ys = rg.reader_logits(model, torch.stack([x, x]), torch.stack([blank, blank]), E_ep, 10.0, none)
    assert ys.shape == (2, 2, n + 3) and torch.allclose(ys[1], y)


def test_trajectories(model):
    base = _base(model, "A1", "jump")
    own = rg.make_trajectory(base, "own")
    assert np.array_equal(own.cmd, base.cmd) and (own.q_star == -1).all()
    rng = make_rng(0, 7, 2)
    wc = rg.make_trajectory(base, "wrong_cmd", rng)
    diff = wc.cmd != base.cmd
    assert (diff.sum(axis=0) == 1).all() and np.array_equal(diff.argmax(axis=0), wc.q_star)
    assert (wc.q_star < base.last_event).all()
    wq = rg.make_trajectory(base, "wrong_cue", rng)
    assert np.array_equal(wq.cmd, base.cmd)
    b = np.arange(base.B)
    assert (base.cmd[wq.q_star, b] == JUMP).all() and (wq.cue[wq.q_star, b] != base.cue[wq.q_star, b]).all()
    assert all(wq.cue[wq.q_star[i], i] in base.batch.tokens[i] for i in b)
    assert not np.shares_memory(wc.cmd, base.cmd) and base.cmd[0, 0] == JUMP


def test_next_event_gap(model):
    base = _base(model, "A2", "jump")
    gap = rg.next_event_gap(base)
    for b in range(base.B):
        last = base.last_event[b]
        assert list(gap[:last, b]) == list(range(last, 0, -1))     # one event, at the end
        assert (gap[last:, b] == 0).all()


@pytest.mark.parametrize("align", ["jump", "none"])
def test_delta_and_d_checks(model, align):
    base = _base(model, "A2", align)
    rng = make_rng(0, 7, 3)
    for name in rg.TRAJECTORIES:
        res = rg.check_trajectory(model, base, rg.make_trajectory(base, name, rng), GP, n_fd_steps=3)
        assert res["forward_invariant"] and res["bwd_at_forward_gain_max_abs_diff"] <= 1e-12
        for kind in rg.KINDS:
            assert res[f"delta_at_executed_{kind}"] <= 1e-10
            assert res[f"fd_abs_err_{kind}"] <= 1e-6 * max(1.0, res[f"max_abs_d_{kind}"])


def test_aligned_walk_has_no_effect_and_no_gradient(model):
    res = rg.run_probe(model, RP, CP, GP, rg.Probe("A2", 3), "jump", 0, log=lambda m: None)
    A = res["arrays"]
    walk = A["active"] & (A["cmd"] < STAY)
    assert walk.any()
    assert np.abs(A["own/delta_cmd"][walk]).max() < 1e-8          # the aligning jump lands on the landmark anyway
    assert np.abs(A["own/d_cmd/exact"][walk]).max() < GP.d_floor
    jump = A["active"] & (A["cmd"] == JUMP)
    assert np.abs(A["own/delta_cmd"][jump]).max() > 1.0           # the jump itself matters
    assert np.abs(A["own/d_cmd/exact"][jump]).max() < GP.d_floor  # but the gradient is 0 on the landmark
    assert np.abs(A["own/delta_cue"][jump]).max() > 1.0 and np.abs(A["own/d_cue/exact"]).max() < GP.d_floor
    rows = rg.summarize(A, GP, res["info"])
    pick = {(r["trajectory"], r["kind"], r["step_kind"], r["variant"]): r for r in rows}
    assert pick[("own", "cmd", "walk", "exact")]["matters"] == 0.0
    assert pick[("own", "cue", "jump", "exact")]["d_zero"] == 1.0 and pick[("own", "cue", "jump", "exact")]["sign"] == 0.0


def test_unaligned_walk_gets_a_gradient(model):
    res = rg.run_probe(model, RP, CP, GP, rg.Probe("A2", 3), "none", 0, log=lambda m: None)
    rows = rg.summarize(res["arrays"], GP, res["info"])
    own = next(r for r in rows if (r["trajectory"], r["kind"], r["step_kind"], r["variant"]) ==
               ("own", "cmd", "walk", "exact"))
    assert own["matters"] == 1.0 and own["label_best"] == 1.0
    assert own["sign"] > 0.8 and own["pick"] > own["chance"] and own["d_zero"] == 0.0
    gaps = rg.by_gap(res["arrays"], GP, res["info"])
    assert [g["gap"] for g in gaps][0] == 1 and all(g["matters"] == 1.0 for g in gaps)
    wrong = next(r for r in rows if (r["trajectory"], r["step_kind"], r["variant"]) == ("wrong_cmd", "all", "exact"))
    assert wrong["n_candidates"] == GP.batch and 0.0 <= wrong["fix"] <= 1.0


def test_pool_and_criteria():
    base = {"align": "none", "trajectory": "own", "kind": "cmd", "step_kind": "walk", "variant": "exact"}
    rows = [{**base, "n_candidates": 10, "n_rows": 10, "n_alts": 40, "pick": 1.0, "sign": 0.9, "ratio": 0.5},
            {**base, "n_candidates": 30, "n_rows": 10, "n_alts": 10, "pick": 0.5, "sign": 0.4, "ratio": 1.5},
            {**base, "n_candidates": 5}]
    got = rg.pool(rows)[("none", "own", "cmd", "walk", "exact")]
    assert got["matters"] == pytest.approx(20 / 45) and got["pick"] == pytest.approx(0.75)
    assert got["sign"] == pytest.approx(0.8) and got["ratio"] == pytest.approx(1.0) and got["fix"] is None
    gp = dataclasses.replace(GP, aligns=("none",))
    verdict = rg.criteria(rg.pool(rows), gp)
    assert verdict["none: walk commands, own run, sign >= 0.8"] is True
    assert verdict["none: walk commands, own run, pick >= 0.8"] is False
    assert verdict["none: cues, wrong cue, fix >= 0.8"] is False      # no such row: fails
    assert len(verdict) == 8


def test_floor():
    d = np.array([1e-9, -1e-7, 0.0, 3e-12], dtype=np.float32)
    assert np.array_equal(rg._floored(d, GP) != 0, [False, True, False, False])
    assert N_COMMANDS == 6
