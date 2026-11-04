"""Mixed batches (M2): merging keeps each group's episodes, padding is idle and unscored, and the oracle run through
the mixed pipeline equals the per-group M1 run; DAgger labels, loss masks and a few training steps."""

import dataclasses

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.tasks.episode import run, score as m1_score
from hpcpfc_lab.tasks.mixed import merge, sample_mixed
from hpcpfc_lab.tasks.oracle import OraclePFC, SeqOracle
from hpcpfc_lab.tasks.rollout import MixedOraclePFC, episode_losses, losses, rollout, score
from hpcpfc_lab.tasks.seq import RULES, SeqParams, answer_mask, make_batch, make_rng
from hpcpfc_lab.tasks.train import TrainParams, make_optimizer, make_pfc, train_step, trainable

GROUPS = [("A1", 2, 0, None), ("A3", 4, 5, None), ("A4", 3, 0, "scan"), ("A5", 2, 20, None), ("A2", 6, 0, None),
          ("A4", 5, 5, "compare")]


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(), seed=0)


def _groups(B=6, key=7):
    return [make_batch(rule, L, D, B, make_rng(1, key, i), 100, 60, (0, 30), (0, 80))
            for i, (rule, L, D, _) in enumerate(GROUPS)]


def test_merge_keeps_groups_and_pads_idle():
    gs = _groups()
    mb = merge(gs, [s for *_, s in GROUPS])
    assert mb.B == sum(g.B for g in gs) and mb.T == max(g.T for g in gs)
    for g, sl in zip(gs, mb.slices):
        for name in ("obs", "move", "write", "target"):
            assert np.array_equal(getattr(mb, name)[:g.T, sl], getattr(g, name)), name
        assert (mb.obs[g.T:, sl] == -1).all() and (mb.move[g.T:, sl] == STAY).all()
        assert not mb.write[g.T:, sl].any() and (mb.target[g.T:, sl] == -1).all()
        assert mb.valid[:g.T, sl].all() and not mb.valid[g.T:, sl].any()
        assert mb.query[g.t_query:g.T, sl].all() and not mb.query[:g.t_query, sl].any()
        assert not mb.query[g.T:, sl].any() and (mb.token[g.T:, sl] == 0).all()
        assert (mb.legal[sl] == answer_mask(g.rule, 100)).all()
        assert (mb.aux[sl] == (g.rule != "A4")).all()


def test_sample_mixed_groups_by_combination():
    combos = [(r, L, D) for r in RULES for L in (2, 3) for D in (0, 5)]
    mb = sample_mixed(np.random.default_rng(0), combos, 64, 100, 60, SeqParams())
    assert mb.B == 64
    keys = [(g.rule, g.L, g.D) for g in mb.groups]
    assert len(keys) == len(set(keys)) and set(keys) <= set(combos)


def test_oracle_through_mixed_pipeline_equals_per_group_run(model):
    gs = _groups(B=8)
    mb = merge(gs, [s for *_, s in GROUPS])
    pfc = MixedOraclePFC(model, mb)
    with torch.no_grad():
        ro = rollout(model, pfc, mb, labels=False)
    correct = score(ro, mb)["episode_correct"]
    for (rule, L, D, strat), g, sl, orc in zip(GROUPS, gs, mb.slices, pfc.go.oracles):
        ref = SeqOracle(g, model, strat or "compare")
        rec = run(model, OraclePFC(model, ref), g)
        assert np.array_equal(m1_score(g, rec)["episode_correct"], correct[sl]), (rule, L, D)
        assert np.array_equal(ref.done_q, orc.done_q)
        assert np.array_equal(rec.pred, ro.pred[:g.T, sl])
        assert np.array_equal(rec.pos, ro.pos[:g.T, sl])


def test_dagger_labels_and_imitation(model):
    gs = _groups(B=4)
    mb = merge(gs, [s for *_, s in GROUPS])
    with torch.no_grad():
        ro = rollout(model, MixedOraclePFC(model, mb, scale=30.0), mb, labels=True)
        L = losses(ro, mb, 1.0, 0.0)
    assert float(L["cmd"]) < 1e-6 and float(L["cue"]) < 1e-6
    # A1's first query step: cue BEGIN + jump, labelled from the state before the step
    a1 = mb.slices[0]
    tq = gs[0].t_query
    assert (ro.lab_cmd[tq, a1] == JUMP).all() and (ro.lab_cue[tq, a1] == special_tokens(100)["BEGIN"]).all()
    assert ro.lab_cue_used[tq, a1].all()
    assert (ro.cmd == ro.lab_cmd)[mb.query & mb.valid].all()


def test_padding_and_unscored_steps_do_not_enter_the_loss(model):
    gs = _groups(B=3)
    mb = merge(gs, [s for *_, s in GROUPS])
    pfc = make_pfc(model, 0)
    with torch.no_grad():
        ro = rollout(model, pfc, mb, labels=True)
    # the logits as leaves: their gradient shows which steps each loss term reads
    ro = dataclasses.replace(ro, **{k: getattr(ro, k).clone().requires_grad_() for k in ("cmd_logits", "cue_logits", "y")})
    losses(ro, mb, 1.0, 0.0)["total"].backward()
    scored = (mb.target >= 0) & mb.valid
    q = mb.query & mb.valid & mb.aux[None, :]
    assert (ro.y.grad.abs().sum(-1).numpy()[~scored] == 0).all()
    assert (ro.y.grad.abs().sum(-1).numpy()[scored] > 0).all()
    assert (ro.cmd_logits.grad.abs().sum(-1).numpy()[~q] == 0).all()
    assert (ro.cue_logits.grad.abs().sum(-1).numpy()[~(q & ro.lab_cue_used)] == 0).all()
    per = episode_losses(ro, mb)
    a4 = ~mb.aux
    assert not per["cmd"][1][a4].any() and not per["cue"][1][a4].any()     # A4: answer only


def test_every_trained_parameter_gets_a_gradient(model):
    gs = _groups(B=4)
    mb = merge(gs, [s for *_, s in GROUPS])
    pfc = make_pfc(model, 0)
    ro = rollout(model, pfc, mb, labels=True)
    losses(ro, mb, 1.0, 1e-4)["total"].backward()
    for name, p in trainable(model, pfc):
        assert p.grad is not None and float(p.grad.norm()) > 0 and torch.isfinite(p.grad).all(), name
        p.grad = None
    assert all(not b.requires_grad for b in model.buffers())


def test_a_few_steps_on_a_fixed_batch_reduce_the_loss():
    m = build_model(ModelConfig(), seed=0)
    pfc = make_pfc(m, 0)
    b = make_batch("A1", 2, 0, 8, make_rng(0, 5), 100, 60, (0, 30), (0, 80))
    mb = merge([b])
    tp = TrainParams(batch=8, lr=3e-3)
    opt = make_optimizer(m, pfc, tp)
    hist = [train_step(m, pfc, opt, mb, tp)["total"] for _ in range(40)]
    assert np.mean(hist[-5:]) < 0.5 * np.mean(hist[:5])
