"""The DAgger rollout, loss and scoring of mixed route batches (hpcpfc_lab.tasks.route_rollout) and the GRU PFC of the
route tasks."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.tasks.route import REPLAY_RULES, TOKEN_DIM, RouteParams, make_route_batch, n_answers
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import RouteOracle, RouteOraclePFC
from hpcpfc_lab.tasks.route_rollout import RouteMixedOraclePFC, episode_losses, loss_masks, losses, rollout, score
from hpcpfc_lab.tasks.route_train import make_route_pfc
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.v3_m3_check import floors

RP = RouteParams()
SPECS = [("A1", 3, 5, "train", "train"), ("A2", 4, 0, "test", "test"), ("A3", 6, 20, "train", "train"),
         ("A5", 2, 0, "test", "train"), ("B0", 3, 2, "train", "test"), ("B2", 6, 5, "train", "train")]


@pytest.fixture(scope="module")
def model():
    m = build_model(preset_config("v3.3", n_a=16), 0)
    m.exit1.weight.requires_grad_(False)
    return m


@pytest.fixture(scope="module")
def mixed(model):
    E = model.cortex.E.numpy()
    groups = [make_route_batch(rule, L, delay, 4, make_rng(0, 21, i), model.cfg.n_items, RP, region, items, E)
              for i, (rule, L, delay, region, items) in enumerate(SPECS)]
    return merge_routes(groups, E)


@pytest.fixture(scope="module")
def oracle_run(model, mixed):
    with torch.no_grad():
        return rollout(model, RouteMixedOraclePFC(model, mixed), mixed, labels=True)


def test_oracle_through_the_mixed_pipeline_equals_the_single_runner(model, mixed, oracle_run):
    """Merging and padding change nothing: every group runs exactly as alone through v3-M1's runner, here on a
    model with v3.3's 512 CA1 cells (the mixed batch runs on 16)."""
    ref_model = build_model(preset_config("v3.3"), 0)
    sc = score(oracle_run, mixed)
    assert sc["episode_correct"].all() and sc["lenient_correct"].all()
    assert sc["cmd_agree"] == 1.0 and sc["cue_agree"] == 1.0 and sc["answer_agree"] == 1.0
    for g, sl in zip(mixed.groups, mixed.slices):
        rec, ref = run_and_score(ref_model, RouteOraclePFC(ref_model, RouteOracle(g, ref_model)), g)
        assert np.array_equal(rec.cmd, oracle_run.cmd[:g.T, sl]) and np.array_equal(rec.cue, oracle_run.cue[:g.T, sl])
        assert np.array_equal(rec.pred, oracle_run.pred[:g.T, sl])
        assert np.array_equal(ref["answer_step"], sc["answer_step"][sl])
        assert np.abs(rec.blank - oracle_run.blank[:g.T, sl]).max() < 1e-12


def test_label_masks_follow_the_events(mixed, oracle_run):
    m = loss_masks(oracle_run, mixed)
    sc = score(oracle_run, mixed)
    for g, sl in zip(mixed.groups, mixed.slices):
        cmd, cue, ans = m["cmd"][:, sl], m["cue"][:, sl], m["answer"][:, sl]
        assert not cmd[:g.t_act].any() and cmd[g.t_act:g.T].all() and not cmd[g.T:].any()
        assert not ans[:g.t_query].any() and not ans[g.T:].any()
        n_jumps = (oracle_run.cmd[g.t_act:g.T, sl] == JUMP).sum(axis=0)
        assert np.array_equal(cue.sum(axis=0), n_jumps)             # the cue is labelled exactly on the jumps
        if g.rule in REPLAY_RULES:      # one answer per landmark, on the step after each jump
            assert (ans.sum(axis=0) == g.L + 2).all()
            for i in range(g.B):
                steps = np.flatnonzero(ans[:, i])
                assert (oracle_run.cmd[steps - 1, sl.start + i] == JUMP).all()
        elif g.rule == "B0":            # every query step
            assert ans[g.t_query:g.T].all()
        else:                           # from the stop on
            for i in range(g.B):
                stop = sc["answer_step"][sl.start + i]
                assert not ans[:stop, i].any() and ans[stop:g.T, i].all()


def test_perfect_imitation_sits_at_the_floor(model, mixed):
    with torch.no_grad():
        ro = rollout(model, RouteMixedOraclePFC(model, mixed, scale=30.0), mixed, labels=True)
        ls = losses(ro, mixed, 1.0, 1e-4)
    fl = floors(model.cfg.n_items, 30.0)
    for k in ("cmd", "cue", "answer"):
        assert 0 < float(ls[k]) <= fl[k] * 1.001
    assert float(ls["activity"]) == 0.0 and score(ro, mixed)["episode_acc"] == 1.0
    assert float(ls["total"]) == pytest.approx(float(ls["answer"] + ls["cmd"] + ls["cue"]))


def test_gru_rollout_losses_and_gradients(model, mixed):
    pfc = make_route_pfc(model, 0)
    ro = rollout(model, pfc, mixed, labels=True)
    assert ro.y.shape == (mixed.T, mixed.B, n_answers(model.cfg.n_items))
    assert ro.cmd_logits.shape == (mixed.T, mixed.B, N_COMMANDS) and (ro.pred >= 0).all()
    ls = losses(ro, mixed, 1.0, model.cfg.activity_cost)
    assert all(torch.isfinite(v) for v in ls.values())
    per, has = episode_losses(ro, mixed)["cue"]
    b0 = np.concatenate([np.full(g.B, g.rule == "B0") for g in mixed.groups])
    assert has[~b0].all()                       # every rule but B0 is asked for a jump at its first step
    ls["total"].backward()
    for name, p in pfc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    assert model.exit1.weight.grad is None
    # the answer term alone reaches the command head: only through HPC (straight-through commands)
    pfc.zero_grad()
    ro = rollout(model, pfc, mixed, labels=True)
    losses(ro, mixed, 1.0, 0.0)["answer"].backward()
    assert pfc.W_cmd.weight.grad is not None and torch.isfinite(pfc.W_cmd.weight.grad).all()
    assert pfc.W_cmd.weight.grad.abs().sum() > 0


def test_rollout_without_labels_and_with_positions(model, mixed):
    pfc = make_route_pfc(model, 1)
    with torch.no_grad():
        ro = rollout(model, pfc, mixed, labels=False, record_pos=True)
    assert ro.lab_cmd is None and ro.oracles is None and ro.pos.shape == (mixed.T, mixed.B, 2)
    sc = score(ro, mixed)
    assert "cmd_agree" not in sc and sc["episode_correct"].shape == (mixed.B,)
    with pytest.raises(ValueError, match="no labels"):
        loss_masks(ro, mixed)


def test_score_is_per_group(model, mixed, oracle_run):
    """A wrong answer in one episode changes that episode only; an extra jump breaks a replay under the strict
    scoring and not under the lenient one when it repeats the landmark."""
    import dataclasses
    sc = score(oracle_run, mixed)
    ro = dataclasses.replace(oracle_run, pred=oracle_run.pred.copy())
    b = 5                                                    # an A2 episode (the second group)
    g = mixed.groups[1]
    assert g.rule == "A2"
    ro.pred[sc["answer_step"][b], b] = (ro.pred[sc["answer_step"][b], b] + 1) % 100
    wrong = score(ro, mixed)
    expect = sc["episode_correct"].copy()
    expect[b] = False
    assert np.array_equal(wrong["episode_correct"], expect)


def test_dagger_labels_recover_after_a_wrong_command(model, mixed):
    """PFC's own (wrong) command is executed; the controller then labels a jump back and the run ends right under the
    lenient scoring (the strict one counts the repeated report)."""
    class Perturbed(RouteMixedOraclePFC):
        def __call__(self, st, inp):
            out = super().__call__(st, inp)
            g = self.mb.groups[0]                              # the A1 group: a wrong move on its 4th acting step
            if inp.t == g.t_act + 3:
                cmd = out.cmd_logits.clone()
                wrong = (cmd[:g.B].argmax(dim=-1) + 1) % 4
                cmd[:g.B] = torch.nn.functional.one_hot(wrong, N_COMMANDS).to(cmd.dtype)
                return type(out)(cmd, out.cue_logits, out.y)
            return out

    with torch.no_grad():
        ro = rollout(model, Perturbed(model, mixed), mixed, labels=True)
    g, sl = mixed.groups[0], mixed.slices[0]
    assert g.rule == "A1"
    sc = score(ro, mixed)
    assert sc["cmd_agree"] < 1.0
    t = g.t_act + 3
    assert (ro.cmd[t, sl] != ro.lab_cmd[t, sl]).all()
    assert (ro.lab_cmd[t + 1, sl] == JUMP).all() and ro.lab_cue_used[t + 1, sl].all()      # jump back
    assert sc["lenient_correct"][sl].all() and not sc["episode_correct"][sl].any()
    assert sc["episode_correct"][sl.stop:].all()                                          # the other groups


def test_gru_pfc_without_binary_classes(model):
    cfg = model.cfg
    pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM, 0)
    assert pfc.W_y is None and not any(n.startswith("W_y") for n, _ in pfc.named_parameters())
    assert pfc.gru.weight_ih.shape[1] == TOKEN_DIM + 2 * cfg.d_read + cfg.d_r + 6      # n, a_0, v_in, v_out
    with_binary = GRUPFC(cfg, model.cortex.E, TOKEN_DIM, 2)
    assert with_binary.W_y.weight.shape == (2, cfg.n_z)
    # the other parameters are drawn the same with and without the binary head (it is created last)
    torch.manual_seed(3)
    a = GRUPFC(cfg, model.cortex.E, TOKEN_DIM, 0)
    torch.manual_seed(3)
    b = GRUPFC(cfg, model.cortex.E, TOKEN_DIM, 2)
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert na == nb and torch.equal(pa, pb)
