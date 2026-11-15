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


# ---- the relabelling after a deviation (ControllerParams.rejoin) ----------------------------------------------------

from hpcpfc_lab.tasks.route_oracle import ControllerParams  # noqa: E402
from hpcpfc_lab.tasks.route_rollout import SplitGradPFC  # noqa: E402

STRICT, DIRECT = ControllerParams(), ControllerParams(rejoin="direct")


class Replaced(RouteMixedOraclePFC):
    """The scripted controllers, with the command and cue of the first group replaced at one step by `make`."""

    def __init__(self, model, mb, cp, when, make):
        super().__init__(model, mb, 1.0, cp)
        self.when, self.make = when, make

    def __call__(self, st, inp):
        out = super().__call__(st, inp)
        g = self.mb.groups[0]
        if inp.t != self.when(g):
            return out
        cmd, cue = out.cmd_logits.clone(), out.cue_logits.clone()
        new_cmd, new_cue = self.make(g, cmd[:g.B].argmax(dim=-1), cue[:g.B].argmax(dim=-1))
        cmd[:g.B] = torch.nn.functional.one_hot(new_cmd, N_COMMANDS).to(cmd.dtype)
        cue[:g.B] = torch.nn.functional.one_hot(new_cue, cue.shape[-1]).to(cue.dtype)
        return type(out)(cmd, cue, out.y)


def run_replaced(model, mixed, cp, when, make):
    with torch.no_grad():
        ro = rollout(model, Replaced(model, mixed, cp, when, make), mixed, labels=True, cp=cp)
    return ro, score(ro, mixed)


def test_rejoin_is_validated_and_changes_nothing_on_track(model, mixed, oracle_run):
    with pytest.raises(ValueError, match="rejoin"):
        ControllerParams(rejoin="sometimes")
    with torch.no_grad():
        ro = rollout(model, RouteMixedOraclePFC(model, mixed, 1.0, DIRECT), mixed, labels=True, cp=DIRECT)
    for k in ("cmd", "cue", "pred", "lab_cmd", "lab_cue", "lab_cue_used", "lab_answer"):
        assert np.array_equal(getattr(ro, k), getattr(oracle_run, k)), k
    assert all(o.n_home.sum() == 0 and o.n_missed.sum() == 0 for o in ro.oracles.oracles)


@pytest.mark.parametrize("cp", [STRICT, DIRECT], ids=["strict", "direct"])
def test_jump_onto_the_anchor_in_place_of_the_first_move(model, mixed, cp):
    """A1, on BEGIN right after the first jump: the label is the first move, PFC jumps onto BEGIN again (the pointer
    does not move). "strict": the controller is off track and asks for that same jump; "direct": it counts as the
    jump back, the next label is the move again."""
    g, sl = mixed.groups[0], mixed.slices[0]
    assert g.rule == "A1"
    begin = int(g.tokens[0, 0])
    jump_home = lambda g, cmd, cue: (torch.full_like(cmd, JUMP), torch.full_like(cue, begin))
    ro, sc = run_replaced(model, mixed, cp, lambda g: g.t_act + 1, jump_home)
    t = g.t_act + 1
    first_move = ro.lab_cmd[t, sl]
    assert (first_move < STAY).all() and (ro.cmd[t, sl] == JUMP).all()
    orc = ro.oracles.oracles[0]
    if cp.rejoin == "strict":
        assert (ro.lab_cmd[t + 1, sl] == JUMP).all() and (ro.lab_cue[t + 1, sl] == begin).all()
        assert (orc.n_off == 1).all()
    else:
        assert np.array_equal(ro.lab_cmd[t + 1, sl], first_move) and not ro.lab_cue_used[t + 1, sl].any()
        assert (ro.lab_answer[t + 1, sl] == begin).all()            # BEGIN is reported again
        assert (orc.n_home == 1).all() and (orc.n_off == 0).all()
    # either way the run ends right once the repeated report is dropped; the strict score counts the extra jump
    assert sc["lenient_correct"][sl].all() and not sc["episode_correct"][sl].any()
    assert sc["episode_correct"][sl.stop:].all()


@pytest.mark.parametrize("cp", [STRICT, DIRECT], ids=["strict", "direct"])
def test_missed_jump_onto_the_next_landmark(model, mixed, cp):
    """A1: the first object is read and the label is cue + jump onto it; PFC stays where it is for a step instead.
    Then it walks on for one step (the second replacement is the test's own): "strict" sends it back to BEGIN,
    "direct" keeps asking for the jump onto the object."""
    g, sl = mixed.groups[0], mixed.slices[0]
    with torch.no_grad():
        ref = rollout(model, RouteMixedOraclePFC(model, mixed, 1.0, cp), mixed, labels=True, cp=cp)
    # the same step for every episode of the group: all of them have asked for the jump by then at the latest
    arrive = np.array([np.flatnonzero(ref.lab_cmd[g.t_act + 1:g.T, sl.start + i] == JUMP)[0] + g.t_act + 1
                       for i in range(g.B)])
    i = int(np.argmin(arrive))                  # the episode that reads its first object first
    t = int(arrive[i])
    obj = int(ref.lab_cue[t, sl.start + i])
    assert obj == g.tokens[i, 1]
    held = int(ref.cmd[t - 1, sl.start + i])    # the move it was walking with

    def walk_on(g, cmd, cue):
        cmd = cmd.clone()
        cmd[i] = held
        return cmd, cue

    ro, sc = run_replaced(model, mixed, cp, lambda g: t, walk_on)
    b = sl.start + i
    assert ro.cmd[t, b] == held and ro.lab_cmd[t, b] == JUMP and ro.lab_cue[t, b] == obj
    assert ro.lab_cmd[t + 1, b] == JUMP
    orc = ro.oracles.oracles[0]
    if cp.rejoin == "strict":
        assert ro.lab_cue[t + 1, b] == g.tokens[i, 0] and orc.n_off[i] == 1          # back to BEGIN
        assert not sc["episode_correct"][b] and sc["lenient_correct"][b]             # BEGIN is reported twice
    else:
        assert ro.lab_cue[t + 1, b] == obj and orc.n_missed[i] == 1 and orc.n_off[i] == 0
        assert sc["episode_correct"][b]             # no extra jump: the run is right under the strict scoring too
    others = np.ones(mixed.B, dtype=bool)
    others[b] = False
    assert sc["episode_correct"][others].all()


# ---- the two gradient paths (SplitGradPFC) --------------------------------------------------------------------------

def _flat_grad(value, params):
    g = torch.autograd.grad(value, params, allow_unused=True, retain_graph=True)
    return torch.cat([torch.zeros_like(p).ravel() if x is None else x.ravel() for p, x in zip(params, g)])


def test_split_gradient_paths(model, mixed):
    """With the wrapper every value is the plain GRU PFC's; the gradient of the loss is the answer term's through
    the full graph (HPC included) plus the imitation terms' with nothing flowing through HPC."""
    import dataclasses
    pfc = make_route_pfc(model, 2)
    params = list(pfc.parameters())

    def run(p, hard=False):
        mb = mixed
        if hard:        # executed commands and cues without the straight-through gradient
            mb = dataclasses.replace(mixed, _cache={})
            orig, rows = mixed.step_input, torch.ones(mixed.B, dtype=torch.bool)
            mb.step_input = lambda t, dt=torch.float64, dev=None: dataclasses.replace(orig(t, dt, dev), hard=rows)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            ro = rollout(model, p, mb, labels=True)
        return ro, losses(ro, mixed, 1.0, 1e-4)

    ro_split, ls_split = run(SplitGradPFC(pfc))
    ro_plain, ls_plain = run(pfc)
    _, ls_hard = run(pfc, hard=True)
    for k in ("cmd", "cue", "pred", "lab_cmd", "lab_answer"):
        assert np.array_equal(getattr(ro_split, k), getattr(ro_plain, k)), k
    assert torch.equal(ro_split.y, ro_plain.y) and torch.equal(ro_split.cmd_logits, ro_plain.cmd_logits)
    assert torch.equal(ro_split.cue_logits, ro_plain.cue_logits) and torch.equal(ro_split.z, ro_plain.z)
    for k in ("answer", "cmd", "cue", "activity", "total"):
        assert float(ls_split[k].detach()) == float(ls_plain[k].detach()) == float(ls_hard[k].detach()), k
    g_split = _flat_grad(ls_split["total"], params)
    g_answer = _flat_grad(ls_plain["answer"] + 1e-4 * ls_plain["activity"], params)
    g_imit = _flat_grad(ls_hard["cmd"] + ls_hard["cue"], params)
    assert torch.allclose(g_split, g_answer + g_imit, rtol=1e-9, atol=1e-12)
    # the plain PFC sends the imitation terms through HPC too: a different gradient
    g_plain = _flat_grad(ls_plain["total"], params)
    assert not torch.allclose(g_plain, g_split, rtol=1e-6, atol=1e-9)
    # the answer term still reaches the command head, which it can only through HPC
    w_cmd = [i for i, (n, _) in enumerate(pfc.named_parameters()) if n == "W_cmd.weight"][0]
    g = torch.autograd.grad(ls_split["answer"], params, allow_unused=True)[w_cmd]
    assert g is not None and g.abs().sum() > 0


def test_split_wrapper_restarts_its_chain_with_each_rollout(model, mixed):
    pfc = make_route_pfc(model, 2)
    wrapped = SplitGradPFC(pfc)
    outs = []
    for _ in range(2):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(5)
            outs.append(rollout(model, wrapped, mixed, labels=False))
    assert torch.equal(outs[0].cmd_logits, outs[1].cmd_logits) and torch.equal(outs[0].y, outs[1].y)
