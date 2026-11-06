"""M2e: REINFORCE for A4's commands and cues. The choice function (hard rows, sampled rows), the cut of the answer
gradient on REINFORCE rows, the estimator against the exact gradient of a bandit, the baseline, the batch with A4 on
top, the A4 trajectory statistics on the oracles, the fail check, and a resumed REINFORCE run repeating the
uninterrupted one exactly. M2e-cue: the steps whose cue is labelled with Y, the loss, and L_rl without those cues."""

import dataclasses
import json

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS
from hpcpfc_lab.model.st import choose, st_onehot
from hpcpfc_lab.tasks import m2_train
from hpcpfc_lab.tasks.curriculum import CurriculumParams, CurriculumState, check, done
from hpcpfc_lab.tasks.m2_train import EvalParams, RunParams, train
from hpcpfc_lab.tasks.mixed import mark_rl, merge
from hpcpfc_lab.tasks.reinforce import (STRATEGIES, Baseline, _logp_entropy, cue_label_loss, cue_label_steps, masks,
                                        rl_losses, trajectory_stats, y_items)
from hpcpfc_lab.tasks.rollout import MixedOraclePFC, losses, rollout
from hpcpfc_lab.tasks.seq import SeqParams, make_batch, make_rng
from hpcpfc_lab.tasks.train import TrainParams, draw_batch, make_pfc, trainable

SP = SeqParams()


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(), seed=0)


# --- choose() --------------------------------------------------------------------------------------------------

def test_choose_without_hard_rows_is_st_onehot():
    logits = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
    w = torch.randn(5, 6, dtype=torch.float64)
    a = choose(logits)
    b = choose(logits, torch.zeros(5, dtype=torch.bool))
    ref = st_onehot(logits)
    assert torch.equal(a, ref) and torch.equal(b, ref)
    ga, = torch.autograd.grad((w * a).sum(), logits)
    gr, = torch.autograd.grad((w * ref).sum(), logits)
    assert torch.equal(ga, gr)


def test_hard_rows_have_no_gradient_and_sampled_rows_follow_the_softmax():
    torch.manual_seed(0)
    n = 20000
    base = torch.tensor([2.0, 1.0, 0.0, -1.0, 0.5, 1.5], dtype=torch.float64)
    logits = base.expand(n, 6).clone().requires_grad_(True)
    hard = torch.ones(n, dtype=torch.bool)
    hard[:10] = False
    sample = hard.clone()
    sample[10:20] = False                                  # hard, not sampled: argmax
    out = choose(logits, hard, sample)
    assert torch.equal(out.sum(dim=-1), torch.ones(n, dtype=torch.float64))
    assert (out[:20].argmax(dim=-1) == 0).all()            # rows 0-19: argmax
    freq = out[20:].detach().mean(dim=0)
    p = torch.softmax(base, dim=-1)
    se = (p * (1 - p) / (n - 20)).sqrt()
    assert ((freq - p).abs() < 5 * se).all(), (freq, p)
    g, = torch.autograd.grad((torch.randn(n, 6, dtype=torch.float64) * out).sum(), logits)
    assert (g[10:] == 0).all() and (g[:10] != 0).any()
    with pytest.raises(ValueError):
        choose(logits, torch.zeros(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool))


def test_reinforce_estimator_matches_the_exact_bandit_gradient():
    """E over a ~ softmax(theta) of (r_a - b) grad log pi(a) = grad sum_a pi_a r_a, with choose() drawing a and the
    estimator's log-probabilities from tasks.reinforce."""
    torch.manual_seed(1)
    n = 200000
    theta = torch.tensor([0.3, -0.2, 1.0, 0.0, -1.0, 0.5], dtype=torch.float64, requires_grad=True)
    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
    p = torch.softmax(theta, dim=-1)
    exact = (p * (r - (p * r).sum())).detach()
    logits = theta.expand(n, 6)
    a = choose(logits, torch.ones(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool)).argmax(dim=-1)
    lp, _ = _logp_entropy(logits, a.numpy())
    b = 0.5
    est, = torch.autograd.grad(((r[a] - b) * lp).mean(), theta)
    sd = ((r[a] - b)[:, None] * (torch.nn.functional.one_hot(a, 6) - p)).std(dim=0).detach() / np.sqrt(n)
    assert ((est - exact).abs() < 5 * sd + 1e-12).all(), (est, exact)


# --- the cut of the answer gradient on REINFORCE rows -----------------------------------------------------------

class Recorder:
    """A PFC wrapper that keeps every step's output logits with their gradients."""

    def __init__(self, pfc):
        self.pfc, self.outs = pfc, []

    def __call__(self, st, inp):
        out = self.pfc(st, inp)
        out.cmd_logits.retain_grad()
        out.cue_logits.retain_grad()
        self.outs.append(out)
        return out


def _a4_a2_batch(model, L=4, B=3, seed=0):
    rng = make_rng(seed, 7)
    gs = [make_batch(r, L, 0, B, rng, model.cfg.n_items, model.mec.grid.side, (0, 30), (0, 80)) for r in ("A4", "A2")]
    return merge(gs, ["compare", None])


def _answer_grads(model, mb):
    pfc = make_pfc(model, 3)
    rec = Recorder(pfc)
    torch.manual_seed(5)
    ro = rollout(model, rec, mb, labels=False)
    losses(ro, mb, 0.0, 0.0)["answer"].backward()
    zero = lambda o, name: torch.zeros_like(getattr(o, name)) if getattr(o, name).grad is None else getattr(o, name).grad
    return (torch.stack([zero(o, "cmd_logits") for o in rec.outs]), torch.stack([zero(o, "cue_logits") for o in rec.outs]),
            ro)


def test_answer_gradient_does_not_reach_reinforce_rows_choices(model):
    mb = _a4_a2_batch(model)
    g_cmd, g_cue, ro = _answer_grads(model, mb)
    cut = mark_rl(_a4_a2_batch(model), ("A4",))
    assert cut.rl.tolist() == [True] * 3 + [False] * 3
    c_cmd, c_cue, ro_cut = _answer_grads(model, cut)
    assert np.array_equal(ro.cmd, ro_cut.cmd) and np.array_equal(ro.pred, ro_cut.pred)   # same forward pass
    assert (g_cmd[:, :3] != 0).any() and (g_cue[:, :3] != 0).any()   # without the cut A4's answer reaches them
    assert (c_cmd[:, :3] == 0).all() and (c_cue[:, :3] == 0).all()
    assert torch.allclose(c_cmd[:, 3:], g_cmd[:, 3:], rtol=0, atol=1e-15)   # A2 rows unchanged
    assert torch.allclose(c_cue[:, 3:], g_cue[:, 3:], rtol=0, atol=1e-15)
    assert (c_cmd[:, 3:] != 0).any()


def test_rl_loss_gradient_is_the_score_function(model):
    mb = mark_rl(_a4_a2_batch(model), ("A4",))
    torch.manual_seed(2)
    ro = rollout(model, make_pfc(model, 3), mb, labels=False, sample=True)
    q = mb.query & mb.valid & mb.rl[None, :]
    assert (ro.cmd[~q & mb.query] == ro.cmd_logits.detach().argmax(-1).numpy()[~q & mb.query]).all()
    leaf_cmd = ro.cmd_logits.detach().clone().requires_grad_(True)
    leaf_cue = ro.cue_logits.detach().clone().requires_grad_(True)
    ro2 = dataclasses.replace(ro, cmd_logits=leaf_cmd, cue_logits=leaf_cue)
    adv = np.array([0.5, -0.5, 0.25, 0.0, 0.0, 0.0])
    gc, gq = torch.autograd.grad(rl_losses(ro2, mb, adv)["rl"], (leaf_cmd, leaf_cue))
    n_rl, nq = 3, q.sum(axis=0)
    p = torch.softmax(leaf_cmd.detach(), dim=-1)
    oh = torch.nn.functional.one_hot(torch.as_tensor(ro.cmd), N_COMMANDS).to(p.dtype)
    w = torch.as_tensor(np.where(q, -adv[None, :] / np.maximum(nq, 1)[None, :] / n_rl, 0.0))
    assert torch.allclose(gc, w[..., None] * (oh - p), atol=1e-14)
    cue_used = q & ((mb.obs < 0) | (ro.cmd == JUMP))
    assert (gq[torch.as_tensor(~cue_used)] == 0).all() and (gq[torch.as_tensor(cue_used)] != 0).any()


# --- baseline, batches -------------------------------------------------------------------------------------------

def test_baseline_per_length():
    b = Baseline(0.9, 0.5)
    keys = np.array([2, 2, 4])
    assert b.get(keys).tolist() == [0.5, 0.5, 0.5]
    b.update(keys, np.array([1.0, 0.0, 1.0]))
    assert b.get(np.array([2, 4, 8])).tolist() == pytest.approx([0.5, 0.55, 0.5])
    assert Baseline.from_dict(b.to_dict()).value == b.value


def test_draw_batch_puts_rl_episodes_on_top(model):
    tp = TrainParams(rules=("A1", "A2", "A4"), lengths=(2, 4), delays=(0,), batch=16, rl_rules=("A4",), rl_batch=8)
    mb = draw_batch(model, SP, tp, make_rng(0, 3))
    rules = np.concatenate([[g.rule] * g.B for g in mb.groups])
    assert (rules == "A4").sum() == 8 and (rules != "A4").sum() == 16
    assert np.array_equal(mb.rl, rules == "A4")
    plain = draw_batch(model, SP, dataclasses.replace(tp, rl_rules=(), rl_batch=0), make_rng(0, 3))
    assert plain.rl is None


# --- A4 trajectory statistics -------------------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["compare", "scan"])
def test_trajectory_stats_on_the_oracles(model, strategy):
    rng = make_rng(0, 9)
    b = make_batch("A4", 8, 0, 32, rng, model.cfg.n_items, model.mec.grid.side, (0, 30), (0, 80))
    mb = merge([b], [strategy])
    ro = rollout(model, MixedOraclePFC(model, mb, scale=50.0), mb, labels=False)
    s = trajectory_stats(ro, b, slice(0, b.B))
    if strategy == "compare":
        assert (s["strategy"] == STRATEGIES.index("compare")).all()
        assert (s["n_jumps"] == 2).all() and (s["n_moves"] == 0).all() and (s["last_active"] == 3).all()
        assert np.array_equal(s["jump1"], b.x_slot) and np.array_equal(s["jump2"], b.y_slot)
    else:
        assert (s["strategy"] == STRATEGIES.index("scan_x")).all()
        assert (s["n_jumps"] == 1).all() and np.array_equal(s["jump1"], b.x_slot)
        # walks from X to Y (Y after X) or to END (Y before X), then stops
        walk = np.where(b.y_slot > b.x_slot, b.y_slot, b.L + 1) - b.x_slot
        assert np.array_equal(s["n_plus_x"], walk)
        assert np.array_equal(s["last_active"], 2 + walk)
    # both oracles jump on query step 1 (Y shown), so steps 2 .. T_q - 1 are compared unless they jump; the compare
    # oracle cues Y on them all, the scan oracle on its +x steps only (then it stays with another cue)
    compared = b.T_q - 2 - (s["n_jumps"] - 1)
    assert np.allclose(s["cue_y"], 1.0 if strategy == "compare" else s["n_plus_x"] / compared)


# --- M2e-cue: the cue of the REINFORCE rows labelled with Y --------------------------------------------------------

def test_cue_label_steps_targets_and_loss(model):
    mb = mark_rl(_a4_a2_batch(model, L=6), ("A4",))
    torch.manual_seed(4)
    ro = rollout(model, make_pfc(model, 3), mb, labels=False, sample=True)
    g = mb.groups[0]
    y = y_items(mb)
    assert np.array_equal(y[:3], g.tokens[np.arange(3), g.y_slot]) and (y[3:] == -1).all()
    m = cue_label_steps(ro, mb)
    q = mb.query & mb.valid & mb.rl[None, :]
    assert m.any() and not m[:, 3:].any()
    assert np.array_equal(m, q & (mb.obs < 0) & (ro.cmd != JUMP))
    assert np.array_equal(masks(ro, mb, cue_labelled=True)[1], q & (ro.cmd == JUMP))
    # a perfect cue: loss ~0, agreement 1; uniform logits: log(n classes)
    n_vocab = ro.cue_logits.shape[-1]
    perfect = 50.0 * torch.nn.functional.one_hot(torch.as_tensor(np.maximum(y, 0)), n_vocab).to(ro.cue_logits.dtype)
    ro_y = dataclasses.replace(ro, cue_logits=perfect.expand_as(ro.cue_logits),
                               cue=np.broadcast_to(np.maximum(y, 0)[None, :], ro.cue.shape))
    out = cue_label_loss(ro_y, mb)
    assert float(out["cue_label"]) < 1e-15 and out["cue_label_agree"] == 1.0
    flat = dataclasses.replace(ro, cue_logits=torch.zeros_like(ro.cue_logits))
    assert float(cue_label_loss(flat, mb)["cue_label"]) == pytest.approx(np.log(n_vocab))
    # the gradient reaches exactly the labelled steps' cue logits
    leaf = ro.cue_logits.detach().clone().requires_grad_(True)
    gq, = torch.autograd.grad(cue_label_loss(dataclasses.replace(ro, cue_logits=leaf), mb)["cue_label"], leaf)
    nz = (gq != 0).any(dim=-1).numpy()
    assert np.array_equal(nz, m)


def test_rl_loss_leaves_the_labelled_cues_out(model):
    mb = mark_rl(_a4_a2_batch(model, L=6), ("A4",))
    torch.manual_seed(4)
    ro = rollout(model, make_pfc(model, 3), mb, labels=False, sample=True)
    leaf = ro.cue_logits.detach().clone().requires_grad_(True)
    ro2 = dataclasses.replace(ro, cue_logits=leaf)
    adv = np.array([0.5, -0.5, 0.25, 0.0, 0.0, 0.0])
    g_all, = torch.autograd.grad(rl_losses(ro2, mb, adv)["rl"], leaf)
    g_jump, = torch.autograd.grad(rl_losses(ro2, mb, adv, cue_labelled=True)["rl"], leaf)
    m = torch.as_tensor(cue_label_steps(ro, mb))
    assert (g_all[m] != 0).any() and (g_jump[m] == 0).all()
    jumps = torch.as_tensor(masks(ro, mb, cue_labelled=True)[1])
    assert torch.equal(g_jump[jumps], g_all[jumps])


# --- fail check ---------------------------------------------------------------------------------------------------

def test_fail_check_runs_once_at_its_step():
    cp = CurriculumParams(levels=((2, 4),), criterion=0.9, patience=3, consolidate_steps=10, max_steps=100,
                          fail_check={"rule": "A4", "step": 4, "below": 0.7})
    assert cp.fail_check == ({"rule": "A4", "step": 4, "below": 0.7},)
    acc = lambda a4, a4_long=None: {("A1", 2): 1.0, ("A1", 4): 1.0, ("A4", 2): a4,
                                    ("A4", 4): a4 if a4_long is None else a4_long}
    st = CurriculumState()
    assert "fail_checks" not in check(cp, st, 2, acc(0.5), ("A1", "A4")) and done(cp, st, 2) is None
    out = check(cp, st, 4, acc(0.6), ("A1", "A4"))
    assert out["event"] == "failed" and out["fail_checks"][0]["mean"] == pytest.approx(0.6)
    assert done(cp, st, 4) == "failed"
    st = CurriculumState()
    out = check(cp, st, 4, acc(0.8), ("A1", "A4"))
    assert out["event"] is None and st.fail_checked == [0] and not st.failed and done(cp, st, 4) is None
    assert "fail_checks" not in check(cp, st, 6, acc(0.1), ("A1", "A4")) and done(cp, st, 6) is None
    assert CurriculumState.from_dict(st.to_dict()) == st
    assert CurriculumState.from_dict({**st.to_dict(), "fail_checked": True}).fail_checked == [0]   # old bool form


def test_fail_check_on_long_lengths_only():
    """user 2026-11-05: at the check, A4's mean over L >= 8 must also reach the threshold."""
    cp = CurriculumParams(levels=((2, 4),), criterion=0.9, patience=3, consolidate_steps=10, max_steps=100,
                          fail_check=[{"rule": "A4", "step": 4, "below": 0.7},
                                      {"rule": "A4", "step": 4, "below": 0.7, "lengths": [4]}])
    acc = {("A1", 2): 1.0, ("A1", 4): 1.0, ("A4", 2): 1.0, ("A4", 4): 0.6}    # mean 0.8, long L 0.6
    st = CurriculumState()
    out = check(cp, st, 4, acc, ("A1", "A4"))
    assert [(c["lengths"], c["failed"]) for c in out["fail_checks"]] == [([2, 4], False), ([4], True)]
    assert out["event"] == "failed" and done(cp, st, 4) == "failed" and st.fail_checked == [0, 1]


# --- a REINFORCE run: init with the optimizer state, resume ------------------------------------------------------

TP = TrainParams(rules=("A1", "A4"), delays=(0,), batch=2, rl_rules=("A4",), rl_batch=3, rl_entropy_cmd=0.01,
                 lr_warmup=4)
CP = CurriculumParams(levels=((2, 3),), criterion=0.0, patience=1, consolidate_steps=5, max_steps=50)
EP = EvalParams(lengths=(2, 3), splits={"train": {"region": "train", "items": "train", "k": "train"}},
                every=2, n=2, final_n=1, batch_max=8)
RP = RunParams(checkpoint_every=2, log_every=2, keep_every=2)


def _run(run_dir, resume=False, tp=TP, init=None, init_optimizer=False):
    model = build_model(ModelConfig(), seed=0)
    pfc = make_pfc(model, 0)
    res = train(model, pfc, SP, tp, CP, EP, RP, 0, run_dir, resume=resume, log=lambda s: None, init=init,
                init_optimizer=init_optimizer)
    return res, trainable(model, pfc), torch.load(run_dir / "checkpoints" / "latest.pt", weights_only=False)


def test_reinforce_run_starts_from_the_optimizer_state_and_resumes_exactly(tmp_path, monkeypatch):
    _run(tmp_path / "src", tp=dataclasses.replace(TP, rl_rules=(), rl_batch=0, rules=("A1",)))
    init = tmp_path / "src" / "checkpoints" / "final.pt"
    src = torch.load(init, weights_only=False)
    res_a, params_a, ck_a = _run(tmp_path / "a", init=init, init_optimizer=True)
    assert res_a["step"] == 5 and res_a["stop"] == "consolidated"
    start = torch.load(tmp_path / "a" / "checkpoints" / "step000000.pt", weights_only=False)
    assert start["optimizer"]["state"].keys() == src["optimizer"]["state"].keys() != set()
    for k, v in src["optimizer"]["state"].items():
        assert all(torch.equal(v[n], start["optimizer"]["state"][k][n]) for n in v)
    hist = ck_a["history"]
    assert all(np.isfinite(hist[k]).all() for k in ("rl", "entropy_cmd", "rl_reward"))
    assert set(ck_a["rl_baseline"]["value"]) <= {"2", "3"} and ck_a["rl_baseline"]["value"]
    a4_rows = [r for e in ck_a["evals"] for r in e["rows"] if r["rule"] == "A4"]
    assert a4_rows and all("a4" in r for r in a4_rows)

    real = m2_train.train_step
    calls = {"n": 0}

    def crashing(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("simulated crash")
        return real(*a, **kw)

    monkeypatch.setattr(m2_train, "train_step", crashing)
    with pytest.raises(RuntimeError):
        _run(tmp_path / "b", init=init, init_optimizer=True)
    monkeypatch.setattr(m2_train, "train_step", real)
    res_b, params_b, ck_b = _run(tmp_path / "b", resume=True)
    assert res_b == res_a
    for (n, pa), (_, pb) in zip(params_a, params_b):
        assert torch.equal(pa, pb), n
    strip = lambda h: {k: v for k, v in h.items() if k != "sec"}
    np.testing.assert_equal(strip(ck_b["history"]), strip(ck_a["history"]))
    drop = lambda evs: [{k: v for k, v in e.items() if k != "seconds"} for e in evs]
    assert drop(ck_b["evals"]) == drop(ck_a["evals"])
    assert ck_b["rl_baseline"] == ck_a["rl_baseline"]
    assert ck_a["optimizer"]["param_groups"][0]["lr"] == TP.lr                  # warmup over after 4 steps
    step2 = torch.load(tmp_path / "a" / "checkpoints" / "step000002.pt", weights_only=False)
    assert step2["optimizer"]["param_groups"][0]["lr"] == pytest.approx(TP.lr * 2 / 4)   # set before step 1


def test_cue_label_run_records_the_cue_loss(tmp_path):
    model = build_model(ModelConfig(), seed=0)
    pfc = make_pfc(model, 0)
    lines = []
    tp = dataclasses.replace(TP, rl_cue_label=1.0)
    train(model, pfc, SP, tp, CP, EP, RP, 0, tmp_path, log=lines.append)
    hist = torch.load(tmp_path / "checkpoints" / "latest.pt", weights_only=False)["history"]
    assert np.isfinite(hist["cue_label"]).all() and np.isfinite(hist["cue_label_agree"]).all()
    assert any("cue label" in s for s in lines) and any("train A4 cue Y" in s for s in lines)
    evals = json.loads((tmp_path / "evals.json").read_text())
    cue = m2_train.a4_cue_y(evals[-1]["rows"], "train")
    assert set(cue) == {2, 3} and all(0.0 <= v <= 1.0 for v in cue.values())
