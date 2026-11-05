"""M2d's gradient diagnostic (tasks/grad_diag.py): clean's backward beta, query_step against step(), Delta at the
executed choice, forward invariance under the backward betas, the readout split of d_open, finite differences, and
the agreement metric. A randomly initialized PFC on small batches (the M2c checkpoints: scripts/v11_m2d_grad_check)."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.mec import N_COMMANDS
from hpcpfc_lab.model.step import step
from hpcpfc_lab.tasks import grad_diag as gd
from hpcpfc_lab.tasks.seq import SeqParams, make_rng
from hpcpfc_lab.tasks.train import make_pfc

SP = SeqParams(item_sets={"train": (0, 80), "test": (80, 100), "all": (0, 100)})
DP = gd.DiagParams(batch=4, betas_clean=(1.0, 20.0), betas_wta=(3.0, 30.0), path_betas=((1.0, 3.0),))


@pytest.fixture(scope="module")
def setup():
    model = build_model(ModelConfig(noise_sigma=0.0), seed=0)
    return model, make_pfc(model, 0)


def _probe(setup, probe):
    model, pfc = setup
    rng = make_rng(0, 5)
    mb = gd.probe_batch(model, SP, DP, probe, rng)
    fact = gd.factual(model, pfc, mb, gd.study(model, pfc, mb), probe, rng)
    return model, pfc, mb, fact


def test_clean_backward_beta(setup):
    model, _ = setup
    cx = model.cortex
    x = torch.randn(3, cx.n_s, dtype=torch.float64, requires_grad=True)
    w = torch.randn(3, cx.n_s, dtype=torch.float64)
    out = cx.clean(x, beta_bwd=2.0)
    assert torch.equal(out, cx.clean(x))                               # forward unchanged
    (g,) = torch.autograd.grad((out * w).sum(), x)
    (ref,) = torch.autograd.grad((cx._soft_clean(x, None, 2.0) * w).sum(), x)
    assert torch.allclose(g, ref, rtol=0, atol=1e-14)


def test_query_step_equals_step(setup):
    model, pfc = setup
    mb = gd.probe_batch(model, SP, DP, gd.Probe("A2", 3), make_rng(0, 6))
    g = mb.groups[0]
    st0 = gd.study(model, pfc, mb)
    sa = sb = st0
    for q in range(g.T_q):
        inp = mb.step_input(g.t_query + q, torch.float64)
        sa, oa = step(model, pfc, sa, inp)
        sb, ob = gd.query_step(model, pfc, sb, inp)
        for f in ("g", "x_rec", "r", "n", "z"):
            assert torch.equal(getattr(sa, f), getattr(sb, f)), f
        assert torch.equal(oa.y, ob.y)


def test_delta_zero_at_executed_and_forward_invariant(setup):
    model, pfc, mb, fact = _probe(setup, gd.Probe("A4", 3, perturb=True))
    assert (fact.q_star >= 0).all() and (fact.cmd_force >= 0).sum() == mb.B
    for kind in gd.KINDS:
        alts = gd.alternatives(mb, kind)
        cur = fact.cmd if kind == "cmd" else fact.cue
        at_cur = np.broadcast_to(alts, (len(cur),) + alts.shape) == cur[..., None]
        for mode in gd.MODES:
            assert np.all(gd.true_changes(model, pfc, mb, fact, kind, mode)[at_cur] == 0)
    with gd.backward_betas(model, 1.0, 3.0):
        for mode in gd.MODES:
            outs = gd.forward_query(model, pfc, mb, fact, mode)
            assert all(torch.equal(o.y, y) for o, y in zip(outs, fact.ys))
    assert model.cfg.beta_clean_bwd is None and model.cfg.beta_wta == 30.0   # restored


def test_open_paths_add_up_and_match_finite_differences(setup):
    model, pfc, mb, fact = _probe(setup, gd.Probe("A3", 3))
    with gd.backward_betas(model, 1.0, 3.0):
        tot = gd.surrogate(model, pfc, mb, fact, "open")
        parts = [gd.surrogate(model, pfc, mb, fact, "open", detach=tuple(x for x in gd.READOUTS if x != p))
                 for p in gd.READOUTS]
    for kind in gd.KINDS:
        assert np.allclose(tot[kind], sum(p[kind] for p in parts), rtol=1e-10, atol=1e-14)
    with gd.backward_betas(model, None, 30.0):
        d = gd.edge(gd.surrogate(model, pfc, mb, fact, "open")["cmd"], fact.cmd, gd.alternatives(mb, "cmd"))
        q, k, eps = 1, (int(fact.cmd[1, 0]) + 1) % N_COMMANDS, 1e-6
        base = torch.nn.functional.one_hot(torch.as_tensor(fact.cmd[q]), N_COMMANDS).double()
        dirn = torch.nn.functional.one_hot(torch.full((mb.B,), k), N_COMMANDS).double() - base
        with torch.no_grad():
            loss = [gd.answer_ce(mb, [o.y for o in gd.forward_query(model, pfc, mb, fact, "open", q_value=q,
                                                                       cmd_value=base + s * eps * dirn)]).numpy()
                    for s in (1.0, -1.0)]
    fd = (loss[0] - loss[1]) / (2 * eps)
    assert np.allclose(fd, d[q, :, k], rtol=1e-5, atol=1e-8)


def test_secant_zero_at_executed(setup):
    model, pfc, mb, fact = _probe(setup, gd.Probe("A2", 3, perturb=True))
    G = gd.readout_grads(model, pfc, mb, fact)
    assert G["x_rec"].shape == (mb.groups[0].T_q, mb.B, model.n_s) and np.abs(G["n"]).sum() > 0
    for kind in gd.KINDS:
        sec = gd.secant(model, pfc, mb, fact, kind, G)
        alts = gd.alternatives(mb, kind)
        cur = fact.cmd if kind == "cmd" else fact.cue
        at_cur = np.broadcast_to(alts, (len(cur),) + alts.shape) == cur[..., None]
        assert all(np.all(v[at_cur] == 0) for v in sec.values())


def test_agreement_metric():
    # two rows, three alternatives (index 0 is the executed choice)
    alts = np.array([[0, 1, 2], [0, 1, 2]])
    cur = np.array([0, 0])
    delta = np.array([[0.0, -1.0, 0.5],      # alternative 1 is better
                      [0.0, 0.3, 0.6]])      # keep the executed choice
    d_good = np.array([[0.0, -2.0, 1.0], [0.0, 0.1, 0.2]])
    d_bad = np.array([[0.0, 1.0, -0.5], [0.0, -0.1, 0.2]])
    good = gd.agreement(d_good, delta, cur, alts, 0.01, oracle=np.array([1, 0]))
    assert good["pick"] == 1.0 and good["sign"] == 1.0 and good["oracle_d"] == 1.0 and good["n_better"] == 1
    bad = gd.agreement(d_bad, delta, cur, alts, 0.01)
    assert bad["pick"] == 0.0 and bad["sign"] == 0.25
    assert np.isclose(good["chance"], (1 / 3 + 1 / 3) / 2)
