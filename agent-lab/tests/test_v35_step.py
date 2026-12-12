"""step() with the v3.5 CA1 model (rate remapping gains, CA1 x 8, RLS dual form, soft cleanup, CA3 exit 1)."""

import dataclasses

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.ca1_rls import RLSFieldMemory
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY, move_index
from hpcpfc_lab.model.pfc import IdlePFC, StubPFC, onehot_logits
from hpcpfc_lab.model.step import StepInput, step
from hpcpfc_lab.model.v2_m0_check import refine_position
from hpcpfc_lab.tasks.m2_train import trainable
from hpcpfc_lab.tasks.route_train import make_route_pfc

PX, MX, PY, MY = (move_index(v) for v in ((1, 0), (-1, 0), (0, 1), (0, -1)))
DT = torch.float64


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.5"), 0)


def carry(model, st, moves, obs=None, write=True, env=0):
    B = st.g.shape[0]
    pfc = IdlePFC(B, model.cortex.n_vocab)
    obs = [-1] * len(moves) if obs is None else obs
    states = []
    for t, (mv, o) in enumerate(zip(moves, obs)):
        st, _ = step(model, pfc, st, StepInput.make(t, B, obs=o, move=mv, write=write, env=env))
        states.append(st)
    return st, states


def command(model, st, cmds, cues=None, w=None, env=0, cleanup_mask=None):
    B, T = st.g.shape[0], len(cmds)
    cmd_l = onehot_logits(torch.as_tensor(np.broadcast_to(np.asarray(cmds).reshape(T, -1), (T, B)).copy()), N_COMMANDS)
    cues = [0] * T if cues is None else cues
    cue_l = onehot_logits(torch.as_tensor(np.broadcast_to(np.asarray(cues).reshape(T, -1), (T, B)).copy()),
                          model.cortex.n_vocab)
    w_l = None if w is None else onehot_logits(torch.as_tensor(np.broadcast_to(
        np.asarray(w, dtype=np.int64).reshape(T, -1), (T, B)).copy()), 2)
    pfc = StubPFC(cmd_l, cue_l, w_logits=w_l)
    out_list = []
    for t in range(T):
        inp = StepInput.make(t, B, env=env)
        if cleanup_mask is not None:
            inp = dataclasses.replace(inp, cleanup_mask=cleanup_mask)
        st, out = step(model, pfc, st, inp)
        out_list.append((st, out))
    return st, out_list


def position(model, st):
    return refine_position(model, st.g, model.mec.lattice.unflatten(model.mec.decode(st.g)).astype(float))[0]


def test_v35_preset_counts_and_checkpoint_compatibility(model):
    c = model.cfg
    assert (c.context, c.ca1_copies, c.context_gain_sd, c.field_write, c.content_query, c.content_query_gain,
            c.item_cleanup, c.exit1_source) == ("gain", 8, 0.5, "rls", "reverse_rls", "prior", "soft", "ca3")
    assert (c.rls_ridge, c.rls_novelty_tau, c.content_query_gain_beta, c.ca3_cells, c.ca1_cells) == (
        1e-10, 0.15, 30.0, 1156, 9248)
    n = model_counts(model, make_route_pfc(model, 0))
    assert n["neurons"]["CA1_cells"] == 9248 and n["neurons"]["total"] == 10946
    assert n["plastic_synapses"]["total"] == 9248 * 132
    assert model.ca1_W_gh.shape == (30, 9248)
    assert "ca1_W_gh" not in model.state_dict()
    # Parameter shapes identical to v3.3 / v3.4 so existing checkpoints fit one-to-one
    v34 = build_model(preset_config("v3.4"), 0)
    t35 = {k: tuple(p.shape) for k, p in trainable(model, make_route_pfc(model, 0))}
    t34 = {k: tuple(p.shape) for k, p in trainable(v34, make_route_pfc(v34, 0))}
    assert t35 == t34


def test_v351_relay_boundaries_and_checkpoint(model):
    cfg = preset_config("v3.5.1")
    assert cfg == model.cfg.replace(lec_cue_relay=True, mec_target_relay=True)
    assert model.lec_cue_relay is None and model.mec_target_relay is None
    for switch in ("lec_cue_relay", "mec_target_relay"):
        with pytest.raises(ValueError, match="EC relays"):
            preset_config("v3.3", **{switch: True})
    m = build_model(cfg, model.seed)
    m.load_state_dict(model.state_dict(), strict=True)
    assert isinstance(m.lec_cue_relay, torch.nn.Identity)
    assert isinstance(m.mec_target_relay, torch.nn.Identity)

    # With no memory the candidate is zero, but the superficial grid falls back to the previous position.
    candidates = []
    m.mec_target_relay.register_forward_hook(lambda _, args, out: candidates.append(out))
    empty = m.init_state([[10, 10]])
    miss, _ = command(m, empty, [JUMP], [5])
    assert len(candidates) == 1 and not candidates[0].any()
    torch.testing.assert_close(miss.g, empty.g)

    # Replace only the cue. A real observation still gets written, read back and used for comparison.
    m.lec_cue_relay.register_forward_hook(lambda _, args, out: torch.zeros_like(out))
    observed, _ = carry(m, empty, [STAY], [9])
    assert len(candidates) == 1
    assert torch.equal(observed.x_perc, m.cortex.E[9:10])
    reread, outputs = command(m, observed, [STAY], [9])
    assert not outputs[0][1].x_cue.any()
    assert int(m.cortex.nearest(reread.x_rec)[0]) == 9
    assert reread.n.item() == pytest.approx(1.0)


def test_v351_jump_backward(model):
    """A nonconstant grid readout must backpropagate through both identities to the original logits."""
    m = build_model(preset_config("v3.5.1"), model.seed)
    st, _ = carry(model, model.init_state([[10, 10]]), [STAY] + [PX] * 8, [5] + [-1] * 7 + [9])
    relayed = []
    for relay in (m.lec_cue_relay, m.mec_target_relay):
        relay.register_forward_hook(lambda _, args, out: relayed.append(out))

    def probe(net):
        cmd = onehot_logits(torch.tensor([[JUMP]]), N_COMMANDS).requires_grad_()
        cue = onehot_logits(torch.tensor([[5]]), net.cortex.n_vocab).requires_grad_()
        jumped, _ = step(net, StubPFC(cmd, cue), st, StepInput.make(0, 1))
        loss = (jumped.g * torch.arange(jumped.g.shape[-1], dtype=DT)).sum()
        return jumped.g, torch.autograd.grad(loss, (cmd, cue, *relayed))

    expected, baseline = probe(model)
    actual, gradients = probe(m)
    assert len(relayed) == 2 and torch.equal(expected, actual)
    for grad in gradients:
        assert torch.isfinite(grad).all() and grad.abs().max() > 0
    assert all(torch.equal(a, b) for a, b in zip(baseline, gradients[:2]))


@pytest.mark.parametrize("write_grad", [False, True])
def test_v351_cue_write_backward(write_grad):
    """A cue written before motion must respect the existing write gradient switch."""
    def write(version):
        m = build_model(preset_config(version, pfc_write=True, write_grad=write_grad), 0)
        cue = onehot_logits(torch.tensor([[5]]), m.cortex.n_vocab).requires_grad_()
        pfc = StubPFC(onehot_logits(torch.tensor([[PX]]), N_COMMANDS), cue,
                      w_logits=onehot_logits(torch.tensor([[1]]), 2))
        st, out = step(m, pfc, m.init_state([[10, 10]]), StepInput.make(0, 1))
        assert out.wrote.item() and torch.equal(st.mem.Y_x[:, 0], out.x_cue)
        assert st.mem.Y_x.requires_grad == write_grad
        if write_grad:
            return torch.autograd.grad(st.mem.Y_x[..., 0].sum(), cue)[0]

    baseline, actual = write("v3.5"), write("v3.5.1")
    if write_grad:
        assert torch.isfinite(actual).all() and actual.abs().max() > 0
        assert torch.equal(actual, baseline)


def test_env_gain_stream_and_cosine(model):
    g0 = model.env_gain(torch.tensor([0]), 1)[0]
    g1 = model.env_gain(torch.tensor([1]), 1)[0]
    # Exact spec stream: default_rng([seed, 1, env])
    z0 = np.random.default_rng([0, 1, 0]).standard_normal((1156, 8)).reshape(-1)
    want0 = np.exp(0.5 * z0 - 0.5 * 0.25)
    assert np.allclose(g0.numpy(), want0, atol=1e-14)
    # Cross-env cosine at a landmark approximates exp(-m_e^2) ~ 0.78
    h = model.ca3.address(model.mec.encode([[18, 18]]))
    a0 = model.ca1_activity(h, torch.tensor([0]))
    a1 = model.ca1_activity(h, torch.tensor([1]))
    cos = float((a0 * a1).sum() / (a0.norm() * a1.norm()))
    assert 0.6 < cos < 0.92


def test_initial_state_and_cleanup_modes(model):
    st = model.init_state([[10, 10]])
    assert isinstance(st.mem, RLSFieldMemory) and st.ca1_a.shape == (1, 9248)
    b0 = 1.0 / (1.0 + np.exp(8.0))
    # Spec section 3: with soft cleanup on empty memory, x_rec has norm b0 (~3.4e-4) and n == 1
    assert abs(st.x_rec.norm().item() - b0) < 1e-12
    assert abs(st.n.item() - 1.0) < 1e-12 and abs(st.blank.item() - (1.0 - b0)) < 1e-12

    # Cleanup modes + vocab_mask
    E = model.cortex.E
    noisy = 0.8 * E[5:6] + 0.35 * E[9:10]
    d_off = model.cortex.cleanup(noisy, mode="off")
    d_soft = model.cortex.cleanup(noisy, mode="soft", beta=50.0)
    d_hard = model.cortex.cleanup(noisy, mode="argmax")
    assert float((d_soft * E[5:6]).sum()) > float((d_off * E[5:6]).sum())
    assert torch.allclose(d_hard, E[5:6], atol=1e-12)
    mask = torch.zeros(E.shape[0], dtype=torch.bool)
    mask[[9, 12]] = True
    d_masked = model.cortex.cleanup(noisy, mode="soft", beta=50.0, vocab_mask=mask)
    assert int(model.cortex.nearest(d_masked)[0]) == 9


def test_two_env_separation_carryover_and_exit1_invariance(model):
    """Same landmark stores item 5 in env 0 and item 17 in env 1 without interference; env 0-only site carries over."""
    route = [STAY] + [PX] * 8                                              # (10, 10) -> (18, 10)
    st = model.init_state([[10, 10]], env=torch.tensor([0]))
    st, _ = carry(model, st, route, [5] + [-1] * 7 + [9], env=0)
    # Switch to env 1 at (18, 10) and write item 17 there
    st, _ = carry(model, st, [STAY], [17], env=1)
    assert st.mem.n_keys.tolist() == [3]

    # Read at (18, 10) in env 0 -> 9; in env 1 -> 17; exit1 r is identical across envs!
    r0, _ = command(model, st, [STAY], [9], env=0)
    r1, _ = command(model, st, [STAY], [17], env=1)
    assert int(model.cortex.nearest(r0.x_rec)[0]) == 9 and r0.n.item() < 1e-3 and r0.blank.item() < 1e-3
    assert int(model.cortex.nearest(r1.x_rec)[0]) == 17 and r1.n.item() < 1e-3 and r1.blank.item() < 1e-3
    assert torch.equal(r0.r, r1.r)

    # Walk back to (10, 10) (only written in env 0) and read in env 1 -> carryover of item 5
    at0, _ = carry(model, st, [MX] * 8, write=False, env=1)
    assert int(model.cortex.nearest(at0.x_rec)[0]) == 5


def test_pfc_write_gate_and_headings_with_rls(model):
    """Step 2b PFC write gate (create + overwrite) and step 2c departure headings work under RLS."""
    st = model.init_state([[10, 10]], env=torch.tensor([0]))
    st, _ = carry(model, st, [STAY] + [PX] * 8, [5] + [-1] * 7 + [9], env=0)
    # Check entry heading at (18, 10) is +x and departure heading is 0
    r_end, _ = command(model, st, [STAY], [9], env=0)
    assert torch.allclose(r_end.v_in, torch.tensor([[1.0, 0.0]], dtype=DT), atol=1e-2)
    assert torch.allclose(r_end.v_out, torch.tensor([[0.0, 0.0]], dtype=DT), atol=1e-2)
    # Overwrite (18, 10) with PFC write gate to item 21; headings stay intact, n_keys stays 2
    s_ov, _ = command(model, st, [STAY], [21], w=[1], env=0)
    assert s_ov.mem.n_keys.tolist() == [2]
    assert int(model.cortex.nearest(s_ov.x_rec)[0]) == 21
    assert torch.allclose(s_ov.v_in, torch.tensor([[1.0, 0.0]], dtype=DT), atol=1e-2)


@pytest.mark.parametrize("decode", ["centres", "stored_rls", "gain_corrected"])
def test_jump_decodes_in_v35(decode):
    m = build_model(preset_config("v3.5", jump_decode=decode), 0)
    st = m.init_state([[10, 10]], env=torch.tensor([0]))
    st, _ = carry(m, st, [STAY] + [PX] * 8, [5] + [-1] * 7 + [9], env=0)
    s, _ = command(m, st, [JUMP], [5], env=0)
    dist = float(np.linalg.norm(position(m, s)[0] - np.array([10.0, 10.0])))
    tol = 1e-6 if decode == "stored_rls" else (0.1 if decode == "gain_corrected" else 0.5)
    assert dist < tol
    assert int(m.cortex.nearest(s.x_rec)[0]) == 5 and s.blank.item() < 1e-2


def test_rls_matches_v34_delta_on_orthogonal_landmarks():
    """Check A preview: field_write='rls' with v3.4 settings matches v3.4 delta to 1e-9."""
    m_delta = build_model(preset_config("v3.4"), 0)
    m_rls = build_model(preset_config("v3.4", field_write="rls"), 0)
    moves = [STAY] + [PX] * 8 + [PY] * 8
    obs = [5] + [-1] * 7 + [9] + [-1] * 7 + [11]
    sd, states_d = carry(m_delta, m_delta.init_state([[10, 10]]), moves, obs)
    sr, states_r = carry(m_rls, m_rls.init_state([[10, 10]]), moves, obs)
    for a, b in zip(states_d, states_r):
        for k in ("g", "h", "x_rec", "r", "n", "blank", "v_in", "v_out"):
            assert torch.allclose(getattr(a, k), getattr(b, k), atol=1e-9), k
    # Jump to 9 and compare
    jd, _ = command(m_delta, sd, [JUMP], [9])
    jr, _ = command(m_rls, sr, [JUMP], [9])
    for k in ("g", "h", "x_rec", "r", "n", "blank", "v_in", "v_out"):
        assert torch.allclose(getattr(jd, k), getattr(jr, k), atol=1e-9), k
