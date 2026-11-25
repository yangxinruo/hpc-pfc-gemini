"""step() with the CA1 slot memory (memory = "slots"; model spec v3.1 section 5, v3.3 section 9)."""

import dataclasses

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY, move_index
from hpcpfc_lab.model.pfc import GRUPFC, IdlePFC, PFCOut, StubPFC, onehot_logits
from hpcpfc_lab.model.step import StepInput, step

PX, MX, PY, MY = (move_index(v) for v in ((1, 0), (-1, 0), (0, 1), (0, -1)))
DT = torch.float64


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.3"), 0)


def carry(model, st, moves, obs=None, write=True):
    """Real moves moves[t] with observations obs[t] (-1: none), the same for every batch element."""
    B = st.g.shape[0]
    pfc = IdlePFC(B, model.cortex.n_vocab)
    obs = [-1] * len(moves) if obs is None else obs
    states = []
    for t, (mv, o) in enumerate(zip(moves, obs)):
        st, _ = step(model, pfc, st, StepInput.make(t, B, obs=o, move=mv, write=write))
        states.append(st)
    return st, states


def command(model, st, cmds, cues=None, w=None, obs=-1, write=False, drift=None):
    """One scripted step per entry of cmds (each (B,) or an int), cue cues[t]; w[t]: write gate on."""
    B = st.g.shape[0]
    T = len(cmds)
    cmd_l = onehot_logits(torch.as_tensor(np.broadcast_to(np.asarray(cmds).reshape(T, -1), (T, B)).copy()), N_COMMANDS)
    cues = [0] * T if cues is None else cues
    cue_l = onehot_logits(torch.as_tensor(np.broadcast_to(np.asarray(cues).reshape(T, -1), (T, B)).copy()),
                          model.cortex.n_vocab)
    w_l = None if w is None else onehot_logits(torch.as_tensor(np.broadcast_to(
        np.asarray(w, dtype=np.int64).reshape(T, -1), (T, B)).copy()), 2)
    pfc = StubPFC(cmd_l, cue_l, w_logits=w_l)
    states = []
    for t in range(T):
        inp = StepInput.make(t, B, obs=obs, write=write)
        if drift is not None:
            inp = dataclasses.replace(inp, drift=drift)
        st, out = step(model, pfc, st, inp)
        states.append((st, out))
    return st, states


def decode(model, st):
    return model.mec.lattice.unflatten(model.mec.decode(st.g)).tolist()


def test_initial_state_reads_the_empty_memory(model):
    st = model.init_state([[10, 10], [30, 40]])
    assert st.W_sh is None and st.W_hs is None and st.mem.n_used.tolist() == [0, 0]
    assert st.blank.tolist() == [1, 1] and st.n.tolist() == [1, 1] and torch.all(st.x_rec == 0)
    assert torch.all(st.v_in == 0) and torch.all(st.v_out == 0) and st.new_cell.tolist() == [-1, -1]
    lin = build_model(preset_config("v2.0"), 0).init_state([[10, 10]])
    assert lin.mem is None and lin.blank is None and lin.v_in is None and lin.new_cell is None and lin.W_sh is not None


def test_blank_then_match_then_overwrite(model):
    """Spec v3.1 section 5: the read of a step precedes its write."""
    E = model.cortex.E
    st = model.init_state([[10, 10]])
    st1, _ = carry(model, st, [STAY], [5])                    # first visit: blank, then the percept is written
    assert st1.blank.item() == 1 and st1.n.item() == 1 and st1.new_cell.tolist() == [0]
    assert st1.mem.n_used.tolist() == [1] and torch.equal(st1.mem.K_x[0, 0], E[5])
    assert torch.equal(st1.mem.V_g[0, 0], st1.g[0])
    st2, _ = carry(model, st1, [STAY], [5])                   # same object again: match, no write at all
    assert st2.blank.item() < 1e-3 and st2.n.item() < 1e-3 and st2.new_cell.tolist() == [-1]
    assert st2.mem is st1.mem and model.cortex.nearest(st2.x_rec).tolist() == [5]
    st3, _ = carry(model, st2, [STAY], [7])                   # another object: mismatch, then overwritten
    assert st3.blank.item() < 1e-3 and st3.n.item() > 0.8 and model.cortex.nearest(st3.x_rec).tolist() == [5]
    assert st3.mem.n_used.tolist() == [1] and torch.equal(st3.mem.K_x[0, 0], E[7]) and st3.new_cell.tolist() == [-1]
    assert st3.mem.K_val is st1.mem.K_val and st3.mem.V_g is st1.mem.V_g
    st4, _ = carry(model, st3, [STAY])                        # no observation: reads back the new content
    assert model.cortex.nearest(st4.x_rec).tolist() == [7] and st4.mem is st3.mem
    st5, _ = carry(model, st2, [STAY], [9], write=False)      # write flag off: mismatch seen, nothing written
    assert st5.n.item() > 0.8 and st5.mem is st2.mem


def test_read_falls_off_with_distance_as_spec_4_3(model):
    """Weight of a landmark 0 .. 4 cells away: 1.00, 1.00, 0.97, 0.57, 0.02 (v3.3 spec 4.3)."""
    st = model.init_state([[20, 30]])
    st, _ = carry(model, st, [STAY], [5])
    _, states = carry(model, st, [STAY, PX, PX, PX, PX])
    w = [1 - s.blank.item() for s in states]
    assert np.allclose(w, [1.00, 1.00, 0.97, 0.57, 0.02], atol=0.012)
    assert all(abs(s.x_rec.norm().item() - wi) < 1e-9 for s, wi in zip(states, w))


def test_real_move_equals_one_hot_command_bitwise(model):
    st = model.init_state([[10, 10], [40, 22]])
    moves = [PX, PX, PY, MX, MY, PY, STAY, PX]
    _, real = carry(model, st, moves)
    _, cmd = command(model, st, moves)
    for a, (b, _) in zip(real, cmd):
        assert torch.equal(a.g, b.g) and torch.equal(a.h, b.h)
    assert torch.allclose(real[-1].g, model.mec.encode([[12, 11], [42, 23]]), atol=1e-13)


def test_jump_to_a_stored_item_and_stay_on_a_miss(model):
    st = model.init_state([[10, 10]])
    st, _ = carry(model, st, [STAY] + [PX] * 8 + [PY] * 8, [5] + [-1] * 7 + [9] + [-1] * 7 + [11])
    assert st.mem.n_used.tolist() == [3] and decode(model, st) == [[18, 18]]
    for item, pos in ((5, [10, 10]), (9, [18, 10]), (11, [18, 18])):
        s, ((_, out),) = command(model, st, [JUMP], [item])
        assert decode(model, s) == [pos]
        assert torch.allclose(s.g, model.mec.encode([pos]), atol=1e-9)        # back on the code manifold
        assert s.n.item() < 1e-3 and s.blank.item() < 1e-3 and model.cortex.nearest(s.x_rec).tolist() == [item]
        assert out.a_jump is not None and out.a_jump[0, 1:].argmax().item() == (5, 9, 11).index(item)
    s, ((_, out),) = command(model, st, [JUMP], [40])                         # an item that was never stored
    assert out.a_jump[0, 0] > 0.999 and decode(model, s) == [[18, 18]]
    assert torch.allclose(s.g, st.g, atol=1e-5)
    # moves after a jump are exact
    s, _ = command(model, st, [JUMP, PX, PX, PY], [5, 0, 0, 0])
    assert torch.allclose(s.g, model.mec.encode([[12, 11]]), atol=1e-9)


def test_headings_are_written_once_and_read_back(model):
    """v3.3 spec 5.2: entry heading on allocation, departure heading from the next step's real move, then fixed."""
    st = model.init_state([[10, 10]])
    route = [STAY] + [PX] * 8 + [PY] * 8                       # A (10, 10) -> B (18, 10) -> C (18, 18)
    obs = [5] + [-1] * 7 + [9] + [-1] * 7 + [11]
    st, states = carry(model, st, route, obs)
    V_in, V_out = st.mem.V_in[0, :3].tolist(), st.mem.V_out[0, :3].tolist()
    assert V_in == [[0, 0], [1, 0], [0, 1]] and V_out == [[1, 0], [0, 1], [0, 0]]
    # read at B (the step that arrives there reads before B exists: blank), so read on a later pass
    s, _ = command(model, st, [JUMP], [9])
    assert torch.allclose(s.v_in, torch.tensor([[1.0, 0.0]], dtype=DT), atol=1e-3)
    assert torch.allclose(s.v_out, torch.tensor([[0.0, 1.0]], dtype=DT), atol=1e-3)
    s, _ = command(model, st, [JUMP, PX, PX, PX, PX], [9, 0, 0, 0, 0])     # 4 cells off: nothing to read
    assert s.v_in.norm() < 0.05 and s.v_out.norm() < 0.05 and s.blank > 0.95
    # the step right after C's allocation is its departure step: a real move then would be C's departure heading
    gone, _ = carry(model, st, [MY])
    assert gone.mem.V_out[0, 2].tolist() == [0, -1]
    # after one "stay", passing A, B, C again in other directions, with other objects and the write flag on,
    # leaves the headings
    back = [STAY] + [MY] * 8 + [MX] * 8 + [PY]
    obs2 = [-1] * 8 + [30] + [-1] * 7 + [31] + [-1]
    st2, _ = carry(model, st, back, obs2)
    assert st2.mem.n_used.tolist() == [3]
    assert torch.equal(st2.mem.K_x[0, 1], model.cortex.E[30]) and torch.equal(st2.mem.K_x[0, 0], model.cortex.E[31])
    assert st2.mem.V_in is st.mem.V_in and st2.mem.V_out is st.mem.V_out


def test_departure_heading_needs_the_write_flag_and_the_next_step(model):
    st = model.init_state([[10, 10]])
    st, _ = carry(model, st, [STAY], [5])
    off, _ = carry(model, st, [PX], write=False)               # write flag off on the departure step
    assert torch.all(off.mem.V_out == 0)
    late, _ = carry(model, off, [PX])                          # one step later is too late
    assert torch.all(late.mem.V_out == 0)
    stay, _ = carry(model, st, [STAY, PX])                     # a real "stay" right after: the heading stays 0
    assert torch.all(stay.mem.V_out == 0)
    cmd, _ = command(model, st, [PX], write=True)              # a commanded move is not a real move
    assert torch.all(cmd.mem.V_out == 0)
    plain = build_model(preset_config("v3.2"), 0)              # heading "off": no heading tensors at all
    s = plain.init_state([[10, 10]])
    s, _ = carry(plain, s, [STAY, PX], [5, -1])
    assert s.mem.V_in is None and s.v_in is None and s.v_out is None


def test_pfc_write_at_the_cell_it_has_just_read(model):
    """Spec v3.1 section 5, step 2b (candidate): write first, then move; the gate is void with an observation."""
    E = model.cortex.E
    st = model.init_state([[10, 10]])
    s, _ = command(model, st, [STAY], [3], w=[1])              # "stay + write": written at (10, 10)
    assert s.mem.n_used.tolist() == [1] and torch.equal(s.mem.K_x[0, 0], E[3])
    assert s.blank.item() < 1e-3 and s.n.item() < 1e-3 and model.cortex.nearest(s.x_rec).tolist() == [3]
    assert torch.all(s.mem.V_in == 0) and s.new_cell.tolist() == [-1]
    s2, _ = command(model, st, [PX], [3], w=[1])               # write and move in one step: written where it was
    assert torch.allclose(s2.mem.V_g[0, 0], st.g[0]) and decode(model, s2) == [[11, 10]]
    s3, _ = command(model, s, [STAY], [3], w=[1])              # the same symbol again: no write
    assert s3.mem is s.mem
    s4, _ = command(model, s, [STAY], [4], w=[1])              # another symbol: overwrite
    assert s4.mem.n_used.tolist() == [1] and torch.equal(s4.mem.K_x[0, 0], E[4])
    s5, _ = command(model, st, [STAY], [3], w=[0])             # gate closed
    assert s5.mem is st.mem
    s6, _ = command(model, st, [STAY], [3], w=[1], obs=5, write=False)     # an observation voids the gate
    assert s6.mem is st.mem
    s7, _ = command(model, st, [STAY], [3], w=[1], obs=5, write=True)      # only the percept is written
    assert s7.mem.n_used.tolist() == [1] and torch.equal(s7.mem.K_x[0, 0], E[5])


def test_drift_displaces_moves_but_not_jumps(model):
    st = model.init_state([[10, 10]])
    st, _ = carry(model, st, [STAY], [5])
    d = torch.tensor([[0.3, -0.2]], dtype=DT)
    s, _ = command(model, st, [PX], drift=d)
    assert torch.allclose(s.g, model.mec.encode([[11.3, 9.8]]), atol=1e-12)
    s, _ = command(model, st, [PX, JUMP], [0, 5], drift=d)
    assert torch.allclose(s.g, model.mec.encode([[10, 10]]), atol=1e-9)
    B = 1
    s, _ = step(model, IdlePFC(B, model.cortex.n_vocab), st,
                dataclasses.replace(StepInput.make(0, B, move=PY), drift=d))
    assert torch.allclose(s.g, model.mec.encode([[10.3, 10.8]]), atol=1e-12)
    lin = build_model(preset_config("v2.0"), 0)
    with pytest.raises(ValueError, match="drift"):
        step(lin, IdlePFC(1, 103), lin.init_state([[10, 10]]), dataclasses.replace(StepInput.make(0, 1), drift=d))


def test_batched_episodes_equal_single_ones(model):
    rng = np.random.default_rng(0)
    B, T = 3, 14
    starts = rng.integers(5, 50, (B, 2))
    moves = rng.integers(0, 5, (T, B))
    obs = np.where(rng.random((T, B)) < 0.4, rng.integers(0, 6, (T, B)), -1)

    def run(idx):
        st = model.init_state(starts[idx])
        pfc = IdlePFC(len(idx), model.cortex.n_vocab)
        out = []
        for t in range(T):
            st, _ = step(model, pfc, st, StepInput.make(t, len(idx), obs=torch.as_tensor(obs[t, idx]),
                                                         move=torch.as_tensor(moves[t, idx]), write=True))
            out.append(st)
        return out

    full = run(np.arange(B))
    for b in range(B):
        one = run(np.array([b]))
        for sf, so in zip(full, one):
            for k in ("g", "h", "x_rec", "n", "blank", "v_in", "v_out"):
                assert torch.allclose(getattr(sf, k)[b], getattr(so, k)[0], atol=1e-12), k
            assert sf.new_cell[b] == so.new_cell[0]
        assert torch.allclose(full[-1].mem.keys_dense()[b], one[-1].mem.keys_dense()[0], atol=1e-12)
        assert torch.equal(full[-1].mem.K_x[b], one[-1].mem.K_x[0]) and torch.equal(full[-1].mem.used[b], one[-1].mem.used[0])
        assert torch.equal(full[-1].mem.V_in[b], one[-1].mem.V_in[0]) and torch.equal(full[-1].mem.V_out[b], one[-1].mem.V_out[0])


def test_expand_and_pfc_alone(model):
    st = model.init_state([[10, 10]])
    st, _ = carry(model, st, [STAY, PX], [5, -1])
    ex = st.expand(4)
    assert ex.g.shape[0] == 4 and ex.mem.batch == 4 and ex.blank.shape == (4,) and ex.v_out.shape == (4, 2)
    s, _ = command(model, ex, [JUMP], [5])
    assert decode(model, s) == [[10, 10]] * 4

    class Recorder:
        n_neurons = 0

        def __call__(self, state, inp):
            self.seen = state
            return PFCOut(onehot_logits(torch.full((2,), PX), N_COMMANDS), torch.zeros(2, 103, dtype=DT))

    lesioned = build_model(preset_config("v3.3", lesion="pfc_alone"), 0)
    st = lesioned.init_state([[10, 10], [10, 10]])
    st, _ = carry(lesioned, st, [STAY, PX], [5, -1])
    rec = Recorder()
    inp = dataclasses.replace(StepInput.make(0, 2), query=torch.tensor([True, False]))
    new, _ = step(lesioned, rec, st, inp)
    for k in ("x_rec", "r", "n", "blank", "v_in", "v_out"):
        assert torch.all(getattr(rec.seen, k)[0] == 0), k
        assert torch.equal(getattr(rec.seen, k)[1], getattr(st, k)[1]), k
    assert torch.equal(new.g[0], st.g[0]) and decode(lesioned, new)[1] == [12, 10]     # the command moves row 1 only


def test_gru_pfc_reads_the_slot_readouts(model):
    cfg = model.cfg
    pfc = GRUPFC(cfg, model.cortex.E, token_dim=5, n_binary=2)
    assert pfc.gru.input_size == 5 + 2 * cfg.d_read + cfg.d_r + 6           # n, a_0, v_in (2), v_out (2)
    st = model.init_state([[10, 10], [20, 20]])
    st, _ = carry(model, st, [STAY, PX], [5, -1])
    torch.manual_seed(0)
    new, out = step(model, pfc, st, StepInput.make(0, 2))
    assert new.z.shape == (2, cfg.n_z) and out.y.shape == (2, cfg.n_vocab + 2) and out.pfc.w_logits is None
    no_blank = preset_config("v3.3", blank_to_pfc=False, heading="off")
    assert GRUPFC(no_blank, model.cortex.E, 5, 2).gru.input_size == 5 + 2 * cfg.d_read + cfg.d_r + 1
    lin = preset_config("v2.0")
    assert GRUPFC(lin, model.cortex.E, 5, 2).gru.input_size == 5 + 2 * lin.d_read + lin.d_r + 1
    # n enters unscaled: the input's n column equals st.n
    x = torch.cat([st.g.new_zeros(2, 5), pfc.R_p(st.x_perc), pfc.R_r(st.x_rec), st.r, st.n[:, None], st.blank[:, None],
                   st.v_in, st.v_out], dim=-1)
    torch.manual_seed(0)
    z = pfc.gru(x, x.new_zeros(2, cfg.n_z))
    z = z + cfg.noise_sigma * torch.randn_like(z)
    assert torch.allclose(z, new.z)


def test_relaxed_forward_has_finite_gradients(model):
    st = model.init_state([[10, 10], [10, 10]])
    st, _ = carry(model, st, [STAY] + [PX] * 8, [5] + [-1] * 7 + [9])
    torch.manual_seed(1)
    cmd = (torch.randn(3, 2, N_COMMANDS, dtype=DT) * 2).requires_grad_(True)
    cue = torch.randn(3, 2, model.cortex.n_vocab, dtype=DT).requires_grad_(True)
    for relaxed in (True, False):
        pfc = StubPFC(cmd, cue)
        s = st
        for t in range(3):
            s, _ = step(model, pfc, s, StepInput.make(t, 2), relaxed=relaxed)
        loss = s.x_rec.sum() + s.n.sum() + s.blank.sum() + s.v_out.sum() + s.r.sum()
        gc, gq = torch.autograd.grad(loss, (cmd, cue))
        assert torch.isfinite(gc).all() and torch.isfinite(gq).all() and gc.abs().max() > 0
