"""step() with the CA1 fields memory (memory = "fields"; model spec v3.4 sections 4 and 7), and the v3.4 config."""

import dataclasses

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.ca1_fields import FieldMemory
from hpcpfc_lab.model.config import ModelConfig, preset_config
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY, move_index
from hpcpfc_lab.model.pfc import GRUPFC, IdlePFC, StubPFC, onehot_logits
from hpcpfc_lab.model.step import StepInput, step
from hpcpfc_lab.model.v2_m0_check import refine_position
from hpcpfc_lab.tasks.m2_train import trainable
from hpcpfc_lab.tasks.route import RULES, RouteParams, make_route_batch
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_oracle import RouteOracle, RouteOraclePFC
from hpcpfc_lab.tasks.route_train import make_route_pfc
from hpcpfc_lab.tasks.seq import make_rng

PX, MX, PY, MY = (move_index(v) for v in ((1, 0), (-1, 0), (0, 1), (0, -1)))
DT = torch.float64
ROUTE = [STAY] + [PX] * 8 + [PY] * 8                           # A (10, 10) -> B (18, 10) -> C (18, 18)
OBS = [5] + [-1] * 7 + [9] + [-1] * 7 + [11]


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.4"), 0)


@pytest.fixture(scope="module")
def stored():
    return build_model(preset_config("v3.4", jump_decode="stored"), 0)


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
    """One scripted step per entry of cmds, cue cues[t]; w[t]: write gate on."""
    B, T = st.g.shape[0], len(cmds)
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


def position(model, st):
    return refine_position(model, st.g, model.mec.lattice.unflatten(model.mec.decode(st.g)).astype(float))[0]


def at(model, st, pos):
    """The readouts at an exact position, without a write (the animal is put there and stays)."""
    g = model.mec.encode(np.asarray(pos, dtype=float).reshape(-1, 2))
    return carry(model, dataclasses.replace(st, g=g, h=model.ca3.address(g), new_cell=torch.full_like(st.new_cell, -1)),
                 [STAY], write=False)[0]


def test_config_and_preset():
    c = preset_config("v3.4")
    assert (c.memory, c.ca3_code, c.mec, c.heading, c.field_readout, c.jump_decode) == (
        "fields", "lattice", "phasor", "landmark", "logistic", "centres")
    assert c == preset_config("v3.3").replace(memory="fields")     # v3.3 is a switch value of v3.4
    assert (c.ca1_cells, c.ca3_cells, c.n_hpc_scalars, c.has_ca1_layer) == (1156, 1156, 6, True)
    assert (c.slot_beta_h, c.slot_tau_h, c.slot_beta_x, c.slot_tau_x, c.tau_write) == (16.0, 0.5, 50.0, 0.5, 0.5)
    assert (c.context, c.pfc_write, c.field_conj_gain, c.field_skip_eps) == ("off", False, 0.0, 1e-6)
    assert preset_config("v3.3").ca1_cells == 512 and ModelConfig().ca1_cells == 0
    assert not ModelConfig().has_ca1_layer and preset_config("v3.3").has_ca1_layer
    for changes, msg in (({"jump_decode": "ridge"}, "not implemented yet"), ({"context": "paths"}, "not implemented"),
                         ({"context": "gain"}, "not implemented"), ({"pfc_write": True}, "not implemented"),
                         ({"context_code": "vector"}, "not implemented"), ({"field_conj_gain": 0.5}, "not implemented"),
                         ({"field_readout": "softmax"}, "unknown field_readout"),
                         ({"ca3_code": "random"}, "needs ca3_code 'lattice'"), ({"field_div_const": 0.0}, "need ")):
        with pytest.raises(ValueError, match=msg):
            preset_config("v3.4", **changes)
    with pytest.raises(ValueError, match="needs mec 'phasor'"):
        ModelConfig(memory="fields")


def test_counts_and_fixed_weights(model, stored):
    n = model_counts(model, make_route_pfc(model, 0))
    assert n["neurons"]["CA1_cells"] == 1156 and n["neurons"]["total"] == 2854          # v3.4 spec section 9
    assert n["plastic_synapses"] == {"K_x=V_x": 1156 * 128, "V_in": 2312, "V_out": 2312, "total": 1156 * 132}
    assert n["fixed"]["W_gh"] == 30 * 1156 and n["rls_state"]["total"] == 0
    # W_gh[:, i] is the grid code at cell i's field centre: W_hg's transpose times the number of waves
    assert torch.allclose(model.ca1_W_gh, 15 * model.ca3.W_hg.T, atol=1e-12)
    assert "ca1_W_gh" not in model.state_dict()                    # not saved: old checkpoints load as they are
    ns = model_counts(stored)
    assert ns["plastic_synapses"]["V_g"] == 1156 * 30 and ns["fixed"]["W_gh"] == 0


def test_initial_state_reads_the_empty_memory(model):
    st = model.init_state([[10, 10], [30, 40]])
    assert isinstance(st.mem, FieldMemory) and st.W_sh is None and st.mem.n_bound.tolist() == [0, 0]
    assert torch.all(st.x_rec == 0) and st.n.tolist() == [1, 1] and torch.all(st.blank > 0.9996)
    assert torch.all(st.v_in == 0) and torch.all(st.v_out == 0) and st.new_cell.tolist() == [-1, -1]
    assert st.mem.V_g is None


def test_blank_then_match_then_overwrite(model):
    """The read of a step precedes its write (spec section 7)."""
    st = model.init_state([[10, 10]])
    st1, _ = carry(model, st, [STAY], [5])                    # first visit: blank, then the percept is written
    assert st1.blank.item() > 0.999 and st1.n.item() == 1 and st1.new_cell.item() == int(st1.h.argmax())
    assert 11 <= st1.mem.n_bound.item() <= 13                 # the cells active at the place
    st2, _ = carry(model, st1, [STAY], [5])                   # the same object again: match, no write at all
    assert st2.blank.item() < 1e-3 and st2.n.item() < 1e-3 and st2.new_cell.tolist() == [-1]
    assert st2.mem is st1.mem and model.cortex.nearest(st2.x_rec).tolist() == [5]
    st3, _ = carry(model, st2, [STAY], [7])                   # another object: mismatch, then overwritten
    assert st3.blank.item() < 1e-3 and st3.n.item() > 0.8 and model.cortex.nearest(st3.x_rec).tolist() == [5]
    assert st3.new_cell.tolist() == [-1] and st3.mem.V_in is st1.mem.V_in
    st4, _ = carry(model, st3, [STAY])                        # no observation: reads back the new content
    assert model.cortex.nearest(st4.x_rec).tolist() == [7] and st4.mem is st3.mem
    assert abs(st4.x_rec.norm().item() - (1 - st4.blank.item())) < 1e-12
    st5, _ = carry(model, st2, [STAY], [9], write=False)      # write flag off: mismatch seen, nothing written
    assert st5.n.item() > 0.8 and st5.mem is st2.mem


def test_one_landmark_reads_as_the_slot_layer(model):
    """Near a single landmark the raw strength s is the slot layer's position score, so the passed weight b equals
    the slot cell's weight (spec 4.2): 1.00, 1.00, 0.97, 0.57, 0.02 at 0 .. 4 cells."""
    slots = build_model(preset_config("v3.3"), 0)
    out = []
    for m in (model, slots):
        st = m.init_state([[20, 30]])
        st, _ = carry(m, st, [STAY], [5])
        _, states = carry(m, st, [STAY, PX, PX, PX, PX])
        out.append(states)
    w = [1 - s.blank.item() for s in out[0]]
    assert np.allclose(w, [1.00, 1.00, 0.97, 0.57, 0.02], atol=0.012)
    for f, s in zip(*out):
        assert abs(f.blank.item() - s.blank.item()) < 1e-9 and torch.allclose(f.x_rec, s.x_rec, atol=1e-9)
        assert abs(f.n.item() - s.n.item()) < 1e-9 and torch.equal(f.r, s.r) and torch.equal(f.g, s.g)


def test_real_move_equals_one_hot_command_bitwise(model):
    st = model.init_state([[10, 10], [40, 22]])
    moves = [PX, PX, PY, MX, MY, PY, STAY, PX]
    _, real = carry(model, st, moves)
    _, cmd = command(model, st, moves)
    for a, (b, _) in zip(real, cmd):
        assert torch.equal(a.g, b.g) and torch.equal(a.h, b.h)


def test_jump_lands_near_the_landmark_and_stays_on_a_miss(model, stored):
    places = {5: [10, 10], 9: [18, 10], 11: [18, 18]}
    for m, tol in ((model, 0.1), (stored, 1e-9)):
        st = m.init_state([[10, 10]])
        st, _ = carry(m, st, ROUTE, OBS)
        for item, pos in places.items():
            s, ((_, out),) = command(m, st, [JUMP], [item])
            assert np.linalg.norm(position(m, s)[0] - pos) < tol
            assert s.n.item() < 1e-2 and s.blank.item() < 1e-3 and m.cortex.nearest(s.x_rec).tolist() == [item]
            k = at(m, st, pos).h[0]
            assert out.a_jump.shape == (1, 1157) and out.a_jump[0, 0] < 1e-6
            assert torch.allclose(out.a_jump[0, 1:], k / k.sum(), atol=1e-6)      # the landmark's own pattern
        s, ((_, out),) = command(m, st, [JUMP], [40])                             # an item that was never stored
        assert out.a_jump[0, 0] > 0.999 and torch.allclose(s.g, st.g, atol=1e-5)
    # the default lands with the same small offset on every landmark (the fields' lattice is shifted by 0.25)
    st = model.init_state([[10, 10]])
    st, _ = carry(model, st, ROUTE, OBS)
    offs = np.array([position(model, command(model, st, [JUMP], [i])[0])[0] - p for i, p in places.items()])
    assert np.allclose(offs, offs[0], atol=1e-3) and 0.03 < np.linalg.norm(offs[0]) < 0.1
    # a jump from an empty memory stays, and moves after a jump are exact
    empty = model.init_state([[30, 30]])
    s, ((_, out),) = command(model, empty, [JUMP], [5])
    assert out.a_jump[0, 0] == 1 and torch.allclose(s.g, empty.g, atol=1e-12)
    a, _ = command(model, st, [JUMP], [5])
    b, _ = command(model, a, [PX, PX, PY])
    assert np.allclose(position(model, b) - position(model, a), [[2, 1]], atol=1e-9)


def test_headings_are_written_once_and_read_back(model):
    """Spec 4.4: entry heading where a percept write creates a memory, departure heading from the next step's real
    move, then fixed."""
    st = model.init_state([[10, 10]])
    st, _ = carry(model, st, ROUTE, OBS)
    want = {(10, 10): ([0, 0], [1, 0]), (18, 10): ([1, 0], [0, 1]), (18, 18): ([0, 1], [0, 0])}
    for pos, (v_in, v_out) in want.items():
        s = at(model, st, pos)
        b = 1 - s.blank.item()
        assert b > 0.999 and torch.allclose(s.v_in, b * torch.tensor([v_in], dtype=DT), atol=1e-12)
        assert torch.allclose(s.v_out, b * torch.tensor([v_out], dtype=DT), atol=1e-12)
    s, _ = command(model, st, [JUMP], [9])                         # read after a jump: the same to 1e-3
    assert torch.allclose(s.v_in, torch.tensor([[1.0, 0.0]], dtype=DT), atol=2e-3)
    assert torch.allclose(s.v_out, torch.tensor([[0.0, 1.0]], dtype=DT), atol=2e-3)
    s, _ = command(model, st, [JUMP, PX, PX, PX, PX], [9, 0, 0, 0, 0])     # 4 cells off: nothing to read
    assert s.v_in.norm() < 0.05 and s.v_out.norm() < 0.05 and s.blank > 0.95
    # the step right after C was created is its departure step
    gone, _ = carry(model, st, [MY])
    assert torch.allclose(at(model, gone, (18, 18)).v_out, torch.tensor([[0.0, -1.0]], dtype=DT), atol=1e-3)
    # after one "stay", passing A, B, C again in other directions, with other objects and the write flag on,
    # leaves the headings; the contents are the new ones
    back = [STAY] + [MY] * 8 + [MX] * 8 + [PY]
    obs2 = [-1] * 8 + [30] + [-1] * 7 + [31] + [-1]
    st2, _ = carry(model, st, back, obs2)
    assert st2.mem.V_in is st.mem.V_in and st2.mem.V_out is st.mem.V_out
    assert model.cortex.nearest(at(model, st2, (18, 10)).x_rec).tolist() == [30]
    assert model.cortex.nearest(at(model, st2, (10, 10)).x_rec).tolist() == [31]
    assert torch.equal(st2.mem.n_bound, st.mem.n_bound)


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
    plain = build_model(preset_config("v3.4", heading="off"), 0)   # heading "off": no heading tensors at all
    s = plain.init_state([[10, 10]])
    s, _ = carry(plain, s, [STAY, PX], [5, -1])
    assert s.mem.V_in is None and s.v_in is None and s.v_out is None and plain.cfg.n_hpc_scalars == 2


def test_pfc_write_at_the_place_it_has_just_read(model, stored):
    """Spec section 7, step 2b: write first, then move; the gate is void with an observation; no heading."""
    st = model.init_state([[10, 10]])
    s, _ = command(model, st, [STAY], [3], w=[1])              # "stay + write": written at (10, 10)
    assert s.blank.item() < 1e-3 and s.n.item() < 1e-3 and model.cortex.nearest(s.x_rec).tolist() == [3]
    assert torch.all(s.mem.V_in == 0) and s.new_cell.tolist() == [-1]
    s2, _ = command(model, st, [PX], [3], w=[1])               # write and move in one step: written where it was
    assert torch.equal(s2.mem.K_x, s.mem.K_x) and np.allclose(position(model, s2), [[11, 10]], atol=1e-9)
    s3, _ = command(model, s, [STAY], [3], w=[1])              # the same symbol again: no write
    assert s3.mem is s.mem
    s4, _ = command(model, s, [STAY], [4], w=[1])              # another symbol: overwritten in one step
    assert model.cortex.nearest(s4.x_rec).tolist() == [4] and s4.n.item() < 1e-3
    assert torch.equal(s4.mem.n_bound, s.mem.n_bound)
    s5, _ = command(model, st, [STAY], [3], w=[0])             # gate closed
    assert s5.mem is st.mem
    s6, _ = command(model, st, [STAY], [3], w=[1], obs=5, write=False)     # an observation voids the gate
    assert s6.mem is st.mem
    s7, _ = command(model, st, [STAY], [3], w=[1], obs=5, write=True)      # only the percept is written
    assert model.cortex.nearest(at(model, s7, (10, 10)).x_rec).tolist() == [5]
    # with stored grid codes PFC's write stores the place too: a jump finds it exactly
    t0 = stored.init_state([[10, 10]])
    t1, _ = command(stored, t0, [PX, PX], [3, 0], w=[1, 0])
    t2, _ = command(stored, t1, [JUMP], [3])
    assert np.allclose(position(stored, t2), [[10, 10]], atol=1e-9)


def test_drift_displaces_moves_but_not_jumps(model):
    st = model.init_state([[10, 10]])
    st, _ = carry(model, st, [STAY], [5])
    d = torch.tensor([[0.3, -0.2]], dtype=DT)
    s, _ = command(model, st, [PX], drift=d)
    assert torch.allclose(s.g, model.mec.encode([[11.3, 9.8]]), atol=1e-12)
    j0, _ = command(model, s, [JUMP], [5])
    j1, _ = command(model, s, [JUMP], [5], drift=d)
    assert torch.equal(j0.g, j1.g)


def test_pfc_alone_lesion_reads_nothing_and_does_not_move(model):
    lesioned = build_model(preset_config("v3.4", lesion="pfc_alone"), 0)
    st = lesioned.init_state([[10, 10]])
    st, _ = carry(lesioned, st, ROUTE, OBS)
    seen = {}

    class Spy:
        n_neurons = 0

        def __call__(self, state, inp):
            seen.update(x_rec=state.x_rec, r=state.r, n=state.n, blank=state.blank, v_in=state.v_in)
            return StubPFC(onehot_logits(torch.tensor([[JUMP]]), N_COMMANDS),
                           onehot_logits(torch.tensor([[5]]), lesioned.cortex.n_vocab))(state, StepInput.make(0, 1))

    s, _ = step(lesioned, Spy(), st, StepInput.make(0, 1, query=True))
    assert all(torch.all(v == 0) for v in seen.values()) and torch.equal(s.g, st.g)


def test_gru_pfc_reads_the_same_inputs_and_checkpoints_fit(model):
    """PFC's inputs are v3.3's, so a v3.3 checkpoint's parameters fit the v3.4 model one to one."""
    slots = build_model(preset_config("v3.3", n_a=16), 0)
    pf, ps = make_route_pfc(model, 0), make_route_pfc(slots, 0)
    names_f = {n: tuple(p.shape) for n, p in trainable(model, pf)}
    names_s = {n: tuple(p.shape) for n, p in trainable(slots, ps)}
    assert names_f == names_s
    assert isinstance(pf, GRUPFC) and pf.gru.weight_ih.shape[1] == ps.gru.weight_ih.shape[1]
    st = model.init_state([[10, 10], [20, 20]])
    torch.manual_seed(0)
    st, out = step(model, pf, st, StepInput.make(0, 2, obs=torch.tensor([5, 6]), move=STAY, write=True))
    assert out.y.shape == (2, 103) and st.z.shape == (2, 128) and out.a is None and out.s.shape == (2,)


@pytest.mark.parametrize("decode", ["centres", "stored"])
def test_scripted_controller_is_right_on_every_rule(decode):
    """A small version of check D: the route controllers through the complete step() on the fields memory."""
    m = build_model(preset_config("v3.4", jump_decode=decode), 0)
    rp = RouteParams()
    E = m.cortex.E.numpy()
    with torch.no_grad():
        for i, rule in enumerate(RULES):
            b = make_route_batch(rule, 6, 2 if rule == "B0" else 5, 8, make_rng(0, 340, i), m.cfg.n_items, rp,
                                 "train", "train", E)
            orc = RouteOracle(b, m)
            _, sc = run_and_score(m, RouteOraclePFC(m, orc), b)
            assert sc["episode_acc"] == 1.0, rule
            assert orc.n_off.sum() == 0 and orc.n_lost.sum() == 0 and not orc.stuck.any(), rule
