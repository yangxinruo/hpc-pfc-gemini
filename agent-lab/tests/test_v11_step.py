"""v1.1 step(): the order of the spec's pseudo-code, writes, real moves vs commands, batch
independence, straight-through outputs, S layers and the config."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig, model_config_from_dict
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.m0_check import query, room_routes, study
from hpcpfc_lab.model.mec import JUMP, MOVES, N_COMMANDS, STAY
from hpcpfc_lab.model.pfc import IdlePFC, StubPFC, onehot_logits
from hpcpfc_lab.model.st import st_onehot
from hpcpfc_lab.model.step import StepInput, step


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(), seed=0)


def _objects(rng, R, L, n_items=100):
    return np.stack([rng.permutation(n_items)[:L] for _ in range(R)])


def test_st_onehot_forward_exact_backward_softmax():
    rng = np.random.default_rng(0)
    logits = torch.tensor(rng.standard_normal((5, 7)), requires_grad=True)
    out = st_onehot(logits)
    assert torch.equal(out.detach(), torch.nn.functional.one_hot(logits.argmax(-1), 7).double())
    w = torch.as_tensor(rng.standard_normal((5, 7)))
    (w * out).sum().backward()
    g_st = logits.grad.clone()
    logits.grad = None
    (w * st_onehot(logits, relaxed=True)).sum().backward()
    assert torch.allclose(g_st, logits.grad)


def test_cortex(model):
    cx = model.cortex
    assert cx.E.shape == (103, 128)
    assert torch.allclose(cx.E.norm(dim=1), torch.ones(103, dtype=cx.E.dtype))
    assert special_tokens(100) == {"BEGIN": 100, "END": 101, "FLOOR": 102}
    x = cx.perc(torch.tensor([3, -1]))
    assert torch.equal(x[0], cx.E[3]) and torch.all(x[1] == 0)
    assert torch.allclose(cx.clean(cx.E[:10]), cx.E[:10], atol=1e-6)
    assert torch.equal(cx.nearest(cx.E), torch.arange(103))


def test_study_writes_only_observed_items(model):
    """Writes happen where an item is observed and write is on; a display-only item writes nothing."""
    B = 3
    st = model.init_state(np.zeros((B, 2), dtype=int))
    pfc = IdlePFC(B, 103)
    inp = StepInput(0, obs=torch.tensor([5, 5, -1]), move=torch.full((B,), STAY), write=torch.tensor([True, False, True]))
    st1, out = step(model, pfc, st, inp)
    assert torch.all(out.s_hat == 0)                                  # prediction before the write
    assert st1.W_sh.W[0].abs().sum() > 0
    assert torch.equal(st1.W_sh.W[1], st.W_sh.W[1]) and torch.equal(st1.W_sh.W[2], st.W_sh.W[2])
    assert torch.equal(st1.W_hs.W[1], st.W_hs.W[1])
    s_hat = model.recall_at(st1, st1.g)
    assert torch.allclose(s_hat[0], model.cortex.E[5], atol=1e-3)     # ridge with delta = 0.01


def test_real_move_overrides_command_and_commands_move(model):
    B = len(MOVES)
    start = np.full((B, 2), 7)
    st = model.init_state(start)
    cmd = onehot_logits(torch.arange(B), N_COMMANDS)[None]              # command k for element k
    pfc = StubPFC(cmd, torch.zeros(1, B, 103, dtype=torch.float64))
    st_cmd, _ = step(model, pfc, st, StepInput.make(0, B))
    st_real, _ = step(model, pfc, st, StepInput.make(0, B, move=0))     # all real +x
    grid = model.mec.grid
    assert np.array_equal(model.mec.decode(st_cmd.g), grid.flatten(start + np.array(MOVES)))
    assert np.array_equal(model.mec.decode(st_real.g), grid.flatten(start + np.array([1, 0])))
    mixed = StepInput(0, obs=torch.full((B,), -1), move=torch.tensor([-1, 2, -1, -1, -1]),
                      write=torch.zeros(B, dtype=torch.bool))
    st_mix, _ = step(model, pfc, st, mixed)
    exp = start + np.array(MOVES)
    exp[1] = start[1] + np.array(MOVES[2])
    assert np.array_equal(model.mec.decode(st_mix.g), grid.flatten(exp))
    assert torch.equal(st_mix.g.sum(dim=1), torch.full((B,), 3.0, dtype=st_mix.g.dtype))   # legal states


def test_jump_and_mismatch_after_study(model):
    rng = np.random.default_rng(1)
    side = 6
    lower = np.array([[20, 41]])
    objs = _objects(rng, 1, side * side)
    st, tr = study(model, lower, side, objs)
    assert torch.equal(tr.g[0], model.mec.encode(room_routes(lower, side)[0]))
    L = side * side
    (st_j, out), = query(model, st.expand(L), np.full((1, L), JUMP), objs)
    target = model.mec.grid.flatten(room_routes(lower, side)[0])
    assert np.array_equal(model.mec.decode(st_j.g), target)
    assert st_j.n.max() < 1e-8                                       # x = x_cue (no observation)
    assert torch.allclose(st_j.x_rec, model.cortex.E[torch.as_tensor(objs[0])], atol=1e-6)


def test_batch_elements_are_independent(model):
    rng = np.random.default_rng(2)
    side = 4
    lowers = rng.integers(0, 60, (3, 2))
    objs = _objects(rng, 3, side * side)
    st_all, tr_all = study(model, lowers, side, objs)
    for b in range(3):
        st_b, tr_b = study(model, lowers[b:b + 1], side, objs[b:b + 1])
        assert torch.allclose(st_all.W_sh.W[b], st_b.W_sh.W[0], atol=1e-12)
        assert torch.allclose(st_all.W_hs.W[b], st_b.W_hs.W[0], atol=1e-12)
        assert torch.equal(tr_all.g[b], tr_b.g[0])


def test_episode_reset_and_parameters(model):
    st = model.init_state(np.zeros((2, 2), dtype=int))
    assert torch.all(st.W_sh.W == 0) and torch.all(st.W_hs.W == 0)
    assert torch.allclose(st.W_sh.P[0], torch.eye(400, dtype=torch.float64) / 0.01)
    assert [n for n, _ in model.named_parameters()] == ["exit1.weight"]
    assert all(not b.requires_grad for b in model.buffers())
    assert st.r.shape == (2, 16)


def test_hebbian_model_has_no_P():
    m = build_model(ModelConfig(write_rule="hebb"), seed=0)
    st = m.init_state(np.zeros((1, 2), dtype=int))
    assert st.W_sh.P is None and st.W_hs.P is None
    assert model_counts(m)["rls_state"]["total"] == 0


def test_counts(model):
    c = model_counts(model)
    assert c["neurons"]["total"] == 3 * 128 + 50 + 400 + 2 * 128
    assert c["plastic_synapses"]["total"] == 2 * 128 * 400
    assert c["parameters"]["total"] == 16 * 400
    assert c["rls_state"] == {"P_h": 160000, "P_s": 16384, "total": 176384}


def test_config_from_dict_and_validation(tmp_path):
    cfg = model_config_from_dict({"_doc": "x", "n_s": 64, "periods": [3, 4, 5]})
    assert cfg.n_s == 64 and cfg.periods == (3, 4, 5) and cfg.n_vocab == 103
    with pytest.raises(ValueError):
        model_config_from_dict({"nope": 1})
    for bad in ({"write_rule": "x"}, {"wta_scale": "x"}, {"dtype": "x"}, {"dim": 1}):
        with pytest.raises(ValueError):
            ModelConfig(**bad)
    raw = json.loads((Path(__file__).parents[1] / "configs/v11/m0_torus2d.json").read_text())
    assert dataclasses.asdict(model_config_from_dict(raw["model"])) == dataclasses.asdict(ModelConfig())


def test_blank_on_new_addresses():
    """blank_tau (M3 training): x_rec = 0 where the address was never written (read before the step's write), the
    recall itself on a written address; without it nu is not computed and x_rec is the recall everywhere."""
    on = build_model(ModelConfig(blank_tau=0.05), seed=0)
    off = build_model(ModelConfig(), seed=0)
    B, east, west = 2, MOVES.index((1, 0)), MOVES.index((-1, 0))
    outs = {}
    for name, m in (("on", on), ("off", off)):
        st = m.init_state(np.zeros((B, 2), dtype=int))
        pfc = IdlePFC(B, 103)
        rows = []
        # step 0: stay and see item 3 (address (0, 0) is new when read); step 1: east, see 4; step 2: back west
        for t, (mv, obs) in enumerate(((STAY, 3), (east, 4), (west, -1))):
            st, out = step(m, pfc, st, StepInput.make(t, B, obs=obs, move=mv, write=True))
            rows.append((st.x_rec.clone(), out.nu))
        outs[name] = rows
    (x0, nu0), (x1, nu1), (x2, nu2) = outs["on"]
    assert torch.all(x0 == 0) and torch.all(x1 == 0)            # both read before their write
    assert (nu0 > 0.99).all() and (nu1 > 0.05).all() and (nu2 < 1e-3).all()
    assert torch.allclose(x2, on.cortex.E[3].expand(B, -1), atol=1e-3)
    assert torch.equal(x2, outs["off"][2][0])                    # a written address: the same recall
    assert all(nu is None for _, nu in outs["off"])
    assert not torch.all(outs["off"][1][0] == 0)                 # without BLANK: a blend of what was written


def test_blank_needs_rls():
    with pytest.raises(ValueError):
        ModelConfig(write_rule="hebb", blank_tau=0.05)
    with pytest.raises(ValueError):
        ModelConfig(blank_tau=0.0)
