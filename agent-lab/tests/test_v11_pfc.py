"""The GRU PFC (spec 3.7): inputs from last step's readouts, heads bound to E, noise switch, the step() interface,
and the task token of mixed batches."""

import dataclasses

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.model.mec import N_COMMANDS
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.model.step import StepInput, step
from hpcpfc_lab.tasks.mixed import K_INDEX, RULE_OFFSET, TOKEN_DIM, token_array
from hpcpfc_lab.tasks.seq import BINARY, PHASES, RULES, make_batch, make_rng


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(), seed=0)


def _pfc(model, **changes):
    torch.manual_seed(0)
    return GRUPFC(model.cfg.replace(**changes), model.cortex.E, TOKEN_DIM, len(BINARY))


def _state(model, B=3):
    rng = np.random.default_rng(0)
    st = model.init_state(np.stack([rng.integers(0, 60, B), rng.integers(0, 60, B)], axis=1))
    return dataclasses.replace(st, x_perc=model.cortex.E[:B], n=torch.full((B,), 0.02, dtype=torch.float64))


def test_shapes_and_tied_heads(model):
    pfc = _pfc(model)
    st = _state(model)
    out = pfc(st, StepInput.make(0, 3, token=torch.zeros(3, TOKEN_DIM, dtype=torch.float64)))
    V3 = model.cortex.n_vocab
    assert out.cmd_logits.shape == (3, N_COMMANDS)
    assert out.cue_logits.shape == (3, V3)
    assert out.y.shape == (3, V3 + len(BINARY))
    assert out.z.shape == (3, model.cfg.n_z)
    E = model.cortex.E
    beta = model.cfg.head_beta
    assert torch.allclose(out.cue_logits, beta * pfc.U_c(out.z) @ E.T)
    assert torch.allclose(out.y[:, :V3], beta * pfc.U_y(out.z) @ E.T)
    assert torch.allclose(out.y[:, V3:], pfc.W_y(out.z))
    # a new object is scored by the same map: its logit depends on its embedding only
    assert "E" not in dict(pfc.named_parameters()) and "E" not in pfc.state_dict()


def test_untied_heads(model):
    pfc = _pfc(model, tie_item_heads=False)
    out = pfc(_state(model), StepInput.make(0, 3))
    assert pfc.U_c.weight.shape == (model.cortex.n_vocab, model.cfg.n_z)
    assert out.cue_logits.shape == (3, model.cortex.n_vocab)


def test_noise_switch(model):
    st, inp = _state(model), StepInput.make(0, 3)
    quiet = _pfc(model, noise_sigma=0.0)
    assert torch.equal(quiet(st, inp).z, quiet(st, inp).z)
    noisy = _pfc(model, noise_sigma=0.05)
    d = (noisy(st, inp).z - quiet(st, inp).z).detach()     # same initial weights (same torch seed)
    assert 0.02 < float(d.std()) < 0.08


def test_reads_last_step_readouts_and_carries_z(model):
    pfc = _pfc(model, noise_sigma=0.0)
    st = _state(model)
    inp = StepInput.make(0, 3)
    z1 = pfc(st, inp).z
    for field in ("x_perc", "x_rec", "r", "n"):
        v = getattr(st, field)
        st2 = dataclasses.replace(st, **{field: v + 1.0})
        assert not torch.allclose(pfc(st2, inp).z, z1), field
    # step() stores z in the next state and the next call starts from it
    st1, _ = step(model, pfc, st, StepInput.make(0, 3, move=4))
    assert torch.equal(st1.z, z1)
    z2 = pfc(st1, inp).z
    assert torch.allclose(z2, pfc.gru(torch.cat([torch.zeros(3, TOKEN_DIM, dtype=torch.float64),
                                                 pfc.R_p(st1.x_perc), pfc.R_r(st1.x_rec), st1.r,
                                                 model.cfg.n_scale * st1.n.unsqueeze(-1)], dim=-1), z1))


def test_counts_include_pfc(model):
    pfc = _pfc(model)
    c = model_counts(model, pfc)
    assert c["neurons"]["PFC"] == model.cfg.n_z
    n_pfc = sum(p.numel() for p in pfc.parameters())
    assert c["parameters"]["total"] == n_pfc + model.exit1.weight.numel()


def test_token_array():
    b = make_batch("A3", 5, 3, 4, make_rng(0, 99), 100, 60, (0, 30), (0, 80))
    tok = token_array(b, 24)
    assert tok.shape == (b.T, b.B, TOKEN_DIM)
    assert (tok[:b.L + 2, :, PHASES.index("study")] == 1).all()
    assert (tok[b.L + 2:b.t_query, :, PHASES.index("delay")] == 1).all()
    assert (tok[b.t_query:, :, PHASES.index("query")] == 1).all()
    assert (tok[:b.t_query, :, RULE_OFFSET:] == 0).all()                 # the rule and k only in the query phase
    assert (tok[b.t_query:, :, RULE_OFFSET + RULES.index("A3")] == 1).all()
    assert np.allclose(tok[b.t_query:, :, K_INDEX], b.k / 24)
    assert (tok.sum(axis=-1)[:b.t_query] == 1).all()
