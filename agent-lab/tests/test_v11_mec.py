"""v1.1 MEC in torch: moves equal the numpy path integration, WTA equals the numpy CAN cleanup,
and the WTA's backward pass is the softmax's."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.hpc.path_integration import shift as np_shift
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.mec import MOVES, N_MOVES, move_index


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(), seed=0)


def test_encode_decode_roundtrip(model):
    grid = model.mec.grid
    pos = grid.all_positions()
    g = model.mec.encode(pos)
    assert g.shape == (grid.n_pos, 50)
    assert np.array_equal(model.mec.decode(g), np.arange(grid.n_pos))


@pytest.mark.parametrize("k", range(N_MOVES))
def test_shift_matches_numpy(model, k):
    grid = model.mec.grid
    g = model.mec.encode(grid.all_positions())
    out = model.mec.shift(g, torch.full((g.shape[0],), k))
    ref = np_shift(grid, grid.codebook(), MOVES[k]).T
    assert np.array_equal(out.numpy(), ref)
    assert torch.equal(model.mec.all_shifts(g)[:, k], out)


def test_move_index():
    assert [move_index(v) for v in MOVES] == list(range(N_MOVES))
    with pytest.raises(ValueError):
        move_index((2, 0))


def test_wta_forward_is_numpy_cleanup(model):
    rng = np.random.default_rng(0)
    u = rng.standard_normal((64, model.mec.n_g))
    out = model.mec.wta(torch.as_tensor(u), beta=30.0)
    assert np.array_equal(out.numpy(), model.mec.grid.cleanup(u.T).T)


def test_wta_backward_is_softmax(model):
    rng = np.random.default_rng(1)
    u0 = torch.as_tensor(rng.standard_normal((8, model.mec.n_g)) * 5.0)
    w = torch.as_tensor(rng.standard_normal((8, model.mec.n_g)))
    grads = []
    for relaxed in (False, True):
        u = u0.clone().requires_grad_(True)
        (w * model.mec.wta(u, beta=30.0, relaxed=relaxed)).sum().backward()
        grads.append(u.grad)
    assert torch.allclose(grads[0], grads[1], atol=1e-12)
    assert grads[0].abs().max() > 0


def test_wta_scale_is_one_constant_per_module(model):
    s = model.mec.wta_scale.numpy()
    for sl in model.mec.slices:
        assert np.all(s[sl] == s[sl][0]) and s[sl][0] > 0
    none = build_model(ModelConfig(wta_scale="none"), seed=0)
    assert torch.all(none.mec.wta_scale == 1)
