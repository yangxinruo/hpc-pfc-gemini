"""v2.0 phasor MEC (model.mec_phasor) and its CA3 / fixed weights (model.build), behind step()."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import PhasorFixed, build_model, draw_fixed, draw_seed
from hpcpfc_lab.model.config import ModelConfig, model_config_from_dict
from hpcpfc_lab.model.mec import JUMP, MOVES, N_COMMANDS, N_MOVES, STAY
from hpcpfc_lab.model.mec_phasor import PlaneLattice, wave_vectors
from hpcpfc_lab.model.pfc import StubPFC, onehot_logits
from hpcpfc_lab.model.st import st_onehot
from hpcpfc_lab.model.step import HPCModel, StepInput, step

CFG = ModelConfig(mec="phasor")


@pytest.fixture(scope="module")
def model():
    return build_model(CFG, seed=0)


def test_wave_vectors_hexagonal():
    K = wave_vectors((8.0, 16.0))
    assert K.shape == (6, 2)
    assert np.allclose(np.linalg.norm(K[:3], axis=1), 4 * np.pi / (np.sqrt(3) * 8))
    assert np.allclose(K[2], K[1] - K[0])            # 120 deg = 60 deg - 0 deg
    # the grid's lattice vectors (length lambda, at 30 and 90 deg) change every phase by a multiple of 2 pi
    lam = 8.0
    for b in (lam * np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)]), lam * np.array([0.0, 1.0])):
        ph = K[:3] @ b / (2 * np.pi)
        assert np.allclose(ph, np.round(ph), atol=1e-12)


def test_config_and_build(model):
    with pytest.raises(ValueError):
        ModelConfig(mec="bump")
    with pytest.raises(ValueError):
        ModelConfig(mec="phasor", phasor_active=0.0)
    assert ModelConfig().mec == "onehot"
    cfg = model_config_from_dict({"mec": "phasor", "phasor_periods": [5.7, 8, 11.3, 16, 22.6, 32]})
    assert cfg.phasor_periods[0] == 5.7
    fixed, E = draw_seed(CFG, 0)
    assert isinstance(fixed, PhasorFixed) and fixed.W_hg.shape == (400, 30) and fixed.W_gh.shape == (30, 400)
    assert E.shape == (103, 128)
    fixed2, E2 = draw_seed(CFG, 0)
    assert np.array_equal(fixed.W_hg, fixed2.W_hg) and np.array_equal(E, E2)
    assert model.mec.n_g == 30 and model.ca3.n_h == 400
    # theta puts phasor_active of all (position, cell) pre-activations above threshold
    H = model.ca3.address(model.mec.encode(model.mec.lattice.all_positions()))
    assert abs(float((H > 0).double().mean()) - CFG.phasor_active) < 1e-3
    with pytest.raises(ValueError):
        HPCModel(CFG, draw_fixed(ModelConfig(), np.random.default_rng(0)), E)
    with pytest.raises(ValueError):
        HPCModel(ModelConfig(), fixed, E)


def test_lattice():
    lat = PlaneLattice(60)
    pos = lat.all_positions()
    assert pos.shape == (3600, 2) and np.array_equal(lat.flatten(pos), np.arange(3600))
    assert np.array_equal(pos[61], [1, 1])
    with pytest.raises(ValueError):
        lat.flatten([[60, 0]])
    with pytest.raises(ValueError):
        lat.flatten([[-1, 3]])


def test_encode_decode(model):
    mec = model.mec
    pos = mec.lattice.all_positions()
    g = mec.encode(pos)
    pairs = g.view(len(pos), -1, 2)
    assert torch.allclose(pairs.norm(dim=-1), torch.ones(1, dtype=g.dtype))
    assert np.array_equal(mec.decode(g), np.arange(3600))
    # off-lattice positions decode to the nearest lattice point
    rng = np.random.default_rng(1)
    p = rng.integers(1, 59, (200, 2)) + rng.uniform(-0.3, 0.3, (200, 2))
    assert np.array_equal(mec.decode(mec.encode(p)), mec.lattice.flatten(np.round(p).astype(int)))
    assert not hasattr(mec, "grid") and not hasattr(mec, "all_shifts")   # one-hot-only paths fail loudly


def test_shift_rotates_exactly(model):
    mec = model.mec
    rng = np.random.default_rng(2)
    p = rng.uniform(-10, 70, (50, 2))
    g = mec.encode(p)
    for k, v in enumerate(MOVES):
        moved = mec.shift(g, torch.full((50,), k))
        assert torch.allclose(moved, mec.encode(p + np.array(v)), atol=1e-12, rtol=0)
    assert torch.equal(mec.shift(g, torch.full((50,), STAY)), g)


def test_move_one_hot_equals_shift_bitwise(model):
    mec = model.mec
    rng = np.random.default_rng(3)
    g = mec.encode(rng.uniform(0, 60, (20, 2)))
    for k in range(N_MOVES):
        p = torch.nn.functional.one_hot(torch.full((20,), k), N_MOVES).double()
        assert torch.equal(mec.move(g, p), mec.shift(g, torch.full((20,), k)))
    # the straight-through one-hot of a command (forward exactly one-hot)
    logits = torch.tensor(rng.standard_normal((20, N_COMMANDS)), requires_grad=True)
    cmd = st_onehot(logits)
    idx = logits.argmax(-1)
    out = mec.move(g, cmd[:, :N_MOVES])
    moved = idx < N_MOVES
    assert torch.equal(out[moved], mec.shift(g, idx.clamp(max=N_MOVES - 1))[moved])
    assert torch.equal(out[~moved], torch.zeros_like(out[~moved]))   # jump: no move part


def test_soft_move_mixes_velocities(model):
    """(sum_k p_k) R(sum_k p_k v_k) g: a soft command moves by the mean velocity, scaled by the move mass."""
    mec = model.mec
    rng = np.random.default_rng(4)
    pos = rng.uniform(5, 55, (30, 2))
    p = rng.dirichlet(np.ones(N_MOVES), 30) * rng.uniform(0.2, 1.0, (30, 1))
    v = p @ np.asarray(MOVES, dtype=float)
    out = mec.move(mec.encode(pos), torch.as_tensor(p))
    want = torch.as_tensor(p.sum(1, keepdims=True)) * mec.encode(pos + v)
    assert torch.allclose(out, want, atol=1e-12, rtol=0)


def test_move_gradient_is_the_rotation_derivative(model):
    mec = model.mec
    rng = np.random.default_rng(5)
    g = mec.encode(rng.uniform(5, 55, (3, 2)))
    p0 = torch.as_tensor(rng.dirichlet(np.ones(N_MOVES), 3))
    w = torch.as_tensor(rng.standard_normal((3, mec.n_g)))
    p = p0.clone().requires_grad_(True)
    (w * mec.move(g, p)).sum().backward()
    eps = 1e-6
    fd = torch.zeros_like(p0)
    for idx in np.ndindex(*p0.shape):
        a, b = p0.clone(), p0.clone()
        a[idx] += eps
        b[idx] -= eps
        fd[idx] = ((w * mec.move(g, a)).sum() - (w * mec.move(g, b)).sum()) / (2 * eps)
    assert torch.allclose(p.grad, fd, atol=1e-8)


def test_jump_normalizes_pairs(model):
    mec = model.mec
    rng = np.random.default_rng(6)
    g = mec.encode(rng.uniform(0, 60, (10, 2)))
    scale = torch.as_tensor(rng.uniform(0.1, 5, (10, mec.n_pairs))).repeat_interleave(2, dim=1)
    assert torch.allclose(mec.jump(g * scale), g, atol=1e-14)
    u = torch.zeros(2, mec.n_g, requires_grad=True)
    out = mec.jump(u)
    out.sum().backward()
    assert torch.all(out == 0) and torch.all(torch.isfinite(u.grad))


def test_path_integration_through_step(model):
    """1000 real moves and 1000 commanded moves through step() stay on the code of the true position."""
    rng = np.random.default_rng(7)
    B, T = 4, 1000
    pos = rng.integers(20, 40, (B, 2))
    st_real = st_cmd = model.init_state(pos)
    moves = rng.integers(0, N_MOVES, (T, B))
    cmd = StubPFC(onehot_logits(torch.as_tensor(moves), N_COMMANDS, 3.0), torch.zeros(T, B, 103, dtype=torch.float64))
    idle = StubPFC(torch.zeros(T, B, N_COMMANDS, dtype=torch.float64), torch.zeros(T, B, 103, dtype=torch.float64))
    true = pos.astype(float)
    err = 0.0
    for t in range(T):
        true = true + np.asarray(MOVES)[moves[t]]
        st_real, _ = step(model, idle, st_real, StepInput.make(t, B, move=torch.as_tensor(moves[t])))
        st_cmd, _ = step(model, cmd, st_cmd, StepInput.make(t, B))
        want = model.mec.encode(true)
        err = max(err, float((st_real.g - want).abs().max()), float((st_cmd.g - want).abs().max()))
    assert err < 1e-10
    assert torch.equal(st_real.g, st_cmd.g)


def test_jump_through_step_lands_on_bound_cells(model):
    """Study a 5 x 5 room; most bound items jump back to their own cell (v2-M0 check 5 measures the rest)."""
    from hpcpfc_lab.model.m0_check import query, study
    from hpcpfc_lab.hpc.routes import snake_2d

    objs = np.random.default_rng(8).permutation(100)[:25]
    st, _ = study(model, [[20, 30]], 5, objs[None])
    (stj, out), = query(model, st.expand(25), np.full((1, 25), JUMP), objs[None])
    target = model.mec.lattice.flatten(snake_2d(5, (20, 30)))
    assert np.mean(model.mec.decode(stj.g) == target) > 0.7
    pairs = stj.g.view(25, -1, 2).norm(dim=-1)
    assert torch.allclose(pairs, torch.ones(1, dtype=pairs.dtype))
