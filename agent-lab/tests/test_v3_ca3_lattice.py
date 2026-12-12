"""Place-cell CA3 (ModelConfig.ca3_code = "lattice"; model spec v3.2 section 3, v3.3 section 3), the v3 config fields
and the version presets."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model, draw_seed, lattice_centres
from hpcpfc_lab.model.config import PRESETS, SWITCHES, ModelConfig, lattice_axis, preset_config
from hpcpfc_lab.model.mec_phasor import phasor_code, wave_vectors


def test_presets_and_unchanged_defaults():
    base = ModelConfig()
    assert (base.mec, base.memory, base.ca3_code) == ("onehot", "linear", "random")
    assert base.phasor_periods == (8.0, 11.3, 16.0, 22.6, 32.0) and base.n_h == 400
    assert preset_config("v1.2") == base and preset_config("v2.0") == ModelConfig(mec="phasor")
    v33, v32, v31 = preset_config("v3.3"), preset_config("v3.2"), preset_config("v3.1")
    assert v33.phasor_periods == (16.0, 22.6, 32.0, 45.2, 64.0) and v33.ca3_margin == 4.0
    assert (v33.slot_beta_h, v33.slot_tau_h, v33.heading, v33.ca3_cells) == (16.0, 0.5, "landmark", 1156)
    assert (v33.ca3_spacing, v33.ca3_offset, v33.ca3_theta) == (2.0, 0.25, 0.72)
    # v3.2 is the set of switch values of v3.3 spec section 1
    assert v32 == v33.replace(phasor_periods=(8, 11.3, 16, 22.6, 32), ca3_margin=2, slot_beta_h=57, slot_tau_h=0.93,
                              heading="off")
    assert v32.ca3_cells == 1024
    # v3.1 is ca3_code "random" with its own gains (v3.2 spec section 1)
    assert (v31.ca3_code, v31.slot_beta_h, v31.slot_tau_h, v31.ca3_cells) == ("random", 50.0, 0.92, 400)
    dense = preset_config("v3.3-dense")
    assert dense == v33.replace(slot_beta_h=122.0, slot_tau_h=0.967)
    assert v33.tau_write == 0.5 and v33.replace(slot_tau_write=0.7).tau_write == 0.7
    assert (base.n_hpc_scalars, v32.n_hpc_scalars, v33.n_hpc_scalars) == (1, 2, 6)
    assert v33.replace(blank_to_pfc=False).n_hpc_scalars == 5
    assert set(PRESETS) == {"v1.2", "v2.0", "v3.1", "v3.2", "v3.3", "v3.3-dense", "v3.4", "v3.5", "v3.5.1"}
    with pytest.raises(ValueError, match="unknown preset"):
        preset_config("v9")


def test_only_default_switch_values_are_implemented():
    for name, (implemented, specified) in SWITCHES.items():
        assert getattr(ModelConfig(), name) in implemented
        for value in specified:
            with pytest.raises(ValueError, match="not implemented yet"):
                preset_config("v3.3", **{name: value})
    with pytest.raises(ValueError, match="unknown slot_mismatch"):
        ModelConfig(slot_mismatch="hard")
    with pytest.raises(ValueError, match="needs mec 'phasor'"):
        ModelConfig(memory="slots")
    with pytest.raises(ValueError, match="needs mec 'phasor' and memory 'slots'"):
        ModelConfig(mec="phasor", ca3_code="lattice")
    with pytest.raises(ValueError, match="unknown heading"):
        preset_config("v3.3", heading="compass")
    with pytest.raises(ValueError, match="clock"):
        preset_config("v3.3", slot_gain_t=1.0)


def test_lattice_axis_and_centres():
    t33 = lattice_axis(2.0, 0.25, 4.0, 60)
    assert len(t33) == 34 and np.allclose(t33, 2 * np.arange(34) - 3.75)          # v3.3 spec 3.1
    t32 = lattice_axis(2.0, 0.25, 2.0, 60)
    assert len(t32) == 32 and np.allclose(t32, 2 * np.arange(32) - 1.75)          # v3.2 spec 3.1
    assert len(lattice_axis(2.0, 0.0, 2.0, 60)) == 31                             # the aligned lattice: 961 cells
    c = lattice_centres(preset_config("v3.3"))
    assert c.shape == (1156, 2)
    assert np.allclose(c[0], [-3.75, -3.75]) and np.allclose(c[1], [-3.75, -1.75]) and np.allclose(c[34], [-1.75, -3.75])


@pytest.mark.parametrize("name,kernel", [
    ("v3.3", {(1, 0): 0.980, (2, 0): 0.923, (3, 0): 0.834, (4, 0): 0.722}),                      # v3.3 spec 3.1
    ("v3.2", {(1, 0): 0.923, (1, 1): 0.851, (2, 0): 0.723, (2, 1): 0.666, (2, 2): 0.517, (3, 0): 0.471})])  # v3.2 3.1
def test_weights_are_the_grid_code_at_the_centres(name, kernel):
    cfg = preset_config(name)
    fixed, E = draw_seed(cfg, 0)
    K = wave_vectors(cfg.phasor_periods)
    assert fixed.W_gh is None and fixed.theta == 0.72 and fixed.W_hg.shape == (cfg.ca3_cells, 30)
    np.testing.assert_allclose(fixed.W_hg, phasor_code(fixed.centres, K, fixed.offsets) / 15, atol=0)
    # the drive of a cell depends only on the displacement from its centre: the kernel k(d), k(0) = 1
    i = cfg.ca3_cells // 2 + 7
    for d, k in {(0, 0): 1.0, **kernel}.items():
        drive = fixed.W_hg[i] @ phasor_code(fixed.centres[i] + np.array(d), K, fixed.offsets)[0]
        assert abs(drive - k) < 6e-4, (d, drive)
    model = build_model(cfg, 0)
    assert model.n_h == cfg.ca3_cells and model.exit1.weight.shape == (16, cfg.ca3_cells)
    with pytest.raises(RuntimeError, match="no W_gh"):
        model.ca3.grid_input(torch.zeros(1, model.n_h, dtype=torch.float64))


def test_code_does_not_depend_on_the_seed_and_covers_the_square():
    cfg = preset_config("v3.3")
    m0, m1 = build_model(cfg, 0), build_model(cfg, 1)
    pos = m0.mec.lattice.all_positions()
    H0 = m0.ca3.address(m0.mec.encode(pos))
    H1 = m1.ca3.address(m1.mec.encode(pos))
    assert not torch.allclose(m0.mec.offset, m1.mec.offset)
    assert torch.allclose(H0, H1, atol=1e-12)
    nnz = (H0 > 0).sum(dim=1)
    assert int(nnz.min()) >= 10 and int(nnz.max()) <= 14            # 11 - 13 strongly active, at most 14 non-zero
    assert abs(H0.max().item() - (1 - 0.72)) < 0.01                 # peak activity near a centre: 1 - theta
    off = np.random.default_rng(0).uniform(0, 59, (2000, 2))
    assert int((m0.ca3.address(m0.mec.encode(off)) > 0).sum(dim=1).max()) <= cfg.slot_key_nnz


def test_v31_differs_from_v20_only_in_the_memory():
    """Same seed: the random-CA3 slot model has v2.0's offsets, W_hg, theta and E."""
    f20, E20 = draw_seed(preset_config("v2.0"), 3)
    f31, E31 = draw_seed(preset_config("v3.1"), 3)
    assert np.array_equal(f20.offsets, f31.offsets) and np.array_equal(f20.W_hg, f31.W_hg)
    assert f20.theta == f31.theta and np.array_equal(E20, E31)
