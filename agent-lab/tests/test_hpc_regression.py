"""Regression against the as-is Vector-HaSH runs (handoffs/2026-10-02_vhash-*.md).

Tier 1 replays each notebook with np.random.RandomState(seed), i.e. the same random
stream as the baseline run with that seed, and compares seed by seed: counts,
capacities and positions must be equal; floats agree to rounding (numpy 2's randn
differs from numpy 1.26's in the last bits, and BLAS differs).
Tier 2 runs the same experiments on a fresh np.random.Generator stream and checks
that the results fall in the range spanned by the baseline seeds (bands below
come from those 3 seeds plus 8 extra seeds of each stream type).

Fast tests run by default; `pytest -m slow` runs the full sweeps (~5-7 minutes).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from hpcpfc_lab.hpc import vhash_replay as vr
from hpcpfc_lab.hpc.config import load_config

AGENT_LAB = Path(__file__).resolve().parents[1]
REF = json.loads((AGENT_LAB / "tests" / "data" / "vhash_reference.json").read_text())
RING = load_config(AGENT_LAB / "configs" / "hpc" / "fig23_ring1d.json")
ROOMS = load_config(AGENT_LAB / "configs" / "hpc" / "rooms11_2d.json")
SEEDS = REF["seeds"]
FLOAT_ATOL = 1e-12


def ref_fig2(seed):
    return REF["fig2"]["seeds"][seed]


def ref_fig3(seed):
    return REF["fig3"]["seeds"][seed]


def test_reference_parameters_match_replay_defaults():
    f2, f3 = vr.Fig2Params(), vr.Fig3Params()
    assert list(f2.Np_lst) == REF["fig2"]["Np_lst"]
    assert list(f2.Npatts_lst) == REF["fig2"]["Npatts_lst"]
    assert f2.n_iter == REF["fig2"]["n_iter"]
    assert (f2.basin_Np, f2.basin_runs) == (REF["fig2"]["basin_Np"], REF["fig2"]["basin_runs"])
    np.testing.assert_allclose(f2.basin_noise, REF["fig2"]["basin_noise"])
    assert list(f3.Npatts_lst) == REF["fig3"]["Npatts_lst"]
    assert (RING.n_place, RING.n_sensory, RING.n_iter) == (REF["fig3"]["Np"], REF["fig3"]["Ns"], REF["fig3"]["n_iter"])
    assert f3.cue_Npatts == REF["fig3"]["cue_Npatts"]
    np.testing.assert_allclose(f3.cue_flip, REF["fig3"]["cue_flip"])


# --- tier 1: same random stream, seed by seed -----------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_fig2_capacity_same_stream(seed):
    out = vr.fig2(RING, np.random.RandomState(seed), vr.Fig2Params(basin=False))
    ref = ref_fig2(seed)
    np.testing.assert_array_equal(out["n_correct_trained"], ref["n_correct_trained"])
    np.testing.assert_array_equal(out["n_correct_all"], ref["n_correct_all"])   # generalization variant
    np.testing.assert_array_equal(out["capacity"], ref["capacity"])
    np.testing.assert_allclose(out["err_trained"], ref["err_trained"], rtol=0, atol=FLOAT_ATOL)
    np.testing.assert_allclose(out["err_all"], ref["err_all"], rtol=0, atol=FLOAT_ATOL)


@pytest.mark.parametrize("seed", SEEDS)
def test_fig2_not_fixed_at_zero_noise_same_stream(seed):
    """Zero noise is deterministic, so one basin run already gives these positions."""
    out = vr.fig2(RING, np.random.RandomState(seed), vr.Fig2Params(basin_runs=1))
    not_fixed = np.flatnonzero(out["basin_p_correct_per_pos"][0] < 1)
    np.testing.assert_array_equal(not_fixed, ref_fig2(seed)["basin_not_fixed_at_zero_noise"])


@pytest.mark.parametrize("seed", SEEDS)
def test_fig3_cue_recall_subset_same_stream(seed):
    """Npatts subset; the stream does not depend on which Npatts are tested."""
    subset = (1, 401, 601, 1001)
    out = vr.fig3(RING, np.random.RandomState(seed), vr.Fig3Params(Npatts_lst=subset, cue_basin=False))
    idx = [REF["fig3"]["Npatts_lst"].index(n) for n in subset]
    ref = ref_fig3(seed)
    np.testing.assert_allclose(out["err_sensl1"], np.array(ref["err_sensl1"])[idx], rtol=0, atol=FLOAT_ATOL)
    np.testing.assert_allclose(out["err_pc"], np.array(ref["err_pc"])[idx], rtol=0, atol=FLOAT_ATOL)


@pytest.mark.parametrize("seed", SEEDS)
def test_rooms11_path_integration_replay(seed):
    """g, p, s errors are zero by construction (permutation shift, 100 <= Np patterns)."""
    out = vr.rooms11(ROOMS, np.random.RandomState(seed))
    ref = REF["rooms11"]["seeds"][seed]
    assert ref["train_score"] == 1.0          # the MLP reproduced the true actions in the baseline
    np.testing.assert_array_equal(out["route"], REF["rooms11"]["route"])
    np.testing.assert_array_equal(out["decoded"], out["route"])
    assert out["err_g"].max() == ref["max_err_g"] == 0
    assert out["err_s"].max() == ref["max_err_s"] == 0
    assert out["err_p"].max() < 1e-15 and ref["max_err_p"] < 1e-15


@pytest.mark.slow
@pytest.mark.parametrize("seed", SEEDS)
def test_fig2_basin_same_stream(seed):
    out = vr.fig2(RING, np.random.RandomState(seed), vr.Fig2Params())
    np.testing.assert_allclose(out["basin_p_correct"], ref_fig2(seed)["basin_p_correct"], rtol=0, atol=FLOAT_ATOL)


@pytest.mark.slow
@pytest.mark.parametrize("seed", SEEDS)
def test_fig3_full_same_stream(seed):
    """Full Npatts sweep (incl. seed 1's place errors from 1801 on) and the cue basin."""
    out = vr.fig3(RING, np.random.RandomState(seed), vr.Fig3Params())
    ref = ref_fig3(seed)
    for key in ("err_sensl1", "err_pc", "MI", "cue_p_correct"):
        np.testing.assert_allclose(out[key], ref[key], rtol=0, atol=FLOAT_ATOL, err_msg=key)


# --- tier 2: fresh random stream, within the baseline range -----------------------

@pytest.mark.slow
def test_fresh_stream_within_baseline_range():
    rng = np.random.default_rng(2026)
    f2 = vr.fig2(RING, rng)
    f3 = vr.fig3(RING, rng)
    r11 = vr.rooms11(ROOMS, rng)

    np.testing.assert_array_equal(f2["capacity"], [1, 3600])
    assert np.all(f2["n_correct_all"][1, 5:] >= 3600 - 15)            # Np = 350, k >= 501: almost all fixed
    assert f2["n_correct_trained"][0, 1] / 101 < 0.4                  # Np = 25 fails (baseline 0.13-0.23)
    basin = dict(zip(np.round(f2["basin_noise"], 2), f2["basin_p_correct"]))
    assert basin[0.0] > 0.995
    assert 0.97 < basin[1.0] <= 1.0
    assert 0.78 < basin[2.0] < 0.93
    assert 0.47 < basin[3.0] < 0.61

    err = dict(zip(vr.Fig3Params().Npatts_lst, f3["err_sensl1"]))
    assert err[1] == err[201] == err[401] == 0
    assert 0.075 < err[601] < 0.085
    assert 0.20 < err[1001] < 0.215
    assert 0.355 < err[3401] < 0.361
    cue = dict(zip(np.round(f3["cue_flip"], 2), f3["cue_p_correct"]))
    assert cue[0.1] > 0.98
    assert 0.88 < cue[0.2] < 0.99
    assert 0.55 < cue[0.3] < 0.78
    assert cue[0.5] < 0.01

    assert r11["err_g"].max() == 0 and r11["err_s"].max() == 0 and r11["err_p"].max() < 1e-15
