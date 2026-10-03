"""run_t0 / evaluate on a small setting (seconds), and the shipped configs."""

from pathlib import Path

import numpy as np
import pytest

from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.t0_check import T0Criteria, T0Params, evaluate, load_t0_config, run_t0

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "t0"

# Np = 150 leaves non-fixed points in the environments; sizes span L <= Np and L > Np.
SMALL = {
    1: (HPCConfig((9, 16, 25), 1, n_place=150, conn_prob=0.6, theta=0.5, n_iter=1, n_sensory=300),
        T0Params(env_sizes=(60, 120, 250), walk_velocities=(1, -4), flip_env_sizes=(60,), flip_draws=3,
                 flip_fracs=(0.0, 0.2), ns_control=40, ns_control_env_size=60)),
    2: (HPCConfig((3, 4, 5), 2, n_place=150, conn_prob=0.6, theta=0.5, n_iter=1, n_sensory=300),
        T0Params(env_sizes=(8, 11, 16), env_lower=(3, 50), walk_velocities=((1, 0), (2, -1)),
                 flip_env_sizes=(8,), flip_draws=3, flip_fracs=(0.0, 0.2), ns_control=40, ns_control_env_size=8)),
}


@pytest.fixture(scope="module", params=[1, 2])
def small_run(request):
    cfg, prm = SMALL[request.param]
    summary, arrays = run_t0(cfg, prm, np.random.default_rng(0))
    return cfg, prm, summary, arrays


def test_all_A_criteria_pass(small_run):
    cfg, _, summary, _ = small_run
    rows = evaluate(summary, cfg, T0Criteria())
    assert [r["id"] for r in rows] == ["A1", "A2", "A3", "A4"]
    assert all(r["passed"] for r in rows), rows


def test_small_run_is_not_vacuous(small_run):
    """Some environment has non-fixed points (A3 tested), and L > Np degrades position -> item."""
    cfg, _, summary, _ = small_run
    assert sum(e["n_nonfixed_env"] for e in summary["envs"]) > 0
    above = [e for e in summary["envs"] if e["n_positions"] > cfg.n_place]
    assert above and all(e["pos2item_bit_error"] > 0 for e in above)


def test_item_to_position_does_not_need_Np(small_run):
    """Ns >= L: errors are exactly the non-fixed points even above Np (construction, see A3)."""
    cfg, _, summary, _ = small_run
    for e in summary["envs"]:
        assert e["item2pos_n_wrong"] == e["n_nonfixed_env"]


def test_noisy_cue_rows_and_clean_cue_consistency(small_run):
    _, prm, summary, _ = small_run
    env = next(e for e in summary["envs"] if "noisy_cue" in e)
    assert [r["flip"] for r in env["noisy_cue"]] == list(prm.flip_fracs)
    clean = env["noisy_cue"][0]
    assert clean["cue_bit_flips"] == 0
    assert clean["full_same_as_clean"] == 1.0 and clean["ctrl_same_as_clean"] == 1.0
    assert clean["full_pos_acc"] == pytest.approx(env["item2pos_acc"])
    assert clean["full_n_pos_errors"] == prm.flip_draws * env["item2pos_n_wrong"]
    noisy = env["noisy_cue"][-1]
    if noisy["full_n_pos_errors"]:
        assert 1 <= noisy["full_err_modules_mean"] <= 3


def test_walk_from_cue_nearest_item_is_right_below_Np(small_run):
    cfg, _, summary, _ = small_run
    for e in summary["envs"]:
        if e["n_positions"] <= cfg.n_place:
            for c in e["walk_from_cue"]:
                assert c["nearest_acc"] >= c["acc"]


def test_ns_control_breaks_only_item_to_position(small_run):
    _, _, summary, _ = small_run
    ctrl = summary["ns_control"]
    assert ctrl["full"]["pos2item_bit_error"] == 0 and ctrl["control"]["pos2item_bit_error"] == 0
    assert ctrl["full"]["cue_to_place_max_abs_err"] < 1e-8
    assert ctrl["control"]["cue_to_place_max_abs_err"] > 1e-3


def test_arrays_keyed_by_size(small_run):
    _, prm, summary, arrays = small_run
    for e in summary["envs"]:
        k = e["size"]
        assert arrays[f"{k}/route_flat"].shape == (e["n_positions"],)
        assert arrays[f"{k}/fixed"].sum() == e["n_positions"] - e["n_nonfixed_env"]


def test_same_seed_gives_same_result():
    cfg, prm = SMALL[1]
    a, _ = run_t0(cfg, prm, np.random.default_rng(4))
    b, _ = run_t0(cfg, prm, np.random.default_rng(4))
    assert a == b


def test_evaluate_flags_a_bad_band(small_run):
    cfg, _, summary, _ = small_run
    size = summary["envs"][-1]["size"]
    rows = evaluate(summary, cfg, T0Criteria(bit_error_bands={size: (0.0, 0.0)}, nonfixed_max=10**6))
    b1 = [r for r in rows if r["id"] == "B1"]
    assert len(b1) == 1 and b1[0]["passed"] is False
    assert [r for r in rows if r["id"] == "B2"][0]["passed"] is True


@pytest.mark.parametrize("name", ["ring1d.json", "torus2d.json"])
def test_shipped_configs_load(name):
    cfg, prm, crit, seeds, _ = load_t0_config(CONFIGS / name)
    assert cfg.n_place == 400 and cfg.n_sensory == 3600 and seeds == [0, 1, 2]
    n_positions = [s**cfg.dim for s in prm.env_sizes]
    assert max(n_positions) == 3600     # the largest environment is the whole grid range
    assert set(crit.bit_error_bands) <= set(prm.env_sizes)
    assert set(crit.same_as_clean_bands) <= set(prm.flip_env_sizes)


def test_flip_sizes_must_be_environments():
    with pytest.raises(ValueError):
        T0Params(env_sizes=(10,), flip_env_sizes=(20,))
