"""CA1 comparison layer (ca1) and its check without training (ca1_check) on small settings."""

from pathlib import Path

import numpy as np
import pytest

from hpcpfc_lab.ca1 import CA1, error_stats
from hpcpfc_lab.ca1_check import (CA1CheckParams, auc, distance_to_box, encode_env, evaluate, load_ca1_config,
                                  run_ca1_check, shortest_path_velocities)
from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.episode import ring_distance
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.routes import Box, box_route, positions_from_velocities
from hpcpfc_lab.hpc.scaffold import Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "ca1"
SMALL = {
    1: (HPCConfig(periods=(9, 16, 25), dim=1, n_place=150, conn_prob=0.6, theta=0.5, n_sensory=300),
        CA1CheckParams(env_size=60, sweep_env_sizes=(40, 60, 200), n_trials=50, n_steps=60, drift_q=(0.02, 0.1),
                       checkpoints=(1, 30, 60), n_goal_trials=40, n_overshoot=5, flip_fracs=(0.0, 0.2))),
    2: (HPCConfig(periods=(3, 4, 5), dim=2, n_place=150, conn_prob=0.6, theta=0.5, n_sensory=300),
        CA1CheckParams(env_size=7, sweep_env_sizes=(5, 7, 14), n_trials=50, n_steps=60, drift_q=(0.02, 0.1),
                       checkpoints=(1, 30, 60), n_goal_trials=40, n_overshoot=5, flip_fracs=(0.0, 0.2))),
}


def _memory(dim: int):
    cfg, prm = SMALL[dim]
    rng = np.random.default_rng(0)
    grid = GridCode(cfg.periods, cfg.dim)
    sc = Scaffold.from_config(cfg, rng)
    sc.train_hebbian(grid.all_positions())
    sbook = random_patterns(cfg.n_sensory, grid.n_pos, rng)
    mem, in_env = encode_env(sc, sbook, Box(dim, prm.env_size, prm.env_lower))
    return sc, sbook, mem, in_env


@pytest.fixture(scope="module", params=[1, 2])
def small_run(request):
    cfg, prm = SMALL[request.param]
    return request.param, run_ca1_check(cfg, prm, np.random.default_rng(0))


# --- ca1 ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [1, 2])
def test_prediction_is_the_stored_item_at_bound_positions(dim):
    sc, sbook, mem, _ = _memory(dim)
    ca1 = CA1.from_memory(mem)
    s_hat = ca1.predict(mem.g_route)
    assert np.max(np.abs(s_hat - mem.items)) < 1e-9
    assert np.array_equal(np.sign(s_hat), mem.predict_items(mem.g_route))
    c = ca1.compare(mem.g_route, mem.items)
    assert np.max(np.abs(c["e"])) < 1e-9
    out = ca1.output(mem.g_route[:, :3], mem.items[:, :3])
    assert out.shape == (2 * ca1.n_sensory, 3)
    assert np.array_equal(out[:ca1.n_sensory], s_hat[:, :3])


def test_error_stats_by_hand():
    s_hat = np.array([[1.0, 0.5], [-1.0, -2.0], [1.0, 0.0]])
    x = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
    st = error_stats(s_hat, x)
    assert np.allclose(st["e_mse"], [4 / 3, (0.25 + 9 + 1) / 3])
    assert np.allclose(st["bit_err"], [1 / 3, 2 / 3])                 # sign(0) = 0 != 1 counts as wrong
    assert np.allclose(st["shat_sq"], [1.0, (0.25 + 4) / 3])
    assert np.allclose(st["shat_off"], [0.0, (0.25 + 1) / 3])
    assert np.allclose(error_stats(s_hat, x[:, [0]])["e_mse"], error_stats(s_hat, np.repeat(x[:, [0]], 2, 1))["e_mse"])


# --- helpers ------------------------------------------------------------------------------------

def test_auc():
    assert auc([0, 1, 2], [3, 4]) == 1.0
    assert auc([3, 4], [0, 1, 2]) == 0.0
    assert auc([1, 1], [1, 1, 1]) == 0.5
    assert auc([0, 2], [1, 3]) == 0.75


@pytest.mark.parametrize("grid,box", [(GridCode((9, 16, 25), 1), Box(1, 30, (3590,))),
                                      (GridCode((3, 4, 5), 2), Box(2, 6, (57, 2)))])
def test_distance_to_box_matches_brute_force(grid, box):
    rng = np.random.default_rng(3)
    flat = rng.choice(grid.n_pos, 200, replace=False)
    env = grid.flatten(box_route(box))
    brute = np.array([ring_distance(grid, np.full(len(env), f), env).min() for f in flat])
    assert np.array_equal(distance_to_box(grid, box, flat), brute)
    assert np.all(distance_to_box(grid, box, env) == 0)


@pytest.mark.parametrize("start,goal,dim", [(5, 12, 1), (12, 5, 1), ((1, 6), (4, 2), 2), ((3, 3), (3, 0), 2)])
def test_shortest_path_velocities(start, goal, dim):
    vel = shortest_path_velocities(start, goal, dim, n_overshoot=3)
    manhattan = int(np.abs(np.subtract(goal, start)).sum())
    assert vel.shape == (manhattan + 3, dim)
    assert np.all(np.abs(vel).sum(axis=1) == 1)
    pos = positions_from_velocities(np.asarray(start), vel)
    assert np.array_equal(pos[manhattan].reshape(-1), np.asarray(goal).reshape(-1))
    assert np.all(vel[manhattan:] == vel[manhattan - 1])
    if dim == 2 and start[0] != goal[0]:
        assert np.all(vel[0] == [np.sign(goal[0] - start[0]), 0])      # x first
    with pytest.raises(ValueError):
        shortest_path_velocities(start, start, dim, 3)


def test_params_validation():
    with pytest.raises(ValueError):
        CA1CheckParams(env_size=50, sweep_env_sizes=(40, 60))
    with pytest.raises(ValueError):
        CA1CheckParams(env_size=50, drift_q=(1.5,))
    with pytest.raises(ValueError):
        CA1CheckParams(env_size=50, n_steps=10, checkpoints=(20,))
    assert CA1CheckParams(env_size=50, drift_q=(0.01, 0.0)).drift_levels == (0.0, 0.01)
    assert CA1CheckParams(env_size=50).sweep_env_sizes == (50,)


@pytest.mark.parametrize("name", ["ring1d.json", "torus2d.json"])
def test_configs_load(name):
    cfg, prm, seeds, _ = load_ca1_config(CONFIGS / name)
    assert cfg.n_sensory == 3600 and seeds == [0, 1, 2]
    n_env = prm.env_size**cfg.dim
    assert n_env <= cfg.n_place / 2 + 1                              # L / Np ~ 0.5, readout well conditioned


# --- the check ----------------------------------------------------------------------------------

def test_construction_checks_pass(small_run):
    dim, (summary, _) = small_run
    rows = evaluate(summary)
    assert [r["id"] for r in rows] == ["K1", "K2", "K3", "K4", "K5", "K6"]
    for r in rows:
        assert r["passed"] is True, (dim, r)
    assert summary["check_detail"]["K4_n"] > 0                        # K4 was not vacuous


def test_familiar_vs_new_rows(small_run):
    dim, (summary, arrays) = small_run
    rows = summary["familiar_vs_new"]
    assert [r["n_env"] for r in rows] == [s**dim for s in SMALL[dim][1].sweep_env_sizes]
    for r in rows[:2]:                                                # L <= Np: exact readout, full separation
        assert r["fam_e_mse"]["max"] < 1e-10 and r["margin_e"] > 0 and r["auc_e"] == 1.0
    assert rows[2]["fam_e_mse"]["max"] > 0.01                         # L > Np: familiar readout has errors
    size = SMALL[dim][1].env_size
    assert arrays[f"fam/{size}/in_env"].sum() == size**dim
    assert np.all(arrays[f"fam/{size}/dist_to_env"][arrays[f"fam/{size}/in_env"]] == 0)


def test_drift_rows(small_run):
    _, (summary, arrays) = small_run
    rows = summary["drift"]
    assert [r["q"] for r in rows] == [0.0, 0.02, 0.1]
    for r in rows:
        for a in r["at"]:
            assert a["frac_e_nonzero"] == a["frac_wrong"]                # K3, aggregated
            assert np.isclose(a["frac_nonzero_est_in_env"] + a["frac_nonzero_est_out_env"], a["frac_e_nonzero"])
    assert rows[0]["at"][-1]["frac_e_nonzero"] == 0
    assert rows[2]["at"][-1]["frac_e_nonzero"] > rows[2]["at"][0]["frac_e_nonzero"]
    assert np.allclose(rows[1]["pooled"]["shat_off_wrong_in_env"]["max"], 0, atol=1e-10)
    assert arrays["drift/0.1/e_mse"].shape == (61, 50)


def test_retrieval_rows(small_run):
    _, (summary, arrays) = small_run
    r0, r1 = summary["retrieval"]["rows"]
    assert r0["goal_e"]["max"] < 1e-10 and r0["margin"] > 0 and r0["frac_goal_is_path_min"] == 1.0
    assert 0.6 < r1["goal_e"]["median"] < 1.0                         # 4 f = 0.8
    assert np.sum(arrays["retr/at_goal"]) == 40                       # the goal is reached exactly once per walk
    assert np.all(arrays["retr/rel"][arrays["retr/at_goal"]] == 0)
