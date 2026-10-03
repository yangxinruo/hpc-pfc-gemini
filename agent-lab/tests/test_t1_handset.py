"""T1 first form: task (t1_task), HPC loop and readback (interface), hand-set PFC (pfc.handset) and the
check (t1_handset_check) on small settings."""

from pathlib import Path

import numpy as np
import pytest

from hpcpfc_lab.ca1 import CA1
from hpcpfc_lab.ca1_check import encode_env
from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.pi_noise import NoiseModel
from hpcpfc_lab.hpc.routes import Box, box_route
from hpcpfc_lab.hpc.scaffold import Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns
from hpcpfc_lab.interface import Command, HPCLoop, Readback
from hpcpfc_lab.pfc.handset import HandsetT1
from hpcpfc_lab.t1_handset_check import (T1CheckParams, evaluate, load_t1_config, p_zero_displacement,
                                         run_t1_handset)
from hpcpfc_lab.t1_task import T1Params, env_route, route_index, sample_queries, valid_pairs

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "t1"
SMALL = {
    1: (HPCConfig(periods=(9, 16, 25), dim=1, n_place=150, conn_prob=0.6, theta=0.5, n_sensory=300),
        T1Params(env_size=60, k_values=(1, 5, 20, 59), n_per_k=40)),
    2: (HPCConfig(periods=(3, 4, 5), dim=2, n_place=150, conn_prob=0.6, theta=0.5, n_sensory=300),
        T1Params(env_size=7, env_lower=(2, 3), k_values=(1, 3, 6), n_per_k=40)),
}
CHECK = T1CheckParams(ranks=(1, 4), velocity_q=(0.05, 0.2))


def _memory(dim: int):
    cfg, t1p = SMALL[dim]
    rng = np.random.default_rng(0)
    grid = GridCode(cfg.periods, cfg.dim)
    sc = Scaffold.from_config(cfg, rng)
    sc.train_hebbian(grid.all_positions())
    sbook = random_patterns(cfg.n_sensory, grid.n_pos, rng)
    box = t1p.box(dim)
    mem, _ = encode_env(sc, sbook, box)
    return box, mem


@pytest.fixture(scope="module", params=[1, 2])
def small_run(request):
    cfg, t1p = SMALL[request.param]
    return request.param, run_t1_handset(cfg, t1p, CHECK, np.random.default_rng(0))


# --- t1_task -------------------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [1, 2])
def test_route_index_inverts_the_route(dim):
    box = SMALL[dim][1].box(dim)
    route = env_route(box)
    assert np.array_equal(route_index(box, route), np.arange(box.n_positions))
    assert np.array_equal(route.reshape(-1), box_route(box).reshape(-1))
    outside = np.asarray(box.lower) - 1
    assert route_index(box, outside[None])[0] == -1


@pytest.mark.parametrize("dim", [1, 2])
def test_valid_pairs_are_all_and_only_the_queries_that_stay_inside(dim):
    box = SMALL[dim][1].box(dim)
    for k in (1, box.size - 1):
        s, d = valid_pairs(box, k)
        assert box.contains(s).all() and box.contains(s + k * d).all()
        assert np.all(np.abs(d).sum(axis=1) == 1)
        # each axis direction has (size - k) * size**(dim - 1) valid starts
        assert len(s) == 2 * dim * (box.size - k) * box.size ** (dim - 1)


@pytest.mark.parametrize("dim", [1, 2])
def test_sample_queries(dim):
    t1p = SMALL[dim][1]
    box = t1p.box(dim)
    q = sample_queries(box, t1p.k_values, t1p.n_per_k, np.random.default_rng(1))
    assert len(q) == len(t1p.k_values) * t1p.n_per_k
    assert np.array_equal(np.unique(q.k), np.sort(t1p.k_values))
    assert np.array_equal(q.dest, q.start + q.k[:, None] * q.direction)
    assert box.contains(q.start).all() and box.contains(q.dest).all()
    route = env_route(box)
    assert np.array_equal(route[q.answer], q.dest)
    assert np.array_equal(route[q.start_idx], q.start)


def test_t1_params_reject_k_beyond_the_environment():
    with pytest.raises(ValueError):
        T1Params(env_size=10, k_values=(10,))
    with pytest.raises(ValueError):
        T1Params(env_size=10, k_values=(0,))


# --- interface -----------------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [1, 2])
def test_loop_steps_follow_exact_path_integration(dim):
    box, mem = _memory(dim)
    grid = mem.grid
    t1p = SMALL[dim][1]
    q = sample_queries(box, t1p.k_values, 10, np.random.default_rng(2))
    loop = HPCLoop(mem)
    out = loop.reset(q.start)
    assert np.allclose(loop.g, grid.encode(q.start))
    assert np.max(np.abs(out["s_hat"] - mem.items[:, q.start_idx])) < 1e-9
    for t in range(1, 4):
        out = loop.step(Command(velocity=q.direction))
        pos = q.start + t * q.direction
        assert np.array_equal(loop.address(), grid.flatten(pos))
        assert np.allclose(out["s_hat"], CA1.from_memory(mem).predict(grid.encode(pos)))


def test_lec_input_sets_x_and_e():
    box, mem = _memory(1)
    loop = HPCLoop(mem)
    start = np.array([[3], [10]])
    out0 = loop.reset(start)
    assert np.array_equal(out0["e"], -out0["s_hat"])
    assert out0["out"].shape == (2 * mem.items.shape[0], 2)
    x = mem.items[:, [4, 11]]
    out = loop.step(Command(velocity=np.array([[1], [1]]), lec=x))
    assert np.max(np.abs(out["e"])) < 1e-9                     # x is exactly the item now predicted
    with pytest.raises(ValueError):
        Command(velocity=np.array([[1]]), mode="encode")


def test_velocity_noise_zero_is_exact_and_needs_rng():
    box, mem = _memory(2)
    start = env_route(box)[:5]
    v = np.tile([[1, 0]], (5, 1))
    a, b = HPCLoop(mem), HPCLoop(mem, NoiseModel("velocity", 0.0), np.random.default_rng(0))
    a.reset(start)
    b.reset(start)
    for _ in range(4):
        a.step(Command(v))
        b.step(Command(v))
        assert np.array_equal(a.address(), b.address())
    with pytest.raises(ValueError):
        HPCLoop(mem, NoiseModel("velocity", 0.1))
    with pytest.raises(ValueError):
        HPCLoop(mem, NoiseModel("module_slip", 0.1), np.random.default_rng(0))


def test_readback():
    x = np.random.default_rng(0).standard_normal((20, 3))
    assert Readback.full()(x) is x and Readback.full().rank is None
    rb = Readback.random(10, 4, np.random.default_rng(0))
    assert rb.rank == 4 and rb(x).shape == (4, 3)
    assert np.allclose(rb(x), rb.V.T @ x)


# --- hand-set PFC ---------------------------------------------------------------------------------

@pytest.mark.parametrize("rank", [None, 1, 3])
def test_handset_decoder_returns_the_item_whose_output_it_receives(rank):
    _, mem = _memory(1)
    S = mem.items
    rb = Readback.full() if rank is None else Readback.random(S.shape[0], rank, np.random.default_rng(3))
    pfc = HandsetT1(rb, S)
    idx = np.array([0, 7, 33, 59])
    out = np.concatenate([S[:, idx], -S[:, idx]])
    assert np.array_equal(pfc.answer(out), idx)


def test_handset_controls():
    _, mem = _memory(1)
    d = np.array([[1], [-1]])
    assert np.array_equal(HandsetT1(Readback.full(), mem.items).command(d).velocity, d)
    assert not HandsetT1(Readback.full(), mem.items, cut_velocity=True).command(d).velocity.any()
    cut = HandsetT1(Readback.full(), mem.items, cut_readback=True)
    out = np.concatenate([mem.items[:, :5], -mem.items[:, :5]])
    assert len(set(cut.answer(out).tolist())) == 1


# --- the check -------------------------------------------------------------------------------------

def test_p_zero_displacement():
    q = 0.1
    assert p_zero_displacement(5, 0.0, 1) == 1.0
    assert np.isclose(p_zero_displacement(1, q, 1), 1 - q)
    assert np.isclose(p_zero_displacement(2, q, 1), (1 - q) ** 2 + q**2 / 2)
    assert np.isclose(p_zero_displacement(2, q, 2), (1 - q) ** 2 + q**2 / 4)
    assert np.isfinite(p_zero_displacement(2000, 0.5, 2))


def test_construction_checks_pass(small_run):
    dim, (summary, _) = small_run
    failed = [r for r in evaluate(summary) if not r["passed"]]
    assert not failed, failed


def test_ceiling_and_controls(small_run):
    dim, (summary, arrays) = small_run
    cond = {c["name"]: c for c in summary["conditions"]}
    for row in cond["exact"]["by_k"]:
        assert all(v == 1.0 for v in row["acc"].values())
        assert row["addr_ok"] == 1.0 and row["bit_err_max"] == 0.0
    assert all(r["acc"]["full"] == 0.0 for r in cond["cut_velocity"]["by_k"])
    assert all(r["acc"]["full"] <= r["best_constant"] for r in cond["cut_readback"]["by_k"])
    assert arrays["exact/correct"].all()
    k_max = int(arrays["queries/k"].max())
    assert arrays["exact/example_overlap"].shape == (k_max + 1, summary["n_env"])


def test_noise_accuracy_tracks_the_zero_displacement_probability(small_run):
    dim, (summary, _) = small_run
    for c in summary["conditions"]:
        if c["q"] is None:
            continue
        for row in c["by_k"]:
            # 40 queries: allow 4 binomial sd
            sd = np.sqrt(row["p_zero"] * (1 - row["p_zero"]) / row["n"])
            assert abs(row["addr_ok"] - row["p_zero"]) <= 4 * sd + 1e-12


def test_same_seed_same_result():
    cfg, t1p = SMALL[2]
    a, _ = run_t1_handset(cfg, t1p, CHECK, np.random.default_rng(5))
    b, _ = run_t1_handset(cfg, t1p, CHECK, np.random.default_rng(5))
    assert a == b


@pytest.mark.parametrize("name", ["ring1d.json", "torus2d.json"])
def test_shipped_configs_load(name):
    cfg, t1p, prm, seeds, _ = load_t1_config(CONFIGS / name)
    assert cfg.n_sensory == 3600 and seeds == [0, 1, 2]
    assert t1p.box(cfg.dim).n_positions <= cfg.n_place
    assert prm.noise_levels[0] == 0.0
