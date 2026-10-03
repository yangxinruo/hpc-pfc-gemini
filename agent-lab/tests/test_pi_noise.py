"""Noisy path integration (pi_noise) and the noise check (pi_noise_check) on small settings."""

from pathlib import Path

import numpy as np
import pytest

from hpcpfc_lab.hpc import pi_noise as pn
from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.path_integration import shift
from hpcpfc_lab.hpc.pi_noise_check import (PINoiseParams, evaluate, load_pi_noise_config, random_walks,
                                           run_pi_noise, signed_error, walk_truth)
from hpcpfc_lab.hpc.routes import Box
from hpcpfc_lab.hpc.scaffold import Scaffold

RING = GridCode((9, 16, 25), dim=1)
TORUS = GridCode((3, 4, 5), dim=2)
CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "pi_noise"


@pytest.fixture(scope="module")
def scaffolds():
    out = {}
    for grid in (RING, TORUS):
        sc = Scaffold.random(grid, 150, 0.6, 0.5, np.random.default_rng(0))
        sc.train_hebbian(grid.all_positions())
        out[grid.dim] = sc
    return out


@pytest.mark.parametrize("grid", [RING, TORUS])
def test_phase_helpers_match_grid_code(grid):
    pos = grid.all_positions()
    ph = pn.axis_phases(grid, pos)
    assert ph.shape == (3, grid.dim, grid.n_pos)
    assert np.array_equal(pn.module_index(grid, ph), grid.phases(pos))
    assert np.array_equal(pn.encode_phases(grid, ph), grid.codebook())
    assert np.array_equal(pn.phases_of_state(grid, grid.codebook()), ph)
    assert np.array_equal(pn.decode_phases(grid, ph), np.arange(grid.n_pos))


@pytest.mark.parametrize("grid", [RING, TORUS])
def test_shift_phases_matches_path_integration(grid):
    rng = np.random.default_rng(1)
    idx = rng.choice(grid.n_pos, 30, replace=False)
    ph = pn.axis_phases(grid, grid.unflatten(idx))
    v = rng.integers(-30, 31, size=(grid.dim, 30))
    out = pn.encode_phases(grid, pn.shift_phases(grid, ph, v))
    for j in range(30):
        assert np.array_equal(out[:, j], shift(grid, grid.codebook()[:, idx[j]], v[:, j]))


def test_noise_model_validation():
    with pytest.raises(ValueError):
        pn.NoiseModel("phase_jitter", 0.1)
    with pytest.raises(ValueError):
        pn.NoiseModel("velocity", 1.5)
    pn.NoiseModel("grid_gauss_argmax", 1.5)          # sigma may exceed 1


@pytest.mark.parametrize("dim", [1, 2])
def test_random_moves(dim):
    rng = np.random.default_rng(2)
    assert not np.any(pn.random_moves(dim, (3, 50), 0.0, rng))
    m = pn.random_moves(dim, (3, 50), 1.0, rng)
    assert m.shape == (dim, 3, 50)
    assert np.all(np.abs(m).sum(axis=0) == 1)        # exactly one unit move everywhere


@pytest.mark.parametrize("grid, jumps", [
    # one module's phase +1, the others unchanged -> CRT jump (1D: x; 2D: along x)
    (RING, {0: 2800, 1: 225, 2: 576}),
    (TORUS, {0: 40, 1: 45, 2: 36}),
])
def test_single_module_slip_jumps_far(grid, jumps):
    start = 0 if grid.dim == 1 else [0, 0]
    ph0 = pn.axis_phases(grid, [start])
    for m, k in jumps.items():
        ph = ph0.copy()
        ph[m, 0] += 1
        ph %= np.asarray(grid.periods)[:, None, None]
        expected = grid.flatten([k] if grid.dim == 1 else [[k, 0]])
        assert pn.decode_phases(grid, ph).tolist() == expected.tolist()


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("kind", ["velocity", "module_slip", "grid_gauss_argmax"])
def test_level_zero_is_exact(scaffolds, dim, kind):
    sc = scaffolds[dim]
    box = Box(dim, 12 if dim == 2 else 100, (0,) * dim)
    truth = walk_truth(sc.grid, random_walks(box, 60, 40, np.random.default_rng(3)))
    sim = pn.noisy_integrate(sc, truth["phases"][0], truth["vel"], pn.NoiseModel(kind, 0.0),
                             np.random.default_rng(4))
    assert np.array_equal(sim["phases"], truth["phases"])
    assert not sim["changed"].any()


def test_velocity_noise_moves_every_module_together(scaffolds):
    sc = scaffolds[1]
    truth = walk_truth(sc.grid, random_walks(Box(1, 100), 80, 30, np.random.default_rng(5)))
    sim = pn.noisy_integrate(sc, truth["phases"][0], truth["vel"], pn.NoiseModel("velocity", 0.2),
                             np.random.default_rng(6))
    assert np.all(sim["changed"] == sim["changed"][:, :1])          # all modules or none
    acc = np.cumsum(sim["extra"][:, 0, 0], axis=0)                     # (T, n) accumulated velocity error
    flat = np.stack([pn.decode_phases(sc.grid, p) for p in sim["phases"][1:]])
    assert np.array_equal(signed_error(sc.grid, flat.ravel(), truth["flat"][1:].ravel())[:, 0], acc.ravel())


def test_argmax_error_rate():
    assert pn.argmax_error_rate(25, 0.0) == 0.0
    r = [pn.argmax_error_rate(n, 0.3) for n in (9, 16, 25)]
    assert r[0] < r[1] < r[2]
    assert pn.argmax_error_rate(16, 0.2) < pn.argmax_error_rate(16, 0.3)
    # Monte Carlo
    rng = np.random.default_rng(7)
    g = np.zeros((16, 200000))
    g[3] = 1
    g += 0.3 * rng.standard_normal(g.shape)
    mc = np.mean(np.argmax(g, axis=0) != 3)
    assert abs(mc - pn.argmax_error_rate(16, 0.3)) < 4 * np.sqrt(mc * (1 - mc) / g.shape[1])


def test_nearest_reference_corrects_a_single_slip_and_counts_ties():
    env = np.arange(100)
    ref = pn.axis_phases(RING, env)
    ph = pn.axis_phases(RING, env[[10, 50]])
    ph[2, 0] = (ph[2, 0] + 1) % 25                    # module 25 slips by one: decodes far away
    best, n_best, p = pn.nearest_reference(RING, ph, ref, target=[10, 50])
    assert best.tolist() == [10, 50] and n_best.tolist() == [1, 1] and p.tolist() == [1.0, 1.0]
    # a reference with the same position twice: two tied candidates, the target is chosen half the time
    ref2 = pn.axis_phases(RING, [10, 10, 11])
    best, n_best, p = pn.nearest_reference(RING, pn.axis_phases(RING, [10]), ref2, target=[1])
    assert best.tolist() == [0] and n_best.tolist() == [2] and p.tolist() == [0.5]


@pytest.mark.parametrize("box", [Box(1, 30, (5,)), Box(2, 6, (2, 50))])
def test_random_walks_stay_in_the_box_with_unit_steps(box):
    w = random_walks(box, 200, 25, np.random.default_rng(8))
    assert w.shape == ((25, 201) if box.dim == 1 else (25, 201, 2))
    assert np.all(box.contains(w.reshape(-1, box.dim)))
    steps = np.abs(np.diff(w, axis=1)).reshape(25, 200, -1).sum(axis=2)
    assert np.all(steps == 1)


def test_walk_truth_layout():
    w = random_walks(Box(2, 6, (1, 2)), 10, 4, np.random.default_rng(9))
    tr = walk_truth(TORUS, w)
    assert tr["flat"].shape == (11, 4) and tr["phases"].shape == (11, 3, 2, 4) and tr["vel"].shape == (10, 2, 4)
    assert np.array_equal(tr["flat"][:, 2], TORUS.flatten(w[2]))
    assert np.array_equal(pn.module_index(TORUS, tr["phases"][5]), TORUS.phases(w[:, 5]))
    assert np.array_equal(tr["vel"][:, :, 1], np.diff(w[1], axis=0))


# --- the whole check on a small setting ----------------------------------------------------

NOISE = {"velocity": [0.05], "module_slip": [0.02, 0.05], "grid_gauss_argmax": [0.25],
         "grid_gauss_scaffold": [0.15]}
# Np = 150 leaves non-fixed points in the environment, so N1 (scaffold) and N4 are not vacuous.
SMALL = {
    1: (HPCConfig((9, 16, 25), 1, n_place=150, conn_prob=0.6, theta=0.5),
        PINoiseParams(env_size=120, n_steps=60, n_trials=150, noise=NOISE, checkpoints=(1, 30, 60))),
    2: (HPCConfig((3, 4, 5), 2, n_place=150, conn_prob=0.6, theta=0.5),
        PINoiseParams(env_size=11, env_lower=(3, 50), n_steps=60, n_trials=150, noise=NOISE, checkpoints=(1, 30, 60))),
}


@pytest.fixture(scope="module", params=[1, 2])
def small_run(request):
    cfg, prm = SMALL[request.param]
    summary, arrays = run_pi_noise(cfg, prm, np.random.default_rng(0))
    return cfg, prm, summary, arrays


def test_all_construction_checks_pass(small_run):
    _, prm, summary, _ = small_run
    rows = evaluate(summary, prm)
    assert [r["id"] for r in rows] == ["N1", "N2", "N3", "N4", "N5", "N6"]
    assert all(r["passed"] for r in rows), rows


def test_small_run_is_not_vacuous(small_run):
    _, _, summary, arrays = small_run
    assert summary["n_nonfixed_env"] > 0 and summary["trials_visiting_nonfixed"] > 0
    assert 0 < summary["n1"]["grid_gauss_scaffold"]["trials_not_exact"] <= summary["trials_visiting_nonfixed"]
    # some noisy states are moved by the scaffold (they sit on non-fixed points)
    assert any(np.nanmax(v) > 0 for k, v in arrays.items() if k.endswith("curve_scaffold_changed"))


def test_velocity_errors_stay_local_and_slips_jump(small_run):
    _, prm, summary, _ = small_run
    rows = {(r["kind"], r["level"]): r for r in summary["conditions"]}
    vel = next(a for a in rows[("velocity", 0.05)]["at"] if a["t"] == 30)
    slip = next(a for a in rows[("module_slip", 0.05)]["at"] if a["t"] == 30)
    assert vel["frac_correct"] < 1 and slip["frac_correct"] < 1
    # velocity errors move every module together: a wrong estimate has all modules off, except
    # for offsets that are a multiple of some period (rare within 30 steps)
    assert vel["frac_wrong_modules"][3] == pytest.approx(1 - vel["frac_correct"], abs=0.05)
    assert slip["frac_local_given_wrong"] < 0.2 < vel["frac_local_given_wrong"]


def test_checkpoint_arrays_agree_with_the_summary(small_run):
    _, prm, summary, arrays = small_run
    for row in summary["conditions"]:
        key = f"{row['kind']}/{row['level']:g}"
        for i, a in enumerate(row["at"]):
            dist, in_env = arrays[f"{key}/at_dist"][i], arrays[f"{key}/at_in_env"][i]
            assert np.mean(dist == 0) == pytest.approx(a["frac_correct"])
            assert np.mean(in_env) == pytest.approx(a["frac_in_env"])


def test_run_is_reproducible():
    cfg, prm = SMALL[1]
    a, _ = run_pi_noise(cfg, prm, np.random.default_rng(3))
    b, _ = run_pi_noise(cfg, prm, np.random.default_rng(3))
    assert a == b


@pytest.mark.parametrize("name", ["ring1d.json", "torus2d.json"])
def test_shipped_configs_load(name):
    cfg, prm, seeds, _ = load_pi_noise_config(CONFIGS / name)
    assert seeds == [0, 1, 2] and cfg.n_place == 400
    assert {k for k, _ in prm.noise} == set(pn.NOISE_KINDS)
    assert prm.env_size ** cfg.dim / cfg.n_place == pytest.approx(0.5, abs=0.02)
