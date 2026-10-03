"""Aliasing check: pair sampling, packing, outcome classes, construction checks C1-C4."""

from pathlib import Path

import numpy as np
import pytest

from hpcpfc_lab.hpc.aliasing_check import (OUTCOMES, AliasingParams, classify, differing_modules, evaluate,
                                           load_aliasing_config, pack_disjoint, run_aliasing, sample_pairs)
from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.episode import EpisodeMemory
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.routes import track_1d, velocities
from hpcpfc_lab.hpc.scaffold import Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns

RING = GridCode((9, 16, 25), dim=1)
TORUS = GridCode((3, 4, 5), dim=2)
CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "aliasing"


def test_differing_modules_follow_the_periods():
    # 144 = 9 * 16 shares two modules; 9 shares one; 1 shares none; 400 = 16 * 25 shares two
    assert differing_modules(RING, [0, 0, 0, 0], [144, 9, 1, 400]).tolist() == [1, 2, 3, 1]
    a, b = TORUS.flatten([[0, 0], [0, 0]]), TORUS.flatten([[12, 0], [1, 0]])
    assert differing_modules(TORUS, a, b).tolist() == [1, 3]


def test_sample_pairs():
    flat = np.arange(200)
    rng = np.random.default_rng(0)
    pairs = sample_pairs(RING, flat, 1, 1000, rng)
    assert len(pairs) == 56 and np.all(pairs[:, 1] - pairs[:, 0] == 144)   # all d = 1 pairs in a 200 track
    pairs = sample_pairs(RING, flat, 3, 300, rng)
    assert len(pairs) == 300 and np.all(pairs[:, 0] < pairs[:, 1])
    assert np.all(differing_modules(RING, flat[pairs[:, 0]], flat[pairs[:, 1]]) == 3)
    assert len({tuple(p) for p in pairs}) == 300


def test_pack_disjoint_covers_every_pair_once():
    pairs = sample_pairs(RING, np.arange(60), 3, 500, np.random.default_rng(1))
    batches = pack_disjoint(pairs)
    assert sorted(np.concatenate(batches).tolist()) == list(range(len(pairs)))
    for b in batches:
        pos = pairs[b].ravel()
        assert len(set(pos.tolist())) == len(pos)


def test_classify():
    a, b = 0, 1                          # differ in all three modules
    ph = RING.phases([a, b])
    # chimera: module 9 from a, modules 16 and 25 from b -> x = 0 mod 9, 1 mod 16, 1 mod 25 -> x = 801
    chim = 801
    assert RING.phases([chim])[:, 0].tolist() == [ph[0, 0], ph[1, 1], ph[2, 1]]
    other = 2                            # phases from neither
    assert classify(RING, [a, b, chim, other], [a] * 4, [b] * 4).tolist() == [0, 1, 2, 3]
    assert OUTCOMES[2] == "chimera"


@pytest.fixture(scope="module")
def small_model():
    rng = np.random.default_rng(0)
    sc = Scaffold.random(RING, 150, 0.6, 0.5, rng)
    sc.train_hebbian(RING.all_positions())
    route = track_1d(100)
    items = random_patterns(300, 100, rng)
    return sc, route, items


def _recall_pairs(sc, route, items, pairs):
    items = items.copy()
    items[:, pairs[:, 1]] = items[:, pairs[:, 0]]
    mem = EpisodeMemory.encode_walk(sc, route[0], velocities(route), items)
    return mem, mem.recall(items[:, pairs[:, 0]], 1)


def test_cue_of_a_shared_item_gives_the_mean_place_state(small_model):
    sc, route, items = small_model
    pairs = np.array([[3, 40], [10, 77]])
    mem, r = _recall_pairs(sc, route, items, pairs)
    np.testing.assert_allclose(r["p_in"], (mem.p_route[:, pairs[:, 0]] + mem.p_route[:, pairs[:, 1]]) / 2,
                               atol=1e-10)
    np.testing.assert_array_equal(mem.predict_items(mem.g_route), mem.items)


def test_batched_pairs_behave_like_single_pairs(small_model):
    sc, route, items = small_model
    pairs = sample_pairs(RING, np.arange(100), 3, 30, np.random.default_rng(2))
    batch = pack_disjoint(pairs)[0]
    _, r_all = _recall_pairs(sc, route, items, pairs[batch])
    for k, pair in enumerate(pairs[batch]):
        _, r_one = _recall_pairs(sc, route, items, pair[None])
        np.testing.assert_allclose(r_all["p_in"][:, k], r_one["p_in"][:, 0], atol=1e-10)
        assert r_all["flat"][k] == r_one["flat"][0]


# Np = 200 >= L keeps position -> item exact; the environments contain d = 1 pairs
# (1D: distance 144; 2D: offsets like (12, 0)), and the 2D room wraps around the torus.
@pytest.fixture(scope="module", params=["ring", "torus"])
def small_run(request):
    if request.param == "ring":
        cfg = HPCConfig((9, 16, 25), 1, n_place=200, conn_prob=0.6, theta=0.5, n_iter=1, n_sensory=300)
        prm = AliasingParams(env_size=150, max_pairs_per_d=150, distance_edges=(1, 2, 10, 150))
    else:
        cfg = HPCConfig((3, 4, 5), 2, n_place=200, conn_prob=0.6, theta=0.5, n_iter=1, n_sensory=300)
        prm = AliasingParams(env_size=13, env_lower=(2, 50), max_pairs_per_d=150, distance_edges=(1, 2, 5, 25))
    summary, arrays = run_aliasing(cfg, prm, np.random.default_rng(0))
    return cfg, prm, summary, arrays


def test_construction_checks_pass(small_run):
    cfg, _, summary, _ = small_run
    assert summary["n_positions"] <= cfg.n_place
    rows = evaluate(summary, cfg)
    assert [r["id"] for r in rows] == ["C1", "C2", "C3", "C4"]
    assert all(r["passed"] for r in rows), rows


def test_outcome_fractions(small_run):
    _, prm, summary, arrays = small_run
    for row in summary["by_d"]:
        assert row["n_pairs"] > 0
        assert sum(row[f"frac_{o}"] for o in OUTCOMES) == pytest.approx(1.0)
        assert row["independent_chimera_ref"] == pytest.approx(1 - 2.0 ** (1 - row["d"]))
        assert sum(b["n_pairs"] for b in row["by_distance"]) == row["n_pairs"]
        assert sum(g["n_pairs"] for g in row["by_norm_diff"]) == row["n_pairs"]
        lo = [g["norm_diff_lo"] for g in row["by_norm_diff"]]
        assert lo == sorted(lo)
        d = row["d"]
        ok = arrays[f"d{d}/item_correct"]
        outcome = arrays[f"d{d}/outcome_iter{prm.n_iter_values[0]}"]
        assert np.all(ok[outcome <= 1])           # back at A or B: the shared item is read out
    by_d = {r["d"]: r for r in summary["by_d"]}
    assert by_d[3]["frac_chimera"] > 0            # the effect this check is about exists


def test_same_seed_same_result():
    cfg = HPCConfig((9, 16, 25), 1, n_place=150, conn_prob=0.6, theta=0.5, n_iter=1, n_sensory=300)
    prm = AliasingParams(env_size=60, max_pairs_per_d=40, distance_edges=(1, 60))
    assert run_aliasing(cfg, prm, np.random.default_rng(3))[0] == run_aliasing(cfg, prm, np.random.default_rng(3))[0]


@pytest.mark.parametrize("name", ["ring1d.json", "torus2d.json"])
def test_shipped_configs_load(name):
    cfg, prm, seeds, _ = load_aliasing_config(CONFIGS / name)
    assert cfg.n_place == 400 and cfg.n_sensory == 3600 and seeds == [0, 1, 2]
    assert prm.env_size**cfg.dim <= cfg.n_place / 2 + 4      # L / Np ~ 0.5, as T0's well-conditioned sizes
