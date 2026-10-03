"""T1 second form: the pattern-completion gate and readback gain (interface), the hand-set jump / seek PFCs
and the mismatch estimate (pfc.handset), the predictions and the check (t1_goal_check) on small settings."""

from pathlib import Path

import numpy as np
import pytest

from hpcpfc_lab.ca1_check import encode_env
from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.episode import scaffold_fixed_points
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.scaffold import Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns
from hpcpfc_lab.interface import Command, HPCLoop, Readback
from hpcpfc_lab.pfc.handset import HandsetT1Cue, HandsetT1Seek, match_reference, mismatch_estimate
from hpcpfc_lab.t1_goal_check import (V2_OUTCOMES, T1GoalParams, evaluate, flip, load_t1_goal_config,
                                      p_first_hit_at_k, p_v2_right, p_v2_right_indep, run_t1_goal)
from hpcpfc_lab.t1_task import T1Params

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "t1_goal"
SMALL = {
    1: (HPCConfig(periods=(9, 16, 25), dim=1, n_place=150, conn_prob=0.6, theta=0.5, n_sensory=300),
        T1Params(env_size=60, k_values=(1, 5, 20, 59), n_per_k=40)),
    2: (HPCConfig(periods=(3, 4, 5), dim=2, n_place=150, conn_prob=0.6, theta=0.5, n_sensory=300),
        T1Params(env_size=7, env_lower=(2, 3), k_values=(1, 3, 6), n_per_k=40)),
}
CHECK = T1GoalParams(ranks=(1, 4, 32), flip_fracs=(0.1, 0.3), velocity_q=(0.05,))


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
    return request.param, run_t1_goal(cfg, t1p, CHECK, np.random.default_rng(0))


# --- interface: pattern-completion gate, select, readback gain ---------------------------------------

def test_command_gate_validation():
    v0 = np.zeros((2, 1), dtype=np.int64)
    with pytest.raises(ValueError):
        Command(velocity=v0, complete=True)                                     # nothing in LEC
    with pytest.raises(ValueError):
        Command(velocity=np.ones((2, 1), dtype=np.int64), lec=np.ones((5, 2)), complete=True)
    Command(velocity=v0, lec=np.ones((5, 2)), complete=True)


@pytest.mark.parametrize("dim", [1, 2])
def test_pattern_completion_jumps_to_the_cued_item(dim):
    box, mem = _memory(dim)
    grid = mem.grid
    idx = np.array([0, 5, 17, mem.n_items - 1])
    fixed = scaffold_fixed_points(mem.scaffold, mem.route_flat[idx])
    loop = HPCLoop(mem, n_iter=1)
    loop.reset(np.repeat(np.asarray(box.lower)[None], len(idx), axis=0))    # the animal is elsewhere
    out = loop.step(Command(velocity=np.zeros((len(idx), dim), dtype=np.int64), lec=mem.items[:, idx], complete=True))
    assert np.array_equal(loop.address() == mem.route_flat[idx], fixed)
    assert np.max(np.abs(out["e"][:, fixed])) < 1e-9                         # CA1 compares s_hat with the cue
    assert np.allclose(loop.g, grid.encode(grid.unflatten(loop.address())))  # a valid one-hot state


def test_without_the_gate_lec_does_not_move_mec():
    box, mem = _memory(1)
    loop = HPCLoop(mem)
    start = np.array([[3], [10]])
    loop.reset(start)
    before = loop.address().copy()
    loop.step(Command(velocity=np.zeros((2, 1), dtype=np.int64), lec=mem.items[:, [40, 50]]))
    assert np.array_equal(loop.address(), before)


def test_select_keeps_columns():
    box, mem = _memory(1)
    loop = HPCLoop(mem)
    loop.reset(np.array([[1], [2], [3]]))
    loop.select(np.array([True, False, True]))
    assert np.array_equal(loop.address(), mem.grid.flatten(np.array([[1], [3]])))
    out = loop.step(Command(velocity=np.ones((2, 1), dtype=np.int64)))
    assert out["s_hat"].shape[1] == 2


def test_readback_gain_is_the_expected_norm_ratio():
    ns, r = 200, 8
    z = np.sign(np.random.default_rng(0).standard_normal((2 * ns, 1)))
    ratios = [np.sum(Readback.random(ns, r, np.random.default_rng(s))(z) ** 2) / np.sum(z**2) for s in range(400)]
    assert Readback.random(ns, r, np.random.default_rng(0)).gain == r / (2 * ns)
    assert abs(np.mean(ratios) / (r / (2 * ns)) - 1) < 0.05
    assert Readback.full().gain == 1.0


# --- hand-set PFCs and the mismatch estimate -----------------------------------------------------------

def test_mismatch_estimate_full_is_exact_and_ref_equals_x():
    rng = np.random.default_rng(1)
    ns = 50
    s_hat, x = rng.standard_normal((ns, 4)), np.sign(rng.standard_normal((ns, 4)))
    out = np.concatenate([s_hat, x - s_hat])
    est = mismatch_estimate(Readback.full(), out, x)
    assert np.allclose(est, np.sum((x - s_hat) ** 2, axis=0) / ns)
    rb = Readback.random(ns, 6, rng)
    assert np.allclose(mismatch_estimate(rb, out, x), mismatch_estimate(rb, out, ref=match_reference(rb, x)))


def test_mismatch_estimate_low_rank_is_unbiased():
    rng = np.random.default_rng(2)
    ns, r = 300, 4
    x, s = np.sign(rng.standard_normal((ns, 1))), np.sign(rng.standard_normal((ns, 1)))
    out = np.concatenate([s, x - s])
    truth = float(np.sum((x - s) ** 2) / ns)
    est = [mismatch_estimate(Readback.random(ns, r, np.random.default_rng(t)), out, x)[0] for t in range(2000)]
    assert abs(np.mean(est) / truth - 1) < 0.05
    assert abs(np.std(est) / np.mean(est) - np.sqrt(2 / r)) < 0.08         # chi2_r / r spread


def test_handset_cue_and_seek_commands():
    _, mem = _memory(1)
    cue = mem.items[:, :3]
    pfc = HandsetT1Cue(Readback.full(), mem.items)
    c = pfc.cue_command(cue, 1)
    assert c.complete and c.lec is cue and not c.velocity.any()
    c = HandsetT1Cue(Readback.full(), mem.items, cut_cue=True).cue_command(cue, 1)
    assert not c.complete and c.lec is None and not c.velocity.any()
    d = np.array([[1], [-1], [1]])
    w = pfc.walk_command(d)
    assert w.lec is None and np.array_equal(w.velocity, d)
    seek = HandsetT1Seek(Readback.full(), theta=1.0)
    s = seek.command(d, cue)
    assert not s.complete and s.lec is cue
    out_match = np.concatenate([cue, np.zeros_like(cue)])
    out_other = np.concatenate([mem.items[:, 3:6], cue - mem.items[:, 3:6]])
    assert seek.arrived(out_match, cue).all() and not seek.arrived(out_other, cue).any()


# --- predictions -------------------------------------------------------------------------------------

def test_flip():
    x = np.ones((4, 2))
    m = np.array([[True, False], [False, False], [True, True], [False, True]])
    assert np.array_equal(flip(x, m), np.where(m, -1.0, 1.0))


@pytest.mark.parametrize("dim", [1, 2])
def test_p_first_hit_at_k(dim):
    q = 0.1
    assert p_first_hit_at_k(7, 0.0, dim) == 1.0
    assert np.isclose(p_first_hit_at_k(1, q, dim), 1 - q)
    # k = 2: the step-1 visit (+1 along d) is removed; returns to 0 come from -1 along d (and from across d in 2D)
    expect = (1 - q) ** 2 + (q**2 / 4 if dim == 1 else 3 * q**2 / 16)
    assert np.isclose(p_first_hit_at_k(2, q, dim), expect)
    assert p_first_hit_at_k(40, q, dim) < p_first_hit_at_k(10, q, dim)


def test_p_v2_right_limits():
    ks = [1, 2, 10, 100]
    assert p_v2_right(ks, None, 1.0, 0.0, 3600) == [1.0] * 4
    assert max(p_v2_right(ks, None, 1.0, 0.3, 3600)) < 1e-6                 # 4 f = 1.2 > theta: never stops
    assert min(p_v2_right(ks, None, 1.0, 0.2, 3600)) > 1 - 1e-6             # 4 f = 0.8 < theta
    for r in (1, 4, 32):
        p = p_v2_right(ks, r, 1.0, 0.0, 3600)
        assert p[0] == pytest.approx(1.0) and np.all(np.diff(p) < 0)
        # sharing W^T x across steps makes later false stops less likely than independent steps would
        # (Jensen; equal at k = 2 up to the quadrature error)
        ind = p_v2_right_indep(ks, r, 1.0)
        assert p[1] == pytest.approx(ind[1], abs=1e-3)
        assert all(a >= b - 1e-3 for a, b in zip(p, ind))
        assert p[3] > ind[3] or ind[3] > 1 - 1e-6
    assert p_v2_right_indep([1, 5], None, 1.0) == [1.0, 1.0]


@pytest.mark.parametrize("rank,f", [(2, 0.0), (8, 0.0), (8, 0.15)])
def test_p_v2_right_matches_a_monte_carlo_of_the_estimate(rank, f):
    """Simulate the stopping rule on random items with one fixed V (no HPC): steps 1..k-1 at random
    non-target items, step k at the target."""
    rng = np.random.default_rng(3)
    ns, k, n = 1500, 5, 3000
    rb = Readback.random(ns, rank, rng)
    X = np.sign(rng.standard_normal((ns, n)))
    x = flip(X, rng.random((ns, n)) < f)
    ref = match_reference(rb, x)
    alive = np.ones(n, dtype=bool)
    for _ in range(k - 1):
        s = np.sign(rng.standard_normal((ns, n)))
        alive &= mismatch_estimate(rb, np.concatenate([s, x - s]), ref=ref) > 1.0
    right = alive & (mismatch_estimate(rb, np.concatenate([X, x - X]), ref=ref) <= 1.0)
    pred = p_v2_right([k], rank, 1.0, f, ns)[0]
    assert abs(right.mean() - pred) < 4 * np.sqrt(pred * (1 - pred) / n) + 0.02


# --- the check ---------------------------------------------------------------------------------------

def test_construction_checks_pass(small_run):
    dim, (summary, _) = small_run
    failed = [r for r in evaluate(summary) if not r["passed"]]
    assert not failed, failed


def test_variant1_rows(small_run):
    dim, (summary, arrays) = small_run
    v1 = {c["name"]: c for c in summary["variant1"]}
    for nm in ("exact", "f=0.1", "f=0.3"):
        c = v1[nm]
        assert c["recall_ok"] + c["recall_wrong_in_env"] + c["recall_wrong_out_env"] == pytest.approx(1.0)
        # a right recall always gives the right answer (full), so accuracy >= recall
        assert c["acc"]["full"] >= c["recall_ok"] - 1e-12
        assert c["acc"]["full"] == pytest.approx(c["recall_ok"] + c["right_despite_wrong_recall"]["full"])
    assert v1["f=0.3"]["recall_ok"] <= v1["exact"]["recall_ok"]
    assert v1["cut_cue"]["acc"]["full"] < 0.1
    assert arrays["v1/f0.3/mismatch"].shape == (len(summary["readbacks"]), summary["n_queries"])


def test_variant2_rows(small_run):
    dim, (summary, arrays) = small_run
    v2 = {c["name"]: c for c in summary["variant2"]}
    for c in summary["variant2"]:
        for nm in summary["readbacks"]:
            assert sum(c["total"][o][nm] for o in V2_OUTCOMES) == pytest.approx(1.0)
    assert v2["exact"]["total"]["right"]["full"] == 1.0
    assert v2["f=0.1"]["total"]["right"]["full"] == 1.0                     # 4 f = 0.4 < theta
    assert v2["novel_target"]["total"]["not_found"]["full"] == 1.0
    assert v2["exact"]["est_at_target"][2] < 1e-9
    assert v2["exact"]["total"]["right"]["r1"] < v2["exact"]["total"]["right"]["r32"]
    assert set(v2["q=0.05"]["pred_right"]) == {"full"}
    k_max = max(summary["k_values"])
    trace = arrays["v2/exact/example_trace"]
    assert trace.shape == (len(summary["readbacks"]), summary["max_steps"])
    assert trace[summary["readbacks"].index("full"), k_max - 1] < 1e-9


def test_velocity_noise_tracks_the_first_hit_prediction(small_run):
    dim, (summary, _) = small_run
    c = next(c for c in summary["variant2"] if c["name"] == "q=0.05")
    for row, p in zip(c["by_k"], c["pred_right"]["full"]):
        sd = np.sqrt(p * (1 - p) / row["n"])
        assert abs(row["right"]["full"] - p) <= 4 * sd + 0.05


def test_same_seed_same_result():
    cfg, t1p = SMALL[2]
    a, _ = run_t1_goal(cfg, t1p, CHECK, np.random.default_rng(5))
    b, _ = run_t1_goal(cfg, t1p, CHECK, np.random.default_rng(5))
    assert a == b


@pytest.mark.parametrize("name", ["ring1d.json", "torus2d.json"])
def test_shipped_configs_load(name):
    cfg, t1p, prm, seeds, _ = load_t1_goal_config(CONFIGS / name)
    assert cfg.n_sensory == 3600 and seeds == [0, 1, 2]
    assert t1p.box(cfg.dim).n_positions <= cfg.n_place
    assert prm.theta == 1.0 and prm.steps_limit(t1p) == t1p.env_size
    assert prm.ranks == (1, 2, 4, 8, 16, 32, 64, 128)


def test_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"hpc": {}, "t1": {}, "extra": 1}')
    with pytest.raises(ValueError):
        load_t1_goal_config(p)
