"""The five M0 checks (docs/PLAN.md, 里程碑 M0) with configs/v11/m0_torus2d.json: seed 0 by default,
seeds 1 and 2 with `pytest -m slow`. One test per check, asserting the criteria of m0_check.evaluate
plus the numbers behind them."""

from pathlib import Path

import pytest

from hpcpfc_lab.model.m0_check import (check_capacity, check_gradients, check_jumps, check_numpy_match,
                                       check_rls, evaluate, load_m0_config)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "v11" / "m0_torus2d.json"
CFG, PRM, SEEDS, _ = load_m0_config(CONFIG)
SEED_PARAMS = [pytest.param(s, marks=[] if s == 0 else [pytest.mark.slow]) for s in SEEDS]


def _verdicts(name: str, res: dict) -> dict:
    return evaluate({name: res}, PRM)


@pytest.mark.parametrize("seed", SEED_PARAMS)
def test_check1_numpy_match(seed):
    res = check_numpy_match(CFG, PRM, seed)
    a, b, L = res["a_numpy_binding"], res["b_rls"], res["n_bound"]
    assert a["route_g"] == 0 and a["walk_g"] == 0 and a["jump_g"] == 0
    assert a["jump_same"] == L and b["jump_same"] == L
    assert b["bound_sign_same"] == L
    assert all(_verdicts("numpy_match", res).values())


@pytest.mark.parametrize("seed", SEED_PARAMS)
def test_check2_rls_equals_one_shot(seed):
    res = check_rls(CFG, PRM, seed)
    v = _verdicts("rls", res)
    assert v["2_rls_equals_ridge"] and v["2_rls_to_pinv_as_delta_to_0"]
    # the default delta = 0.01: the binding of positions to items is close to the pseudo-inverse,
    # the item -> address weights much less so (unit-norm inputs; agent-lab/handoffs/2026-11-01_v11-m0-hpc-torch.md)
    default = [r for r in res["rows"] if r["delta"] == CFG.rls_delta]
    assert all(r["pinv_sh"] < 1e-2 for r in default)


@pytest.mark.parametrize("seed", SEED_PARAMS)
def test_check3_capacity(seed):
    res = check_capacity(CFG, PRM, seed)
    assert all(_verdicts("capacity", res).values())
    rec = {(r["rule"], r["L"]): r["acc"] for r in res["recall"]}
    assert rec[("hebb", 100)] < 0.6 < rec[("rls", 100)]           # Hebbian interferes well below N_h
    jump = {(r["rule"], r["L"]): r["acc"] for r in res["jump"]}
    assert jump[("rls", 100)] == 1.0 and jump[("hebb", 100)] < 1.0


@pytest.mark.parametrize("seed", SEED_PARAMS)
def test_check4_jumps(seed):
    res = check_jumps(CFG, PRM, seed)
    assert all(_verdicts("jumps", res).values())
    # a room centered on each non-fixed point exercises the criterion (seeds 0 and 1 have one each)
    assert sum(r["n_nonfixed_bound"] for r in res["rows"]) >= res["n_nonfixed_torus"]
    assert all(r["n_unbound_median"] > 1e3 * PRM.tol_n_target for r in res["rows"])


@pytest.mark.parametrize("seed", SEED_PARAMS)
def test_check5_gradients(seed):
    res = check_gradients(CFG, PRM, seed)
    assert all(_verdicts("gradients", res).values())
    assert res["buffers_with_grad"] == []
    assert res["raw_wta_cue0_norm"] < res["hard"]["cue0"]["norm"]   # why the jump input is scaled
