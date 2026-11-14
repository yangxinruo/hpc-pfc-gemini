"""v3-M1 checks (hpcpfc_lab.tasks.v3_m1_check) on seed 0 with small sizes, and the config file."""

import copy
from pathlib import Path

import pytest

from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.tasks.route import REPLAY_RULES, RULES, RouteParams
from hpcpfc_lab.tasks.route_oracle import HPC_ALONE_VARIANTS, ControllerParams
from hpcpfc_lab.tasks.v3_m1_check import CHECKS, RECOVERY_RULES, V3M1Params, conditions, evaluate, load_v3_m1_config, run_v3_m1

CONFIG = Path(__file__).parent.parent / "configs" / "v3" / "m1.json"
RP = RouteParams(lengths=(2, 5), delays=(0,), b0_segments=(2,))
PRM = V3M1Params(n_per_condition=8, control_delays=(0,), control_segments=(2,), recovery_lengths=(4,), n_recovery=24,
                 n_route_stats=60, example_L=4)


@pytest.fixture(scope="module")
def res():
    return run_v3_m1(preset_config("v3.3"), RP, ControllerParams(), PRM, 0)


def test_config_file_spells_out_the_defaults():
    cfg, rp, cp, prm, seeds, raw = load_v3_m1_config(CONFIG)
    assert cfg == preset_config("v3.3")                       # the model is v3.3 as it is: no default changed
    assert rp == RouteParams() and cp == ControllerParams() and prm == V3M1Params() and seeds == [0, 1, 2]
    assert rp.lengths == (2, 3, 4, 6, 8, 12) and rp.regions == {"train": (0, 4), "test": (4, 8)}
    # at least 500 episodes per (rule, L), as the task spec asks
    assert prm.n_per_condition * len(rp.delays) * len(rp.regions) * len(rp.item_sets) >= 500


def test_conditions():
    got = list(conditions(RouteParams(), "A1"))
    assert len(got) == 6 * 3 * 2 * 2 and got[0] == (2, 0, 0, "train", 0, "train")
    assert {c[1] for c in conditions(RouteParams(), "B0")} == {1, 2, 3}       # B0's delay is its carried segments
    assert {c[5] for c in conditions(RouteParams(), "A2", items=("test",))} == {"test"}


def test_all_criteria_pass(res):
    assert set(res) == set(CHECKS)
    v = evaluate(res, PRM)
    assert len(v) == 9 and all(v.values()), v


def test_ceiling_rows(res):
    rows = res["ceiling"]["rows"]
    assert len(rows) == len(RULES) * 2 * 1 * 2 * 2
    assert {r["rule"] for r in rows} == set(RULES) and {r["region"] for r in rows} == {"train", "test"}
    for r in rows:
        assert r["episode_acc"] == 1.0 and r["n_wrong"] == 0 and r["steps_max"] <= r["oracle_steps"] < r["T_q"]
        if r["rule"] not in ("B0", "B2"):
            assert 6 <= r["hop_mean"] <= 7 and r["hop_max"] == 7
    assert all(r["far_frac"] >= 0.5 for r in rows if r["rule"] == "B2" and r["L"] == 5)
    assert all(r["far_frac"] == 0 for r in rows if r["rule"] == "B2" and r["L"] == 2)


def test_controls(res):
    hpc = res["hpc_alone"]["rows"]
    assert {r["variant"] for r in hpc} == set(HPC_ALONE_VARIANTS)
    for r in hpc:
        if r["variant"] == "here" and r["rule"] == "B0":
            assert r["episode_acc"] == 1.0
        if r["rule"] in REPLAY_RULES or r["variant"] == "begin_plus_x":
            assert r["episode_acc"] == 0.0
        if r["rule"] == "A1" and r["variant"] == "begin_plus_x":
            assert 1.0 <= r["prefix_read_mean"] < r["L"] + 2      # it reads BEGIN, then walks off at a turn
    pfc = res["pfc_alone"]["rows"]
    assert all(not r["moved"] for r in pfc) and max(r["episode_acc"] for r in pfc) <= 0.25


def test_recovery_rows(res):
    rows = res["recovery"]["rows"]
    assert [r["rule"] for r in rows] == list(RECOVERY_RULES) and "B0" not in RECOVERY_RULES
    for r in rows:
        assert r["ref_acc"] == 1.0 and r["lenient_acc"] == 1.0 and r["unfinished"] == 0
        if r["rule"] in REPLAY_RULES:
            assert r["strict_acc"] < 0.5                      # an extra jump is wrong under the spec's scoring
        else:
            assert r["strict_acc"] == 1.0


def test_routes_and_examples(res):
    rows = res["routes"]["rows"]
    assert len(rows) == 2 * 2
    for r in rows:
        assert 0.3 < r["x_segment_frac"] < 0.6 and 0.4 < r["turn_frac"] < 0.9
        assert set(r["b0_occupied"]) == {"2"}
    assert all(r["b2_routes_with_far"] == 0 for r in rows if r["L"] == 2)
    ex = res["examples"]
    assert set(ex) == set(RULES)
    for rule, e in ex.items():
        assert e["correct"] and len(e["pos"]) == e["T"] == len(e["cmd"]) and len(e["route"]) == e["L"] + 2
        assert e["pos"][0] == e["route"][0]                   # the episode starts on BEGIN's site
    assert abs(ex["B2"]["answer_slot"] - ex["B2"]["x_slot"]) > 1              # a far answer is shown


def test_evaluate_flags_failures(res):
    bad = copy.deepcopy(res)
    bad["ceiling"]["rows"][0]["episode_acc"] = 0.98
    bad["ceiling"]["rows"][1]["steps_max"] = bad["ceiling"]["rows"][1]["oracle_steps"] + 1
    bad["ceiling"]["rows"][2]["n_off"] = 1
    bad["ceiling"]["rows"][3]["end_has_no_departure"] = False
    bad["pfc_alone"]["rows"][0]["moved"] = True
    next(r for r in bad["hpc_alone"]["rows"] if r["variant"] == "here" and r["rule"] == "B0")["episode_acc"] = 0.9
    next(r for r in bad["recovery"]["rows"] if r["rule"] == "A3")["lenient_acc"] = 0.99
    v = evaluate(bad, PRM)
    failed = {k for k, ok in v.items() if not ok}
    assert len(failed) == 7 and "recovery: replay rules right once repeated reports are dropped" not in failed
