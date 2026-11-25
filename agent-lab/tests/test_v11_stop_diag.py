"""Stop measures (hpcpfc_lab/tasks/stop_diag.py) on the oracles, whose walks are known: A1 walks L + 1 moves and stops
on END, A3 walks k moves and answers the item of the slot it stopped on, A5 walks L + 1 moves back from END and stops
on BEGIN."""

import numpy as np
import pytest

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.tasks.mixed import merge
from hpcpfc_lab.tasks.rollout import MixedOraclePFC
from hpcpfc_lab.tasks.seq import SeqParams, make_batch, make_rng
from hpcpfc_lab.tasks.stop_diag import run_family, trained_length, walk_stats

SP = SeqParams()


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(), seed=0)


def _group(model, rule, L, k=None, n=8):
    b = make_batch(rule, L, 0, n, make_rng(0, 7, L), model.cfg.n_items, model.mec.grid.side, (0, 30), (0, 80),
                   SP.query_slack, k_range=None if k is None else (k, k))
    mb = merge([b], None, SP.k_scale)
    return b, mb, MixedOraclePFC(model, mb)


@pytest.mark.parametrize("L", [3, 6])
def test_a1_oracle_walks_to_end(model, L):
    b, mb, pfc = _group(model, "A1", L)
    s = walk_stats(model, pfc, b, mb)
    assert (s["moves"] == L + 1).all() and (s["first_stop"] == L + 1).all() and s["starts_right"].all()
    assert s["correct"].mean() >= 7 / 8
    # oracle logits are one-hot: margin -1 while walking (query steps 1 .. L + 1), +1 once it stays
    assert (s["margin"][1:L + 2] < 0).all() and (s["margin"][L + 2:] > 0).all()


@pytest.mark.parametrize("L", [3, 6])
def test_a5_oracle_walks_back_to_begin(model, L):
    b, mb, pfc = _group(model, "A5", L)
    s = walk_stats(model, pfc, b, mb)
    assert (s["moves"] == L + 1).all() and (s["first_stop"] == L + 1).all() and s["starts_right"].all()
    assert (s["end_slot"] == 0).all() and s["correct"].mean() >= 7 / 8
    # -x from query step 0 (MEC is on END when the query starts) through step L, then stay
    assert (s["margin"][:L + 1] < 0).all() and (s["margin"][L + 1:] > 0).all()


@pytest.mark.parametrize("k", [1, 4, 6])
def test_a3_oracle_stops_after_k(model, k):
    b, mb, pfc = _group(model, "A3", 6, k=k)
    s = walk_stats(model, pfc, b, mb)
    assert (s["moves"] == k).all() and (s["first_stop"] == k).all()
    assert (s["end_slot"] == k).all()
    assert np.mean(s["answer_slot"] == s["end_slot"]) >= 7 / 8


def test_trained_length():
    history = {"step": list(range(10)), "level": [0] * 4 + [1] * 3 + [2] * 3}
    levels = [[2, 3, 4], [6], [8]]
    assert [trained_length(history, levels, s) for s in (1, 4, 5, 7, 8, 10)] == [4, 4, 6, 6, 8, 8]


def test_run_family():
    cfg = {"train": {"rules": ["A1"]}, "curriculum": {"levels": [[2]], "max_steps": 100}}
    other_max = {"train": {"rules": ["A1"]}, "curriculum": {"levels": [[2]], "max_steps": 7}}
    other_rules = {"train": {"rules": ["A1", "A3"]}, "curriculum": {"levels": [[2]], "max_steps": 100}}
    assert run_family(cfg, 0) == run_family(other_max, 0)
    assert run_family(cfg, 0) != run_family(cfg, 1) and run_family(cfg, 0) != run_family(other_rules, 0)
    assert cfg["curriculum"]["max_steps"] == 100        # the config itself is not changed
