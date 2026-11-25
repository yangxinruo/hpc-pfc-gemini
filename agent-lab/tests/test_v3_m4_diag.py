"""v3-M4 error breakdown (tasks/v3_m4_diag.py): the question's geometry, the kinds of runs, the summary."""

import numpy as np
import pytest

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.tasks import v3_m4_diag as dg
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_rollout import RouteMixedOraclePFC
from hpcpfc_lab.tasks.route_space import NEAR, SpaceParams, answer_offsets, direction_of, make_space_batch
from hpcpfc_lab.tasks.seq import make_rng

RP, SP, CP = RouteParams(), SpaceParams(), ControllerParams(rejoin="direct")


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.3", n_a=16), 0)


def batch(model, rule, L=4, delay=None, B=24, seed=0):
    delay = {"B1": 2, "B3": 1, "B4": 0}[rule] if delay is None else delay
    return make_space_batch(rule, L, delay, B, make_rng(seed, 5), model.cfg.n_items, RP, SP, "train", "train",
                            model.cortex.E.numpy())


def test_features_are_what_the_answer_depends_on(model):
    off = answer_offsets(model.cfg.n_items, RP)
    b = batch(model, "B3")
    f = dg.features(b)
    d_x, d_y = np.abs(b.disp).sum(1), np.abs(b.disp_y).sum(1)
    assert (f["gap"] >= 1).all() and np.array_equal(f["gap"], np.abs(d_x - d_y))
    assert np.array_equal(f["near"], np.minimum(d_x, d_y)) and np.array_equal(f["near"] + f["gap"], np.maximum(d_x, d_y))
    assert np.array_equal(f["reach"], np.maximum(np.abs(b.disp[:, 1]), np.abs(b.disp_y[:, 1])))
    assert np.array_equal(b.answers[:, 0] - off["near"], np.where(d_x < d_y, NEAR.index("X nearer"), NEAR.index("Y nearer")))
    b = batch(model, "B4")
    f = dg.features(b)
    assert (f["margin"] >= 1).all() and np.array_equal(f["apart"], np.abs(b.disp).sum(1))
    assert np.array_equal(b.answers[:, 0] - off["dirs"], direction_of(b.disp))
    b = batch(model, "B1")
    f = dg.features(b)
    assert np.array_equal(f["adx"], np.abs(b.disp[:, 0])) and np.array_equal(f["ady"], np.abs(b.disp[:, 1]))


@pytest.mark.parametrize("rule", ["B1", "B3", "B4"])
def test_the_scripted_controller_is_scripted_and_right(model, rule):
    b = batch(model, rule)
    E = model.cortex.E.numpy()
    rec = dg.diagnose_batch(model, None, b, CP, E, pfc_of=lambda mb: RouteMixedOraclePFC(model, mb, 20.0, CP))
    assert rec["ok"].all() and (rec["kind"] == dg.KINDS.index("scripted")).all()
    assert ("head_dx" in rec) == (rule == "B1")
    assert np.array_equal(rec["shortcut"], b.shortcut) and (rule != "B1" or not rec["shortcut"].any())


def test_summarize():
    k = dg.KINDS.index
    t = {"B3": {"region": np.array([0, 0, 0, 0, 1, 1]), "ok": np.array([1, 0, 1, 0, 1, 1], dtype=bool),
                "kind": np.array([k("scripted"), k("scripted"), k("scripted"), k("early"), k("never"), k("scripted")]),
                "shortcut": np.array([1, 0, 0, 1, 0, 0], dtype=bool),
                "gap": np.array([1, 1, 7, 2, 1, 3]), "reach": np.array([0, 2, 6, 1, 1, 1]),
                "near": np.array([1, 2, 1, 3, 4, 2])}}
    s = dg.summarize(t)["B3"]
    tr = s["train"]
    assert tr["n"] == 4 and tr["right"] == 0.5 and tr["shortcut"] == 0.5
    assert tr["kinds"]["scripted"] == {"share": 0.75, "right": pytest.approx(2 / 3), "of_wrong": 0.5,
                                       "shortcut": pytest.approx(1 / 3)}
    assert tr["kinds"]["early"] == {"share": 0.25, "right": 0.0, "of_wrong": 0.5, "shortcut": 1.0}
    assert tr["kinds"]["never"]["share"] == 0.0 and tr["kinds"]["never"]["right"] is None
    assert tr["kinds"]["never"]["shortcut"] is None
    by = {r["value"]: r for r in tr["by"]["gap"]}             # scripted runs only; 7 goes into the last bin
    assert by[1] == {"value": 1, "n": 2, "right": 0.5} and by[4] == {"value": 4, "n": 1, "right": 1.0}
    assert by[2]["n"] == 0 and by[2]["right"] is None        # the gap-2 episode was not a scripted run
    by = {r["value"]: r for r in tr["by"]["reach"]}           # from the smallest value present to the top bin
    assert sorted(by) == [0, 1, 2, 3, 4, 5] and by[0]["right"] == 1.0 and by[2]["right"] == 0.0 and by[5]["n"] == 1
    assert s["test"]["kinds"]["never"]["share"] == 0.5 and s["test"]["kinds"]["scripted"]["of_wrong"] is None
