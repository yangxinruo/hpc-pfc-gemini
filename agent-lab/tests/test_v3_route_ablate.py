"""A trained PFC evaluated with some of what it reads from HPC removed (hpcpfc_lab.tasks.route_ablate), on a small
setting."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.tasks.route_ablate import (MODES, READOUTS, Condition, RemovedReadouts, donors, evaluation_config,
                                           paired)
from hpcpfc_lab.tasks.route_rollout import rollout
from hpcpfc_lab.tasks.route_train import (draw_batch, final_eval, load_route_train_config, make_route_pfc,
                                          setup_exit1)
from hpcpfc_lab.tasks.seq import make_rng

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "v3"
FIELDS = ("x_perc", "x_rec", "r", "n", "blank", "v_in", "v_out")


def small_raw() -> dict:
    """configs/v3/m3_train.json cut down (as tests/test_v3_route_train.py): a random frozen exit 1, few rules and
    lengths, a tiny final evaluation."""
    raw = json.loads((CONFIGS / "m3_train.json").read_text())
    raw["exit1"] = {"freeze": True}
    raw["train"].update({"rules": ["A2", "B0", "A1"], "lengths": [2, 3], "batch": 6})
    raw["curriculum"] = {"levels": [[2, 3]], "criterion": 0.9, "patience": 3, "consolidate_steps": 100,
                         "max_steps": 6, "require_pass_at_stop": True}
    raw["eval"].update({"lengths": [2, 3], "every": 3, "n": 3, "final_n": 1, "batch_max": 16,
                        "periodic_splits": ["train"]})
    return raw


@pytest.fixture(scope="module")
def setting():
    c = load_route_train_config(small_raw())
    model = build_model(c.model, 0)
    setup_exit1(model, c.exit1, 0)
    return c, model, make_route_pfc(model, 0)


class Spy:
    """A PFC that keeps the states it was given."""

    def __init__(self, pfc):
        self.pfc, self.seen, self.n_neurons = pfc, [], pfc.n_neurons

    def __call__(self, st, inp):
        self.seen.append(st)
        return self.pfc(st, inp)


def test_conditions_and_donors():
    assert set(READOUTS) == {"x_rec", "r", "n", "blank", "heading"} and MODES == ("zero", "shuffle")
    assert Condition.from_dict({"name": "none"}) == Condition("none", (), "zero")
    with pytest.raises(ValueError, match="unknown readouts"):
        Condition("bad", ("x_perc",))
    with pytest.raises(ValueError, match="unknown mode"):
        Condition("bad", ("r",), "mean")
    for B in (2, 3, 7, 64):
        d = donors(B, make_rng(0, 1, B))
        assert sorted(d) == list(range(B)) and (d != np.arange(B)).all()       # a permutation without fixed points
    assert donors(1, make_rng(0, 1)).tolist() == [0]


def test_the_config_of_the_runs():
    ab = json.loads((CONFIGS / "m3_ablate.json").read_text())
    conds = [Condition.from_dict(d) for d in ab["conditions"]]
    names = [c.name for c in conds]
    assert names[0] == "none" and not conds[0].remove and len(set(names)) == len(names)
    for mode in MODES:       # every readout alone and all of them together, in both modes
        assert {c.remove for c in conds if c.mode == mode and c.remove} == \
            {(r,) for r in READOUTS} | {tuple(READOUTS)}
    raw = small_raw()
    new = evaluation_config(raw, ab, all_splits=False)
    assert list(new["eval"]["splits"]) == ["train", "test_region"] and new["route"]["resample_sets"] == ["train", "test"]
    assert raw["route"]["resample_sets"] == ["train"] and len(raw["eval"]["splits"]) == 5      # the source is not changed
    assert list(evaluation_config(raw, ab, all_splits=True)["eval"]["splits"]) == list(raw["eval"]["splits"])
    rest = lambda r: {k: v for k, v in r.items() if k not in ("eval", "route")}
    assert rest(new) == rest(raw)
    with pytest.raises(ValueError, match="not among"):
        evaluation_config(raw, {**ab, "splits": ["nowhere"]}, all_splits=False)


def test_only_the_named_readouts_change_in_what_pfc_reads(setting):
    c, model, pfc = setting
    spy = Spy(pfc)
    with torch.no_grad():
        rollout(model, spy, draw_batch(model, c.route, c.train, make_rng(0, 5)), labels=False)
    states = [spy.seen[1], spy.seen[len(spy.seen) // 2], spy.seen[-1]]
    B = states[0].r.shape[0]
    for name, fields in READOUTS.items():
        zero = RemovedReadouts(pfc, Condition("z", (name,), "zero"))
        shuf = RemovedReadouts(pfc, Condition("s", (name,), "shuffle"), seed=3)
        idx = None
        for st in states:
            before = {f: getattr(st, f).clone() for f in FIELDS}
            z, s = zero.read_state(st), shuf.read_state(st)
            if idx is None:
                idx = shuf._donors[B]
                assert sorted(idx.tolist()) == list(range(B)) and (idx != torch.arange(B)).all()
            assert shuf._donors[B] is idx                                           # the same donors at every step
            for f in FIELDS:
                assert torch.equal(getattr(st, f), before[f])                       # the model's state is untouched
                if f in fields:
                    assert not getattr(z, f).any() and getattr(z, f).shape == before[f].shape
                    assert torch.equal(getattr(s, f), before[f][idx])
                else:
                    assert getattr(z, f) is getattr(st, f) and getattr(s, f) is getattr(st, f)
            assert z.mem is st.mem and z.g is st.g and z.h is st.h
    assert any(st.x_rec.any() for st in states) and any(st.v_in.any() or st.v_out.any() for st in spy.seen)
    everything = RemovedReadouts(pfc, Condition("all", tuple(READOUTS), "zero")).read_state(states[1])
    assert not any(getattr(everything, f).any() for fs in READOUTS.values() for f in fs)
    assert everything.x_perc is states[1].x_perc


def test_nothing_removed_is_the_pfc_itself_and_removing_changes_the_run(setting):
    c, model, pfc = setting
    own = final_eval(model, pfc, c, 0)
    none = final_eval(model, RemovedReadouts(pfc, Condition("none")), c, 0)
    assert [r["ok"] for r in none["rows"]] == [r["ok"] for r in own["rows"]]
    assert [r["cmd_agree"] for r in none["rows"]] == [r["cmd_agree"] for r in own["rows"]]
    gone = final_eval(model, RemovedReadouts(pfc, Condition("all", tuple(READOUTS), "zero")), c, 0)
    assert [r["n"] for r in gone["rows"]] == [r["n"] for r in own["rows"]]            # the same episodes
    assert [r["cmd_agree"] for r in gone["rows"]] != [r["cmd_agree"] for r in own["rows"]]
    p = paired(gone["rows"], own["rows"])
    assert {(q["split"], q["L"], q["rule"]) for q in p} == {(r["split"], r["L"], r["rule"]) for r in own["rows"]}
    for q in p:
        assert q["correct"] == q["base"] - q["lost"] + q["gained"] and q["n"] == 3      # one episode per delay


def test_paired_counts():
    row = lambda ok, di=0: {"split": "train", "L": 2, "rule": "A1", "delay_index": di, "ok": ok}
    base = [row([1, 1, 0, 0]), row([1, 1], 1)]
    now = [row([1, 0, 1, 0]), row([0, 1], 1)]
    assert paired(now, base) == [{"split": "train", "L": 2, "rule": "A1", "n": 6, "correct": 3, "base": 4, "lost": 2,
                                  "gained": 1, "acc": 0.5, "base_acc": 4 / 6}]
    with pytest.raises(ValueError, match="no row of the same episodes"):
        paired([row([1, 1, 1])], base)
