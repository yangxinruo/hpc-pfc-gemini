"""v3-M4 training (tasks/route_space_train.py and the generalized tasks/route_mixed.py, route_rollout.py): batches of
old and new rules together, the answer loss per head, the widened PFC, evaluation rows, pause and resume."""

import dataclasses
import json

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import load_json, preset_config
from hpcpfc_lab.tasks import route_space_train as st
from hpcpfc_lab.tasks.m2_train import save_checkpoint
from hpcpfc_lab.tasks.route import RULES, TOKEN_DIM, RouteParams
from hpcpfc_lab.tasks.route import n_answers as item_answers
from hpcpfc_lab.tasks.route_mixed import merge_routes, route_combos, rule_delays, sample_route_groups, sample_route_mixed
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_rollout import RouteMixedOraclePFC, answer_heads, losses, only_items, rollout, score
from hpcpfc_lab.tasks.route_space import SPACE_RULES, TOKEN_DIM_SPACE, SpaceBatch, SpaceParams, answer_offsets
from hpcpfc_lab.tasks.route_train import make_optimizer, make_route_pfc, setup_exit1
from hpcpfc_lab.tasks.seq import make_rng

RP = RouteParams()
CP = ControllerParams(rejoin="direct")
ALL = RULES + SPACE_RULES
RAW = load_json("configs/v3/m4_train_x32_all.json")


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.3", n_a=16), 0)


def mixed(model, rules, B=40, seed=0, lengths=(2, 4), token_dim=None):
    E = model.cortex.E.numpy()
    return sample_route_mixed(make_rng(seed, 81), route_combos(rules, lengths, RP), B, model.cfg.n_items, RP, "train",
                              "train", E, (1, 6), None, token_dim)


def small_config(tmp=None, **train):
    raw = json.loads(json.dumps(RAW))
    raw["train"].update({"batch": 12, "lengths": [2, 3], "lr_warmup": 2, **train})
    raw["curriculum"].update({"levels": [[2, 3]], "max_steps": 4})
    raw["eval"].update({"lengths": [2, 3], "every": 2, "n": 4, "final_n": 1, "batch_max": 64})
    raw["run"].update({"checkpoint_every": 1, "keep_every": None})
    return raw


def test_configs():
    a, b, c = (load_json(f"configs/v3/m4_train_{n}.json") for n in ("x32_all", "x32_b1", "learned_all"))
    strip = lambda r: {k: v for k, v in r.items() if k not in ("exit1", "_doc")} | {"train": {
        k: v for k, v in r["train"].items() if k != "rules"}}
    assert strip(a) == strip(b) == strip(c)                             # they differ in exit1 and train.rules only
    assert a["train"]["rules"] == list(ALL) == c["train"]["rules"] and b["train"]["rules"] == list(RULES) + ["B1"]
    assert a["exit1"]["pretrained"].endswith("exit1_x32.pt") and a["exit1"] == b["exit1"]
    assert "pretrained" not in c["exit1"] and c["exit1"]["freeze"] is True
    cfg = st.load_space_train_config(a)
    m3 = load_json("configs/v3/m3_train.json")
    assert cfg.route == RouteParams.from_dict(m3["route"]) and cfg.controller.rejoin == "direct"
    assert cfg.space == SpaceParams() and cfg.train.lr_warmup == 500 and cfg.curriculum.max_steps == 30000
    assert list(cfg.eval.splits) == ["train", "test_region"] and set(cfg.init["runs"]) == {"0", "1", "2"}


def test_combos_and_token_padding(model):
    assert rule_delays("B1", RP) == (0, 1, 2, 3) and rule_delays("B4", RP) == RP.delays == rule_delays("A1", RP)
    assert rule_delays("B0", RP) == RP.b0_segments
    assert len(route_combos(ALL, (2, 4), RP)) == 2 * (6 * 3 + 4 + 4 + 3)
    old = mixed(model, RULES)
    assert old.token.shape[-1] == TOKEN_DIM and only_items(answer_heads(old))          # as before v3-M4
    both = mixed(model, ALL)
    assert both.token.shape[-1] == TOKEN_DIM_SPACE and any(isinstance(g, SpaceBatch) for g in both.groups)
    for g, sl in zip(both.groups, both.slices):                          # old tokens: padded with zeros
        tok = both.token[:g.T, sl]
        assert np.array_equal(tok[..., :g.token.shape[-1]], g.token)
        assert isinstance(g, SpaceBatch) or not tok[..., TOKEN_DIM:].any()
    assert mixed(model, RULES, token_dim=TOKEN_DIM_SPACE).token.shape[-1] == TOKEN_DIM_SPACE
    with pytest.raises(ValueError):
        merge_routes(both.groups, model.cortex.E.numpy(), TOKEN_DIM)
    heads = answer_heads(both)
    off = answer_offsets(model.cfg.n_items, RP)
    assert {(lo, hi, col) for lo, hi, _, col in heads} == {(0, off["near"], 0), (off["near"], off["dirs"], 0),
                                                            (off["dirs"], off["dx"], 0), (off["dx"], off["dy"], 0),
                                                            (off["dy"], off["end"], 1)}
    assert sum(rows.sum() for lo, hi, rows, col in heads if col == 0) == both.B          # one first head each


def test_controllers_solve_a_mixed_batch_and_the_answer_loss_is_per_head(model):
    mb = mixed(model, ALL, B=60)
    ro = rollout(model, RouteMixedOraclePFC(model, mb, scale=50.0, cp=CP), mb, labels=True, cp=CP)
    sc = score(ro, mb)
    assert sc["episode_correct"].all() and sc["answer_agree"] == 1.0
    assert float(losses(ro, mb, 1.0, 0.0)["total"]) < 1e-12
    assert ro.y.shape[-1] == answer_offsets(model.cfg.n_items, RP)["end"] and ro.pred2 is not None
    # scale 1: every head's cross-entropy is that of one logit 1 among n zeros, and B1 adds its two heads
    ro = rollout(model, RouteMixedOraclePFC(model, mb, scale=1.0, cp=CP), mb, labels=True, cp=CP)
    ce = lambda n: float(np.log(np.e + n - 1) - 1.0)
    want = {"B1": ce(7) + ce(15), "B3": ce(2), "B4": ce(4)}
    from hpcpfc_lab.tasks.route_rollout import episode_losses
    per_ep, has = episode_losses(ro, mb)["answer"]
    assert has.all()
    for g, sl in zip(mb.groups, mb.slices):
        assert torch.allclose(per_ep[sl], torch.full_like(per_ep[sl], want.get(g.rule, ce(item_answers(g.n_items)))))
    rules = np.concatenate([[g.rule] * g.B for g in mb.groups])
    b1 = rules == "B1"
    assert (ro.pred2[:, b1] >= 0).any() and (ro.pred2[:, ~b1] == -1).all() and (ro.lab_answer2[:, ~b1] == -1).all()


def test_the_widened_pfc_computes_what_the_old_one_did(model, tmp_path):
    old = make_route_pfc(model, 3)
    with torch.no_grad():                                               # any "trained" values
        for p in old.parameters():
            p.add_(0.05 * torch.randn_like(p))
    opt = make_optimizer(model, old, st.load_space_train_config(RAW).train)
    path = tmp_path / "m3" / "checkpoints" / "final.pt"
    save_checkpoint(path, 123, model, old, opt, None, None, extra={"stop": "consolidated"})
    cfg = st.load_space_train_config(RAW)
    assert st.init_checkpoint(cfg, 0, tmp_path / "m3") == path
    new = st.make_space_pfc(model, RP, 3)
    info = st.init_from_m3(path, model, new)
    assert info["step"] == 123 and info["widened"] == ["pfc.gru.weight_ih"]
    assert info["new"] == ["pfc.W_y.bias", "pfc.W_y.weight"] and "hpc.exit1.weight" in info["copied"]
    w = new.gru.weight_ih
    assert torch.equal(w[:, :TOKEN_DIM], old.gru.weight_ih[:, :TOKEN_DIM]) and not w[:, TOKEN_DIM:TOKEN_DIM_SPACE].any()
    assert torch.equal(w[:, TOKEN_DIM_SPACE:], old.gru.weight_ih[:, TOKEN_DIM:])
    assert new.W_y.weight.shape == (28, model.cfg.n_z)
    # the six old rules: the same episodes through both, with the same noise
    groups = sample_route_groups(make_rng(5, 82), route_combos(RULES, (2, 4), RP), 30, model.cfg.n_items, RP, "train",
                                 "train", model.cortex.E.numpy(), (1, 6))
    E = model.cortex.E.numpy()
    with torch.no_grad():
        torch.manual_seed(9)
        a = rollout(model, old, merge_routes(groups, E), labels=True, cp=CP)
        torch.manual_seed(9)
        b = rollout(model, new, merge_routes(groups, E, TOKEN_DIM_SPACE), labels=True, cp=CP)
    assert np.array_equal(a.cmd, b.cmd) and np.array_equal(a.cue, b.cue) and np.array_equal(a.pred, b.pred)
    assert torch.allclose(a.y, b.y, atol=1e-9) and b.heads is None       # old rules only: the item logits


def test_run_eval_rows(model):
    cfg = st.load_space_train_config(small_config())
    pfc = st.make_space_pfc(model, RP, 0)
    ev = st.periodic_eval(model, pfc, cfg, 0, 0)
    rows = ev["rows"]
    by_rule = lambda r: [x for x in rows if x["rule"] == r and x["split"] == "train" and x["L"] == 2]
    assert [x["delay"] for x in by_rule("B1")] == [0, 1, 2, 3] and [x["delay"] for x in by_rule("B4")] == [0, 5, 20]
    assert sum(x["n"] for x in by_rule("B1")) == 4 == sum(x["n"] for x in by_rule("A1"))
    assert {"n_empty", "correct_empty"} <= set(by_rule("B1")[0]) and "n_plain" not in by_rule("B1")[0]
    assert {"n_plain", "correct_plain", "n_empty"} <= set(by_rule("B3")[0]) and "n_empty" not in by_rule("B4")[0]
    assert {"n_item", "n_none"} <= set(by_rule("B0")[0]) and "n_far" in by_rule("B2")[0]
    assert {r["split"] for r in rows} == {"train", "test_region"}
    lines = st.format_eval(ev, cfg)
    assert any("train B3 no shortcut" in ln for ln in lines) and any("test_region B1 me empty" in ln for ln in lines)
    fe = st.final_eval(model, pfc, cfg, 0)
    row = [x for x in fe["rows"] if x["rule"] == "B3"][0]
    assert len(row["ok"]) == row["n"] == 1 and len(row["shortcut"]) == 1 and len(row["me_empty"]) == 1
    verdict, lines = st.final_report(fe, cfg, cfg.raw, 0, {"step": 0, "stop": "max_steps"})
    assert not verdict["pass"] and all(f[0] == "train" for f in verdict["failed"])   # judged on the training split


class _Clock:
    """time.time() that advances one second per call."""

    def __init__(self):
        self.t = 0.0

    def time(self):
        self.t += 1.0
        return self.t

    perf_counter = staticmethod(__import__("time").perf_counter)


def _fresh(seed=0):
    model = build_model(preset_config("v3.3", n_a=16), seed)
    cfg = st.load_space_train_config(small_config())
    pfc = st.make_space_pfc(model, RP, seed)
    setup_exit1(model, {"freeze": True}, seed)
    return model, pfc, cfg


def test_train_pause_and_resume_repeats_the_uninterrupted_run(tmp_path, monkeypatch):
    model, pfc, cfg = _fresh()
    res = st.train(model, pfc, cfg, 0, tmp_path / "a", log=lambda s: None)
    assert res == {"step": 4, "stop": "max_steps", "curriculum": res["curriculum"], "paused": False}
    assert (tmp_path / "a" / "checkpoints" / "final.pt").exists()
    hist = json.loads((tmp_path / "a" / "history.json").read_text())
    assert len(hist["total"]) == 4 and len(json.loads((tmp_path / "a" / "evals.json").read_text())) == 3
    assert not model.exit1.weight.requires_grad                         # the frozen P_r is not trained
    want = {n: p.detach().clone() for n, p in pfc.named_parameters()}

    monkeypatch.setattr(st, "time", _Clock())
    model, pfc, cfg = _fresh()
    res = st.train(model, pfc, cfg, 0, tmp_path / "b", log=lambda s: None, hours=3.5 / 3600)
    assert res["paused"] and res["stop"] is None and 0 < res["step"] < 4
    assert not (tmp_path / "b" / "checkpoints" / "final.pt").exists()
    model, pfc, cfg = _fresh()
    res = st.train(model, pfc, cfg, 0, tmp_path / "b", resume=True, log=lambda s: None)
    assert res["step"] == 4 and not res["paused"]
    for n, p in pfc.named_parameters():
        assert torch.equal(p, want[n]), n
    assert json.loads((tmp_path / "b" / "history.json").read_text())["total"] == hist["total"]


def test_continue_a_finished_run(tmp_path):
    """scripts/v3_m4_continue.py: the copied latest.pt and the continued config train on from the last step."""
    from scripts.v3_m4_continue import prepare

    model, pfc, cfg = _fresh()
    st.train(model, pfc, cfg, 0, tmp_path / "a", log=lambda s: None)
    (tmp_path / "a" / "run_meta.json").write_text(json.dumps({"config": cfg.raw, "seed": 0}))
    got = prepare(tmp_path / "a", tmp_path / "b", steps=3, lr_scale=0.1)
    raw = got["config"]
    assert raw["curriculum"]["max_steps"] == 7 and raw["train"]["lr"] == pytest.approx(cfg.raw["train"]["lr"] * 0.1)
    assert raw["continue"]["from_step"] == 4 and raw["continue"]["from_stop"] == "max_steps" and got["seed"] == 0
    assert cfg.raw["curriculum"]["max_steps"] == 4                        # the source's config is not changed
    before = {n: p.detach().clone() for n, p in pfc.named_parameters()}
    model, pfc, _ = _fresh()
    c2 = st.load_space_train_config(raw)
    res = st.train(model, pfc, c2, 0, tmp_path / "b", resume=True, log=lambda s: None)
    assert res["step"] == 7 and res["stop"] == "max_steps" and not res["paused"]
    hist = json.loads((tmp_path / "b" / "history.json").read_text())
    assert len(hist["total"]) == 7                                       # the source's 4 steps and 3 more
    assert hist["total"][:4] == json.loads((tmp_path / "a" / "history.json").read_text())["total"]
    assert any(not torch.equal(p, before[n]) for n, p in pfc.named_parameters())
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path / "missing", tmp_path / "c", 3, 1.0)
    with pytest.raises(ValueError):
        prepare(tmp_path / "a", tmp_path / "c", 0, 1.0)
