"""Training on the field grid (hpcpfc_lab.tasks.route_grid_train): config, batches of the trained cells, the PFC per
token mode, evaluation rows with the error breakdown, the annealing phase, pause and resume."""

import json

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import load_json, preset_config
from hpcpfc_lab.tasks import route_grid_train as gt
from hpcpfc_lab.tasks.route_grid import CELL_NAMES, SPLITS, GridParams, token_dim
from hpcpfc_lab.tasks.route_rollout import RouteMixedOraclePFC, losses, rollout, score
from hpcpfc_lab.tasks.route_train import setup_exit1
from hpcpfc_lab.tasks.seq import make_rng

RAW = load_json("configs/v3/grid_train.json")


def small_config(**grid):
    raw = json.loads(json.dumps(RAW))
    raw["grid"].update(grid)
    raw["train"].update({"batch": 12, "lengths": [2, 3]})
    raw["curriculum"].update({"levels": [[2, 3]], "max_steps": 4})
    raw["anneal"].update({"steps": 2})
    raw["eval"].update({"lengths": [2, 3, 8], "every": 2, "n": 3, "final_n": 1, "batch_max": 64, "chunk": 5})
    raw["run"].update({"checkpoint_every": 1, "keep_every": None})
    return raw


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.3", n_a=16), 0)


def test_config():
    c = gt.load_grid_train_config(RAW)
    assert c.split == "main" and c.grid == GridParams("fields", 0) and c.chunk == 6
    assert c.cells == tuple(n for n in CELL_NAMES if n not in SPLITS["main"])
    assert c.anneal.steps == 3000 and c.anneal.lr_scale == 0.1 and c.train.lr_warmup == 0
    assert c.exit1["pretrained"].endswith("exit1_x32.pt") and c.model.n_a == 16
    for split in SPLITS:
        assert len(gt.load_grid_train_config({**RAW, "grid": {"split": split}}).cells) == 12 - len(SPLITS[split])


@pytest.mark.parametrize("mode", ["fields", "onehot", "random"])
def test_batches_hold_the_trained_cells_only(model, mode):
    c = gt.load_grid_train_config(small_config(token=mode))
    mb = gt.draw_batch(model, c, make_rng(0, 1))
    assert {g.rule for g in mb.groups} <= set(c.cells) and mb.B == 12
    assert mb.token.shape[-1] == token_dim(mode)
    pfc = gt.make_grid_pfc(model, c.grid, 0)
    assert pfc.token_dim == token_dim(mode)
    big = gt.draw_batch(model, gt.load_grid_train_config({**small_config(token=mode), "train": {
        **small_config()["train"], "batch": 400}}), make_rng(0, 2))
    assert {g.rule for g in big.groups} == set(c.cells)              # every trained cell is drawn


def test_controllers_in_pfcs_place_have_zero_loss(model):
    c = gt.load_grid_train_config(small_config(split="full"))
    mb = gt.draw_batch(model, c, make_rng(0, 3))
    with torch.no_grad():
        ro = rollout(model, RouteMixedOraclePFC(model, mb, scale=30.0, cp=c.controller), mb, cp=c.controller)
    assert score(ro, mb)["episode_correct"].all()
    lo = losses(ro, mb, 1.0, 0.0)
    assert float(lo["answer"]) < 1e-6 and float(lo["cmd"]) < 1e-6 and float(lo["cue"]) < 1e-6


def test_eval_conditions():
    c = gt.load_grid_train_config(small_config())
    conds = gt.eval_conditions(c.eval, c.route, c.train.k_max)
    tr = [x for x in conds if x["split"] == "train"]
    assert len(tr) == 12 * 3 and {x["rule"] for x in tr} == set(CELL_NAMES)
    ex = [x for x in conds if x["split"] == "k_extrap"]
    assert {x["rule"] for x in ex} == {"BEGIN+k", "END-k", "X+k", "X-k"} and {x["L"] for x in ex} == {8}
    assert all(x["k_range"] == (7, 8) for x in ex)


def test_run_eval_rows_and_breakdown(model):
    """The scripted controllers in PFC's place: every row right; the breakdown says each cell follows itself; the
    chunks do not change the episodes."""
    c = gt.load_grid_train_config(small_config())
    conds = [x for x in gt.eval_conditions(c.eval, c.route, c.train.k_max) if x["split"] == "train" and x["L"] == 3]
    rows_by_chunk = {}
    for chunk in (None, 5):
        c2 = gt.GridTrainConfig(**{**c.__dict__, "chunk": chunk})
        orig = gt.rollout

        def patched(model_, pfc_, mb, labels=True, cp=None, **kw):     # the controllers of each rollout's batch
            return orig(model_, RouteMixedOraclePFC(model_, mb, cp=cp), mb, labels=labels, cp=cp, **kw)

        gt.rollout = patched
        try:
            rows = gt.run_eval(model, None, c2, conds, [2, 1, 1], make_rng(0, 4), 0, keep_episodes=True,
                               breakdown=True)
        finally:
            gt.rollout = orig
        rows_by_chunk[chunk] = rows
        assert len(rows) == 12 * 3 and all(r["acc"] == 1.0 for r in rows)
        for r in rows:
            assert r["follow_all"].get(r["rule"]) == r["n"] and not r["follow_wrong"]
            assert r["held_out"] == (r["rule"] in SPLITS["main"])
            assert ("k" in r) == r["rule"].endswith("k") and ("x" in r) == r["rule"].startswith("X")
    strip = lambda rs: [{k: v for k, v in r.items()} for r in rs]
    assert strip(rows_by_chunk[None]) == strip(rows_by_chunk[5])


class _Clock:
    """time.time() that advances one second per call."""

    def __init__(self):
        self.t = 0.0

    def time(self):
        self.t += 1.0
        return self.t

    perf_counter = staticmethod(__import__("time").perf_counter)


def _fresh(seed=0, **grid):
    model = build_model(preset_config("v3.3", n_a=16), seed)
    cfg = gt.load_grid_train_config(small_config(**grid))
    pfc = gt.make_grid_pfc(model, cfg.grid, seed)
    setup_exit1(model, {"freeze": True}, seed)
    return model, pfc, cfg


def test_train_anneal_pause_and_resume(tmp_path, monkeypatch):
    model, pfc, cfg = _fresh()
    res = gt.train(model, pfc, cfg, 0, tmp_path / "a", log=lambda s: None)
    assert res["step"] == 6 and res["stop"] == "max_steps+anneal" and res["anneal_from"] == 4 and not res["paused"]
    ck = torch.load(tmp_path / "a" / "checkpoints" / "final.pt", weights_only=False)
    assert ck["stop"] == "max_steps+anneal" and ck["anneal_from"] == 4
    hist = json.loads((tmp_path / "a" / "history.json").read_text())
    assert len(hist["total"]) == 6 and len(json.loads((tmp_path / "a" / "evals.json").read_text())) == 4
    want = {n: p.detach().clone() for n, p in pfc.named_parameters()}

    monkeypatch.setattr(gt, "time", _Clock())
    model, pfc, cfg = _fresh()
    res = gt.train(model, pfc, cfg, 0, tmp_path / "b", log=lambda s: None, hours=4.5 / 3600)
    assert res["paused"] and res["stop"] is None and 0 < res["step"] < 6
    model, pfc, cfg = _fresh()
    res = gt.train(model, pfc, cfg, 0, tmp_path / "b", resume=True, log=lambda s: None)
    assert res["step"] == 6 and res["stop"] == "max_steps+anneal" and res["anneal_from"] == 4
    for n, p in pfc.named_parameters():
        assert torch.equal(p, want[n]), n
    assert json.loads((tmp_path / "b" / "history.json").read_text())["total"] == hist["total"]


def test_final_eval_and_report(tmp_path):
    model, pfc, cfg = _fresh(token="onehot")
    res = gt.train(model, pfc, cfg, 0, tmp_path / "a", log=lambda s: None)
    fe = gt.final_eval(model, pfc, cfg, 0)
    assert {r["split"] for r in fe["rows"]} == {"train", "test_region", "k_extrap"}
    assert all("follow_wrong" in r and "start_wrong" in r for r in fe["rows"])
    verdict, lines = gt.final_report(fe, cfg, cfg.raw, 0, res)
    assert set(verdict["zero_shot"]) == set(SPLITS["main"])
    assert any(line.startswith("zero-shot END-k") for line in lines)
    assert np.isfinite([v for v in verdict["zero_shot"].values()]).all()
