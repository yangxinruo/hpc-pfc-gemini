"""Training-label option relabel_early_jump of tasks.route_dual_train (dual-env replay, 2026-12-04)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.tasks.route_dual_train import (
    DualTrainParams,
    draw_batch,
    dual_train_step,
    load_dual_train_config,
    make_dual_pfc,
    relabel_early_jumps,
)
from hpcpfc_lab.tasks.route_train import make_optimizer
from hpcpfc_lab.tasks.seq import make_rng

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "v35"


def test_option_validation_and_default():
    assert DualTrainParams().relabel_early_jump is False
    with pytest.raises(ValueError, match="exclusive"):
        DualTrainParams(relabel_early_jump=True, mask_early_jump=True)
    assert DualTrainParams(relabel_early_jump=True, mask_early_jump=False).relabel_early_jump


def test_relabel_only_touches_early_steps_of_context_groups():
    T, B = 6, 3
    lab_cmd = np.array([[1, 2, 0]] * T)
    lab_cue = np.zeros((T, B), dtype=np.int64)
    used = np.zeros((T, B), dtype=bool)
    cue = np.arange(T * B).reshape(T, B) + 10
    early = np.zeros((5, 2), dtype=bool)                # context group: 2 episodes, 5 steps (padded to T)
    early[2, 0] = early[4, 1] = True
    ctx = SimpleNamespace(early_trace=early, batch=SimpleNamespace(T=5))
    space = SimpleNamespace(batch=SimpleNamespace(T=6))  # no early_trace: never relabelled
    ro = SimpleNamespace(lab_cmd=lab_cmd.copy(), lab_cue=lab_cue.copy(), lab_cue_used=used.copy(), cue=cue,
                         oracles=SimpleNamespace(slices=[slice(0, 2), slice(2, 3)], oracles=[ctx, space]))
    done = relabel_early_jumps(ro)
    want = np.zeros((T, B), dtype=bool)
    want[2, 0] = want[4, 1] = True
    assert (done == want).all()
    assert (ro.lab_cmd[want] == JUMP).all() and (ro.lab_cmd[~want] == lab_cmd[~want]).all()
    assert (ro.lab_cue[want] == cue[want]).all() and (ro.lab_cue[~want] == 0).all()
    assert ro.lab_cue_used[want].all() and not ro.lab_cue_used[~want].any()


def test_dual_train_step_with_relabel_runs():
    raw = {"preset": "v3.5", "controller": {"rejoin": "direct"},
           "train": {"rules": ["A1", "A5", "B1"], "lengths": [2], "batch": 4, "lr": 1e-4, "max_off_jump_run": 0,
                     "mask_early_jump": False, "relabel_early_jump": True, "min_jump_blank": 0.05}}
    c = load_dual_train_config(raw)
    model = build_model(c.model, seed=0)
    pfc = make_dual_pfc(model, c.route, init_seed=0)
    opt = make_optimizer(model, pfc, c.train)
    torch.manual_seed(0)
    r = dual_train_step(model, pfc, opt, draw_batch(model, c, make_rng(0, 994)), c.train, c.controller)
    assert np.isfinite(r["total"]) and r["episode_acc"] >= 0.0


def test_continuation_configs_differ_only_in_the_early_label():
    ctl = json.loads((CONFIGS / "claude_replay_cont_ctl.json").read_text())
    fix = json.loads((CONFIGS / "claude_replay_cont_early.json").read_text())
    strip = lambda d: {k: (strip(v) if isinstance(v, dict) else v) for k, v in d.items() if not k.startswith("_")}
    a, b = strip(ctl), strip(fix)
    assert a["train"].pop("mask_early_jump") is True and b["train"].pop("mask_early_jump") is False
    assert b["train"].pop("relabel_early_jump") is True and "relabel_early_jump" not in a["train"]
    assert a == b
    c = load_dual_train_config(fix)
    assert c.train.relabel_early_jump and not c.train.mask_early_jump
    assert c.curriculum.criterion > 1.0      # fixed budget: the stop rule can never pass
