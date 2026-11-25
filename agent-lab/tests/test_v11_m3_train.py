"""M3 training: mixed batches with rooms (token, answer heads), the oracle and losses through the mixed pipeline,
extending a stage-A PFC, the stop rule, and the training loop (pause and resume)."""

import copy
import dataclasses
import json

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.tasks.curriculum import CurriculumParams, CurriculumState
from hpcpfc_lab.tasks.m2_train import save_checkpoint
from hpcpfc_lab.model.exit1_decode import h_features
from hpcpfc_lab.tasks.m3_train import (check_stop, draw_batch_ab, load_extended, load_m3_train_config,
                                       load_pretrained_exit1, make_pfc_ab, n_answers_ab, room_eval_conditions,
                                       run_room_eval, train)
from hpcpfc_lab.tasks.mixed import (DIR_OFFSET, K_INDEX, ROOM_RULE_OFFSET, TOKEN_DIM, TOKEN_DIM_AB, a4_strategies,
                                    merge, sample_groups)
from hpcpfc_lab.tasks.room import ROOM_RULES, RoomParams, answer_offsets, make_room_batch
from hpcpfc_lab.tasks.rollout import MixedOraclePFC, losses, rollout, score
from hpcpfc_lab.tasks.seq import SeqParams, make_batch, make_rng
from hpcpfc_lab.tasks.train import make_pfc

N_ITEMS = 100


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(blank_tau=0.05), seed=2)      # seed 2's scaffold has no non-fixed point


def room(rule, n=5, K=4, D=5, B=6, seed=0, side=60):
    return make_room_batch(rule, n, K, D, B, make_rng(seed, 1), N_ITEMS, side, (0, 30), (0, 80))


def seq(rule, L=4, D=0, B=3, seed=0):
    return make_batch(rule, L, D, B, make_rng(seed, 2), N_ITEMS, 60, (0, 30), (0, 80), 4, (1, 8))


def test_merge_with_rooms_token_and_heads():
    groups = [seq("A1"), seq("A4"), room("B1"), room("B2", n=7), room("B3"), room("B4")]
    mb = merge(groups, a4_strategies(groups))
    n_ans = n_answers_ab(ModelConfig(), RoomParams())
    assert mb.token.shape[-1] == TOKEN_DIM_AB and mb.legal.shape == (mb.B, n_ans) == mb.legal2.shape
    off = answer_offsets(N_ITEMS, 8)
    sl = dict(zip([g.rule for g in groups], mb.slices))
    b1, b2 = groups[2], groups[3]
    # B1: dx on the first head, dy on the second
    assert mb.legal[sl["B1"].start, off["dx"]:off["dy"]].all() and mb.legal[sl["B1"].start].sum() == 17
    assert mb.legal2[sl["B1"].start, off["dy"]:off["end"]].all() and mb.legal2[sl["B1"].start].sum() == 17
    assert (mb.target2[b1.T - 1, sl["B1"]] == b1.target[-1, :, 1]).all()
    # B3 on A4's two classes; A rows widened, no second head
    assert (mb.legal[sl["B3"].start] == mb.legal[sl["A4"].start]).all()
    assert not mb.legal2[sl["A1"]].any() and (mb.target2[:, sl["A1"]] == -1).all()
    # tokens: A's stage-B entries zero; B2's rule, k and direction from the query on
    assert (mb.token[:, sl["A1"], TOKEN_DIM:] == 0).all()
    tq = b2.t_query
    tok = mb.token[:, sl["B2"]]
    assert (tok[tq:, :, ROOM_RULE_OFFSET + ROOM_RULES.index("B2")] == 1).all() and (tok[:tq, :, TOKEN_DIM:] == 0).all()
    assert np.allclose(tok[tq, :, K_INDEX], b2.k / 24)
    assert (tok[tq, np.arange(b2.B), DIR_OFFSET + b2.d] == 1).all() and tok[tq, :, DIR_OFFSET:].sum() == b2.B
    assert (tok[b2.T:, :, :] == 0).all()                        # padding
    assert (mb.start[sl["B1"]] == b1.lower).all()
    assert mb.aux[sl["B1"]].all() and not mb.aux[sl["A4"]].any()


def test_merge_without_rooms_is_stage_a():
    mb = merge([seq("A1"), seq("A3")])
    assert mb.token.shape[-1] == TOKEN_DIM and mb.target2 is None and mb.legal2 is None
    wide = merge([seq("A1"), seq("A3")], None, 24, TOKEN_DIM_AB, 143)
    assert (wide.token[..., :TOKEN_DIM] == mb.token).all() and (wide.legal[:, :mb.legal.shape[1]] == mb.legal).all()


def test_oracle_through_mixed_pipeline(model):
    groups = [seq("A2", L=6), seq("A5")] + [room(r, n=n, D=D, seed=i) for i, (r, n, D) in
                                            enumerate([(r, n, D) for r in ROOM_RULES for n in (5, 9) for D in (0, 20)])]
    mb = merge(groups, a4_strategies(groups), 24, TOKEN_DIM_AB, n_answers_ab(model.cfg, RoomParams()))
    with torch.no_grad():
        ro = rollout(model, MixedOraclePFC(model, mb, scale=30.0), mb, labels=True)
    sc = score(ro, mb)
    assert sc["episode_acc"] == 1.0 and sc["cmd_agree"] == 1.0
    lo = losses(ro, mb, 1.0, 0.0)
    assert float(lo["answer"]) < 1e-9 and float(lo["cmd"]) < 1e-9 and float(lo["cue"]) < 1e-9
    # a wrong second head alone makes a B1 episode wrong
    b1 = [i for i, g in enumerate(mb.groups) if g.rule == "B1"][0]
    sl = mb.slices[b1]
    ro.pred2[:, sl.start] = (ro.pred2[:, sl.start] + 1)
    assert not score(ro, mb)["episode_correct"][sl.start]
    assert ro.nu is not None and (ro.nu[0] > 0.99).all()       # nothing written yet at step 0


def test_load_extended_keeps_stage_a(tmp_path, model):
    torch.manual_seed(0)
    old = make_pfc(model, 3)
    save_checkpoint(tmp_path / "src.pt", 7, model, old, torch.optim.Adam(old.parameters()), None, None)
    new = make_pfc_ab(model, RoomParams(), 5)
    fresh_col = new.gru.weight_ih[:, TOKEN_DIM:TOKEN_DIM_AB].detach().clone()
    load_extended(tmp_path / "src.pt", model, new)
    assert torch.equal(new.gru.weight_ih[:, :TOKEN_DIM], old.gru.weight_ih[:, :TOKEN_DIM])
    assert torch.equal(new.gru.weight_ih[:, TOKEN_DIM_AB:], old.gru.weight_ih[:, TOKEN_DIM:])
    assert torch.equal(new.gru.weight_ih[:, TOKEN_DIM:TOKEN_DIM_AB], fresh_col)
    assert torch.equal(new.W_y.weight[:2], old.W_y.weight) and new.W_y.weight.shape[0] == 40
    groups = [seq("A1", L=3), seq("A4", L=3)]
    outs = []
    for pfc, td, na in ((old, TOKEN_DIM, None), (new, TOKEN_DIM_AB, 143)):
        mb = merge(groups, a4_strategies(groups), 24, td, na)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(1)
            outs.append(rollout(model, pfc, mb, labels=False))
    assert (outs[0].cmd == outs[1].cmd).all() and (outs[0].pred == outs[1].pred).all()
    assert torch.allclose(outs[0].y, outs[1].y[..., :105], atol=1e-12)


def test_check_stop():
    cp = CurriculumParams(levels=((2, 3),), patience=2, criterion=0.9, consolidate_steps=10,
                          fail_check=({"rule": "B1", "step": 4, "below": 0.5},))
    st = CurriculumState()
    acc_a = {("A1", 2): 1.0, ("A1", 3): 0.95}
    b_conds = [("B0", 5, 2), ("B1", 5, 2)]
    out = check_stop(cp, st, 0, acc_a, {("B0", 5, 2): 1.0, ("B1", 5, 2): 0.8}, ("A1",), b_conds)
    assert not out["pass"] and out["min_b"] == 0.8 and out["min_a"] == 0.95
    check_stop(cp, st, 2, acc_a, {("B0", 5, 2): 1.0, ("B1", 5, 2): 0.92}, ("A1",), b_conds)
    out = check_stop(cp, st, 4, acc_a, {("B0", 5, 2): 1.0, ("B1", 5, 2): 0.92}, ("A1",), b_conds)
    assert out["event"] == "last_passed" and st.passed_last_at == 4 and not st.failed
    st2 = CurriculumState()
    out = check_stop(cp, st2, 4, acc_a, {("B0", 5, 2): 1.0, ("B1", 5, 2): 0.3}, ("A1",), b_conds)
    assert out["event"] == "failed" and st2.failed
    with pytest.raises(KeyError):
        check_stop(cp, CurriculumState(), 0, acc_a, {("B0", 5, 2): 1.0}, ("A1",), b_conds)


def tiny_raw(max_steps=4):
    return {
        "model": {"blank_tau": 0.05, "noise_sigma": 0.05},
        "seq": {"lengths": [2, 3, 4, 24], "delays": [0, 5], "item_sets": {"train": [0, 80], "test": [80, 100],
                                                                        "all": [0, 100]}},
        "rooms": {"sides": [5], "n_objects": [2, 4], "walks": [0, 5],
                  "item_sets": {"train": [0, 80], "test": [80, 100], "all": [0, 100]}},
        "train": {"rules": ["A1", "A4"], "delays": [0, 5], "items": "all", "batch": 2, "k_max": 8,
                  "resample_items": True, "rl_rules": ["A4"], "rl_batch": 2, "rl_entropy_cmd": 0.01,
                  "lr_warmup": 3, "rl_cue_label": 1.0},
        "rooms_train": {"rules": ["B0", "B1"], "sides": [5], "n_objects": [2], "walks": [0, 5], "batch": 3},
        "curriculum": {"levels": [[2, 3]], "patience": 1, "consolidate_steps": 2, "max_steps": max_steps},
        "eval": {"lengths": [2, 3], "splits": {"train": {"region": "train", "items": "all", "k": "train",
                                                         "embeddings": "episode"}},
                 "every": 2, "n": 2, "final_n": 1, "batch_max": 16, "periodic_splits": ["train"]},
        "rooms_eval": {"n_objects": [2], "splits": {"train": {"region": "train", "items": "all",
                                                              "embeddings": "episode"}},
                       "periodic_splits": ["train"], "n": 2, "final_n": 1},
        "run": {"checkpoint_every": 2, "log_every": 2},
        "init": {"model_seed": 0}, "seeds": [0],
    }


def test_train_pause_and_resume_repeat_the_run(tmp_path):
    torch.set_num_threads(1)
    c = load_m3_train_config(tiny_raw())
    def fresh():
        m = build_model(c.model, 0)
        return m, make_pfc_ab(m, c.rooms, 1)
    m, p = fresh()
    whole = train(m, p, c, 1, tmp_path / "whole", log=lambda s: None)
    m, p = fresh()
    first = train(m, p, c, 1, tmp_path / "split", log=lambda s: None, deadline=0.0)
    assert first["paused"] and first["step"] == 0
    m, p = fresh()
    rest = train(m, p, c, 1, tmp_path / "split", resume=True, log=lambda s: None)
    assert whole["step"] == rest["step"] and whole["stop"] == rest["stop"]
    h1 = json.loads((tmp_path / "whole" / "history.json").read_text())
    h2 = json.loads((tmp_path / "split" / "history.json").read_text())
    for k in ("total", "answer", "episode_acc", "grad_norm"):
        assert np.array_equal(np.asarray(h1[k]), np.asarray(h2[k]), equal_nan=True), k
    ev = json.loads((tmp_path / "whole" / "evals.json").read_text())
    assert ev[0]["room_rows"] and {r["rule"] for r in ev[0]["room_rows"]} == {"B0", "B1"}


def test_continue_after_fail_check_repeats_the_run(tmp_path):
    torch.set_num_threads(1)
    def run(below, path, **kw):
        raw = tiny_raw(max_steps=8)
        raw["curriculum"]["fail_check"] = [{"rule": "B1", "step": 2, "below": below}]
        c = load_m3_train_config(raw)
        m = build_model(c.model, 0)
        return train(m, make_pfc_ab(m, c.rooms, 1), c, 1, path, log=lambda s: None, **kw)
    whole = run(-1.0, tmp_path / "whole")                                 # the check never fails
    assert whole["stop"] != "failed"
    with pytest.raises(ValueError):
        run(2.0, tmp_path / "whole", resume=True, clear_failed=True)      # that run did not fail
    first = run(2.0, tmp_path / "split")                                   # the check always fails
    assert first["stop"] == "failed" and first["step"] == 2
    second = run(2.0, tmp_path / "split", resume=True, clear_failed=True, pause_at=4)
    assert second["paused"] and second["step"] == 4
    rest = run(2.0, tmp_path / "split", resume=True)                       # the step-2 check is not made again
    assert (rest["step"], rest["stop"]) == (whole["step"], whole["stop"])
    h1 = json.loads((tmp_path / "whole" / "history.json").read_text())
    h2 = json.loads((tmp_path / "split" / "history.json").read_text())
    for k in ("total", "answer", "episode_acc", "grad_norm"):
        assert np.array_equal(np.asarray(h1[k]), np.asarray(h2[k]), equal_nan=True), k


def test_room_eval_rows(model):
    rp = RoomParams(sides=(5,), item_sets={"train": (0, 80), "test": (80, 100), "all": (0, 100)})
    from hpcpfc_lab.tasks.m3_train import RoomEvalParams
    rep = RoomEvalParams(n_objects=(2, 24), periodic_splits=("train", "test_items"))
    conds = room_eval_conditions(rep, rp, ("B0", "B3"), rep.periodic_splits)
    assert {(c["split"], c["K"]) for c in conds} == {("train", 2), ("train", 24), ("test_items", 2)}
    pfc = make_pfc_ab(model, rp, 0)
    rows = run_room_eval(model, pfc, rp, conds[:2], {0: 2, 5: 1}, make_rng(0, 3), 0, 8, keep_episodes=True)
    assert len(rows) == 4 and all(r["n_episodes"] == (2 if r["D"] == 0 else 1) for r in rows)
    assert all(len(r["episodes"]["ok"]) == r["n_episodes"] for r in rows)
    assert all(0 <= r["left"] <= 1 for r in rows)


def test_pretrained_exit1_loaded_scaled_and_frozen(tmp_path):
    torch.set_num_threads(1)
    raw = tiny_raw(max_steps=2)
    raw["exit1"] = {"freeze": True, "match_rms": True}
    c = load_m3_train_config(raw)
    m = build_model(c.model, 0)
    W = torch.randn_like(m.exit1.weight) * 3.0
    torch.save({"weight": W, "model_seed": 0}, tmp_path / "exit1.pt")
    before = m.exit1.weight.detach().clone()
    p = make_pfc_ab(m, c.rooms, 1)
    gru0 = p.gru.weight_hh.detach().clone()
    train(m, p, c, 1, tmp_path / "run", log=lambda s: None, exit1_path=tmp_path / "exit1.pt")
    h = torch.as_tensor(h_features(m), dtype=W.dtype)
    rms = lambda w: float((h @ w.T).pow(2).mean().sqrt())
    assert not m.exit1.weight.requires_grad
    assert torch.allclose(m.exit1.weight / (W * (rms(before) / rms(W))), torch.ones_like(W))   # loaded, rescaled
    assert np.isclose(rms(m.exit1.weight.detach()), rms(before))
    ck = torch.load(tmp_path / "run" / "checkpoints" / "final.pt", weights_only=False)
    assert torch.equal(ck["params"]["hpc.exit1.weight"], m.exit1.weight.detach())           # unchanged by training
    assert not torch.equal(p.gru.weight_hh.detach(), gru0)                                  # PFC did train
    bad = dict(raw, init={"model_seed": 5})
    with pytest.raises(ValueError):
        load_pretrained_exit1(build_model(c.model, 0), load_m3_train_config(bad), tmp_path / "exit1.pt")
