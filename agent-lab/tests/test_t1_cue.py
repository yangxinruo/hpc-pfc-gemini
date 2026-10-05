"""T1 variant 1 with a trained PFC: LEC -> CA3 pattern completion in the bridge (pfc.bridge.HPCBatch.complete),
batches, the scripted hand-set commands, the rollout and its cuts, losses, training and evaluation (t1_cue) and the
no-training check (t1_cue_check), on small settings."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.hpc.episode import scaffold_fixed_points
from hpcpfc_lab.pfc.bridge import HPCBatch, stay_action
from hpcpfc_lab.t1_cue import (ScriptedCue, cue_config_from_raw, eval_batch, evaluate, jump_action, load_t1_cue_config,
                               losses, make_batch, make_model, n_actions, rollout, train, trial_metrics)
from hpcpfc_lab.t1_cue_check import cue_check, evaluate_checks
from hpcpfc_lab.t1_rnn import build_world
from hpcpfc_lab.t1_task import sample_placements

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "t1_cue"
HPC = {1: {"periods": [9, 16, 25], "dim": 1, "n_place": 150, "conn_prob": 0.6, "theta": 0.5, "n_sensory": 300},
       2: {"periods": [3, 4, 5], "dim": 2, "n_place": 150, "conn_prob": 0.6, "theta": 0.5, "n_sensory": 300}}
T1 = {1: {"env_size": 40, "k_values": [1, 2, 3, 5], "n_per_k": 12},
      2: {"env_size": 6, "env_lower": [2, 3], "k_values": [1, 2, 4], "n_per_k": 12}}


def _raw(dim: int, **sections) -> dict:
    raw = {"hpc": HPC[dim], "t1": T1[dim], "task": {"n_items": 48},
           "cue": {"eval_flip": [0.3]},
           "pfc": {"cell": "gru", "hidden": 16, "readback_rank": None, "readback_v": "learned", "content_rank": None,
                   "content_source": "goal"},
           "split": {"n_val_envs": 4, "n_test_envs": 6},
           "train": {"n_steps": 4, "n_per_k": 4, "eval_every": 2, "checkpoint_every": 2, "n_val_per_k": 4,
                     "torch_threads": 1},
           "eval": {"velocity_q": [0.1]},
           "check": {"n_envs": 4, "flip_fracs": [0.3], "content_ranks": [4, 48], "velocity_q": [0.1]}, "seeds": [0]}
    for sec, d in sections.items():
        raw[sec] = {**raw.get(sec, {}), **d}
    return raw


@pytest.fixture(scope="module", params=[1, 2])
def world(request):
    return build_world(cue_config_from_raw(_raw(request.param)), 0)


# --- the bridge's pattern completion ---------------------------------------------------------------

def test_completion_matches_episode_memory(world):
    rng = np.random.default_rng(1)
    room, K = world.room, world.conf.task.n_items
    env = sample_placements(6, room.n_positions, K, rng)
    a = rng.integers(0, room.n_positions, size=6)
    X = world.vocab[:, env[np.arange(6), a]]
    for cue in (X, np.where(rng.random(X.shape) < 0.3, -X, X), 0.5 * X + 0.1 * rng.standard_normal(X.shape)):
        hb = HPCBatch(room, world.vocab, env)
        hb.reset(room.route[np.zeros(6, dtype=np.int64)])
        p_in = hb.place_from_lec(cue)
        flat = hb.complete(cue)
        assert np.array_equal(flat, hb.address())
        for j in range(6):
            r = room.memory(world.vocab[:, env[j]]).recall(cue[:, j:j + 1], 1)
            assert np.allclose(r["p_in"][:, 0], p_in[:, j], atol=1e-10)
            assert r["flat"][0] == flat[j]


def test_completion_only_moves_the_selected_trials(world):
    rng = np.random.default_rng(2)
    room = world.room
    env = sample_placements(5, room.n_positions, world.conf.task.n_items, rng)
    hb = HPCBatch(room, world.vocab, env)
    start = room.route[rng.integers(0, room.n_positions, size=5)]
    hb.reset(start)
    before = hb.address()
    which = np.array([True, False, True, False, False])
    X = world.vocab[:, env[:, 3]]                                           # the item at route index 3
    flat = hb.complete(X, which)
    assert len(flat) == 2 and np.array_equal(hb.address()[~which], before[~which])
    assert np.all(hb.address()[which] == room.route_flat[3])               # every room position is a fixed point here
    assert len(hb.complete(X, np.zeros(5, dtype=bool))) == 0


def test_completion_rejects_repeated_items(world):
    room = world.room
    env = np.zeros((1, room.n_positions), dtype=np.int64)
    hb = HPCBatch(room, world.vocab, env)
    hb.reset(room.route[:1])
    with pytest.raises(NotImplementedError):
        hb.complete(world.vocab[:, :1])


# --- batches and the scripted policy -----------------------------------------------------------------

def test_make_batch(world):
    conf = world.conf
    b = make_batch(world, conf.train_k, 3, np.random.default_rng(0))
    n, T, rows = len(b), conf.horizon, np.arange(len(b))
    assert T == max(conf.test_k) + 1 and b.targets.shape == (T, n)
    assert np.all(b.targets[0] == jump_action(world.dim))
    for j in range(n):
        k = b.queries.k[j]
        assert np.all(b.targets[1:k + 1, j] == b.dir_idx[j]) and np.all(b.targets[k + 1:, j] == stay_action(world.dim))
    assert np.array_equal(b.goal_item, b.env_items[rows, b.queries.start_idx])
    assert np.array_equal(b.answer_item, b.env_items[rows, b.queries.answer])
    assert np.all(world.room.route_index(b.current) >= 0)
    assert b.cue.shape == (n, 2 * world.dim + 1)                             # "goal": the cell never sees X
    assert torch.allclose(b.goal_pattern, torch.from_numpy(world.vocab[:, b.goal_item].T.astype(np.float32)))
    w2 = build_world(cue_config_from_raw(_raw(world.dim, pfc={"content_source": "state"})), 0)
    assert make_batch(w2, conf.train_k, 3, np.random.default_rng(0)).cue.shape == (n, 2 * world.dim + 1 + 48)


def test_scripted_exact_cue_is_perfect(world):
    conf = world.conf
    b = eval_batch(world, "test", 4, conf.test_k, 6)
    pol = ScriptedCue(world.vocab, world.dim, conf.k_scale)
    res = rollout(pol, world, b, "closed", record=True)
    m = trial_metrics(world, b, res)
    rec = m["recall_ok"]                         # the small scaffold has room positions that are not fixed points
    fixed = scaffold_fixed_points(world.room.scaffold, world.room.grid.flatten(b.queries.start))
    assert np.array_equal(res["actions"], b.targets) and np.array_equal(rec, fixed) and rec.mean() > 0.5
    assert m["correct"][rec].all()
    assert np.all(res["placed"][0]) and not res["placed"][1:].any()        # LEC holds content only at the jump
    assert np.allclose(m["jump_e_mse"][rec], 0.0)
    walk_e = res["e_mse"][2:][:, m["addr_ok"]]                              # walk: x = 0, e = -s_hat, a clean item
    assert np.allclose(walk_e[np.isin(res["path_flat"][2:][:, m["addr_ok"]], world.room.route_flat)], 1.0)


def test_rollout_cuts(world):
    conf = world.conf
    b = eval_batch(world, "test", 4, conf.test_k, 6)
    pol = ScriptedCue(world.vocab, world.dim, conf.k_scale)
    p_flat = world.room.grid.flatten(b.current)
    rc = rollout(pol, world, b, "closed", cut_content=True, record=True)
    assert not rc["placed"].any() and np.array_equal(rc["path_flat"][1], p_flat)
    rn = rollout(pol, world, b, "closed", cut_complete=True, record=True)
    assert rn["placed"][0].all() and np.array_equal(rn["path_flat"], rc["path_flat"])
    mn = trial_metrics(world, b, rn)
    ok = mn["p_kd_item"] >= 0
    assert np.all(mn["answer"][ok] == mn["p_kd_item"][ok])
    rv = rollout(pol, world, b, "closed", cut_velocity=True)
    mv = trial_metrics(world, b, rv)
    assert np.all(mv["answer"][mv["recall_ok"]] == b.goal_item[mv["recall_ok"]])
    rr = rollout(pol, world, b, "closed", cut_readback=True)
    assert len(np.unique(trial_metrics(world, b, rr)["answer"])) == 1
    rf = rollout(pol, world, b, "closed", flip=0.2, flip_rng=np.random.default_rng(0), record=True)
    mf = trial_metrics(world, b, rf)
    assert np.all(mf["jump_e_mse"][mf["recall_ok"]] > 0.4)                   # ~ 4 f where the recall is right
    with pytest.raises(ValueError):
        rollout(pol, world, b, "closed", flip=0.2)


def test_no_content_channel_cannot_jump_anywhere(world):
    w = build_world(cue_config_from_raw(_raw(world.dim, pfc={"content_rank": 0})), 0)
    b = eval_batch(w, "test", 4, w.conf.test_k, 3)
    res = rollout(ScriptedCue(w.vocab, w.dim, w.conf.k_scale, content="none"), w, b, "closed")
    assert res["content"] is None and not res["placed"].any()
    assert np.array_equal(res["path_flat"][1], w.room.grid.flatten(b.current))


def test_losses_and_detach(world):
    conf = world.conf
    b = make_batch(world, conf.train_k, 3, np.random.default_rng(0))
    model = make_model(world)
    assert model.velocity_head.out_features == n_actions(world.dim) and model.answer_head.out_features == 48
    with torch.no_grad():
        model.content_W.normal_()
    res = rollout(model, world, b, "teacher", record=True)
    ls = losses(res, b, 1.0, 1.0, world.dim)
    c0 = res["content"][0]
    assert torch.isclose(ls["content"], ((c0 - b.goal_pattern) ** 2).mean())    # only the jump step counts
    # detached: the task losses do not reach the content weights; not detached: they do (CA1's e at the jump)
    for detach, reaches in ((True, False), (False, True)):
        model.zero_grad()
        r = rollout(model, world, b, "teacher", detach_content=detach)
        l = losses(r, b, 1.0, 0.0, world.dim)
        (l["action"] + l["answer"]).backward()
        g = model.content_W.grad
        assert (g is not None and bool(g.abs().sum() > 0)) == reaches


def test_content_teacher_places_x_only_in_teacher_mode(world):
    conf = world.conf
    b = make_batch(world, conf.train_k, 3, np.random.default_rng(0))
    model = make_model(world)                                               # s~ = 0 at the start of training
    rt = rollout(model, world, b, "teacher", teacher_content=True)
    mt = trial_metrics(world, b, rt)
    fixed = scaffold_fixed_points(world.room.scaffold, world.room.grid.flatten(b.queries.start))
    assert np.array_equal(mt["recall_ok"], fixed)                           # X itself was the cue
    rc = rollout(model, world, b, "closed", teacher_content=True)
    rc0 = rollout(model, world, b, "closed")
    assert np.array_equal(rc["path_flat"], rc0["path_flat"])                # closed loop: PFC's own s~
    w = build_world(cue_config_from_raw(_raw(world.dim, cue={"content_teacher": True})), 0)
    assert w.conf.cue.content_teacher


# --- training, evaluation, check -----------------------------------------------------------------

def test_training_resume_is_exact(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = train(build_world(cue_config_from_raw(_raw(1)), 0), tmp_path / "a", log=lambda s: None)
    train(build_world(cue_config_from_raw(_raw(1, train={"n_steps": 2})), 0), tmp_path / "b", log=lambda s: None)
    b = train(build_world(cue_config_from_raw(_raw(1)), 0), tmp_path / "b", log=lambda s: None)
    for (na, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), na


def test_training_learns_and_evaluates(tmp_path):
    w = build_world(cue_config_from_raw(_raw(2, train={"n_steps": 30, "eval_every": 10, "checkpoint_every": 30,
                                                         "lr": 0.01})), 0)
    model = train(w, tmp_path, log=lambda s: None)
    log = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert log[-1]["train"]["action"] < log[0]["train"]["action"]
    assert log[-1]["train"]["content"] < log[0]["train"]["content"]
    summary, arrays = evaluate(model, w)
    names = [c["name"] for c in summary["conditions"]]
    assert names == ["teacher", "closed", "cut_readback", "cut_content", "cut_complete", "cut_velocity", "f=0.3",
                     "q=0.1"]
    assert arrays["closed/path_flat"].shape == (w.conf.horizon + 1, summary["n_test"])


def test_cue_check_passes(world):
    summary, _ = cue_check(world)
    failed = [r for r in evaluate_checks(summary) if not r["passed"]]
    assert not failed, failed
    assert summary["content"]["48"]["recall_ok"] == summary["exact"]["recall_ok"]          # r_c = K: s~ = X


def test_shipped_configs_and_validation():
    for path in sorted(CONFIGS.glob("*.json")):
        conf, _ = load_t1_cue_config(path)
        assert conf.horizon == max(conf.test_k) + 1
        assert conf.lr_readback == pytest.approx(1e-4)
        assert conf.pfc.content_source == "goal" and conf.pfc.content_rank is None
    with pytest.raises(ValueError):
        cue_config_from_raw(_raw(1, task={"horizon": 5}))                       # must be at least k_max + 1
    with pytest.raises(ValueError):
        cue_config_from_raw(_raw(1, cue={"eval_flip": [0.0]}))
