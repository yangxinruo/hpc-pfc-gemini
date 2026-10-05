"""T1 variant 2 with a trained PFC: the content channel (pfc.rnn), CA1's output built in torch (pfc.bridge.ca1_z),
batches with present and absent goals, the scripted hand-set rule, outcomes, training and evaluation (t1_seek) and
the no-training check (t1_seek_check), on small settings."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.interface import Readback
from hpcpfc_lab.pfc.bridge import HPCBatch, ca1_tensor, ca1_z, stay_action
from hpcpfc_lab.pfc.rnn import PFCParams, PFCRNN
from hpcpfc_lab.t1_rnn import build_world
from hpcpfc_lab.t1_seek import (SEEK_OUTCOMES, ScriptedSeek, absent_items, eval_batch, evaluate, load_t1_seek_config,
                                make_batch, make_model, rollout, sample_absent_queries, seek_config_from_raw, train,
                                trial_metrics)
from hpcpfc_lab.t1_seek_check import evaluate_checks, seek_check
from hpcpfc_lab.t1_task import sample_placements

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "t1_seek"
HPC = {1: {"periods": [9, 16, 25], "dim": 1, "n_place": 150, "conn_prob": 0.6, "theta": 0.5, "n_sensory": 300},
       2: {"periods": [3, 4, 5], "dim": 2, "n_place": 150, "conn_prob": 0.6, "theta": 0.5, "n_sensory": 300}}
T1 = {1: {"env_size": 40, "k_values": [1, 2, 3, 5], "n_per_k": 12},
      2: {"env_size": 6, "env_lower": [2, 3], "k_values": [1, 2, 4], "n_per_k": 12}}


def _raw(dim: int, **sections) -> dict:
    raw = {"hpc": HPC[dim], "t1": T1[dim], "task": {"n_items": 48},
           "seek": {"extra_steps": 2},
           "pfc": {"cell": "gru", "hidden": 16, "readback_rank": None, "readback_v": "learned", "content_rank": None},
           "split": {"n_val_envs": 4, "n_test_envs": 6},
           "train": {"n_steps": 4, "n_per_k": 4, "eval_every": 2, "checkpoint_every": 2, "n_val_per_k": 4,
                     "torch_threads": 1},
           "eval": {"velocity_q": [0.1]},
           "check": {"n_envs": 4, "ranks": [2, 64], "content_ranks": [4, 48], "velocity_q": [0.1]}, "seeds": [0]}
    for sec, d in sections.items():
        raw[sec] = {**raw.get(sec, {}), **d}
    return raw


@pytest.fixture(scope="module", params=[1, 2])
def world(request):
    return build_world(seek_config_from_raw(_raw(request.param)), 0)


# --- content channel and CA1 in torch ------------------------------------------------------------

@pytest.mark.parametrize("rank,source", [(None, "state"), (3, "state"), (None, "goal"), (3, "goal")])
def test_content_channel_shapes_and_zero_start(rank, source):
    torch.manual_seed(0)
    m = PFCRNN(PFCParams("gru", 8, 4, "learned", content_rank=rank, content_source=source), n_cue=3, n_ca1=20,
               n_actions=3, n_answers=0, n_goal=6)
    h, goal = torch.randn(5, 8), torch.eye(6)[[0, 1, 2, 3, 5]]
    s = m.content(h, goal)
    assert s.shape == (5, 10) and torch.all(s == 0)                    # s~ = 0 at the start of training
    assert m.answer_head is None and m.n_params()["answer_head"] == 0
    n_src = 8 if source == "state" else 6
    assert m.n_params()["content"] == (10 * n_src if rank is None else (10 + n_src) * rank)
    with pytest.raises(RuntimeError):
        m.answer_logits(h)


def test_no_content_channel_keeps_first_form_weights():
    torch.manual_seed(0)
    a = PFCRNN(PFCParams("gru", 8, 4, "learned"), n_cue=3, n_ca1=20, n_actions=3, n_answers=7)
    torch.manual_seed(0)
    b = PFCRNN(PFCParams("gru", 8, 4, "learned", content_rank=2), n_cue=3, n_ca1=20, n_actions=3, n_answers=7)
    assert a.content(torch.zeros(2, 8)) is None and a.n_params()["content"] == 0
    for k, v in a.state_dict().items():
        assert torch.equal(b.state_dict()[k], v), k


def test_content_source_validation():
    with pytest.raises(ValueError):
        PFCParams(content_source="bogus")
    with pytest.raises(ValueError):
        PFCParams(content_rank=-1)
    with pytest.raises(ValueError):
        PFCRNN(PFCParams(content_rank=2, content_source="goal"), n_cue=3, n_ca1=20, n_actions=3, n_answers=0)


def test_ca1_z_matches_numpy_and_carries_gradients(world):
    room = world.room
    env = sample_placements(7, room.n_positions, world.conf.task.n_items, np.random.default_rng(1))
    hb = HPCBatch(room, world.vocab, env)
    pos = np.repeat(room.route[3:4], 7, axis=0)
    x = np.random.default_rng(2).standard_normal((world.vocab.shape[0], 7))
    out = hb.reset(pos, lec=x)
    lec = torch.tensor(x.T, dtype=torch.float32, requires_grad=True)
    z = ca1_z(out["s_hat"], lec)
    assert torch.allclose(z, ca1_tensor(out["out"]), atol=1e-5)
    assert torch.allclose(ca1_z(out["s_hat"]), ca1_tensor(hb.ca1_output()["out"]))
    z[:, world.vocab.shape[0]:].sum().backward()
    assert torch.all(lec.grad == 1)


# --- batches -------------------------------------------------------------------------------------

def test_make_batch_present_and_absent(world):
    conf = world.conf
    b = make_batch(world, conf.train_k, 5, np.random.default_rng(0), n_absent=7)
    n, T, q = len(b), conf.horizon, b.queries
    n_pres = 5 * len(conf.train_k)
    assert n == n_pres + 7 and b.present.sum() == n_pres and not b.present[n_pres:].any()
    rows = np.arange(n)
    assert np.array_equal(b.goal_item[:n_pres], b.env_items[rows[:n_pres], q.answer[:n_pres]])
    assert not np.any(b.env_items[n_pres:] == b.goal_item[n_pres:, None])       # absent goals are not in the env
    stay = stay_action(world.dim)
    for j in range(n):
        if b.present[j]:
            assert np.all(b.targets[:q.k[j], j] == b.dir_idx[j]) and np.all(b.targets[q.k[j]:, j] == stay)
        else:
            assert np.all(b.targets[:, j] == b.dir_idx[j])
    K = conf.task.n_items
    assert b.cue.shape == (n, world.n_moves + K) and b.goal.shape == (n, K)
    assert torch.equal(b.cue[:, world.n_moves:], b.goal) and torch.equal(b.cue[rows, b.dir_idx], torch.ones(n))
    assert torch.equal(b.goal_pattern, torch.tensor(world.vocab[:, b.goal_item].T, dtype=torch.float32))
    assert np.all(world.room.route_index(q.dest) >= 0)                          # absent (start, d) valid too
    tb = eval_batch(world, "test", 6, conf.test_k, 3)
    assert np.array_equal(tb.goal_item, eval_batch(world, "test", 6, conf.test_k, 3).goal_item)
    assert (~tb.present).sum() == 3


def test_variant_2b_cue_has_no_goal():
    w = build_world(seek_config_from_raw(_raw(1, pfc={"content_source": "goal", "content_rank": 4})), 0)
    b = make_batch(w, w.conf.train_k, 2, np.random.default_rng(0), n_absent=2)
    assert b.cue.shape == (len(b), w.n_moves)
    m = make_model(w)
    assert m.cell.w_cue.shape[1] == w.n_moves and m.content_V.shape == (w.conf.task.n_items, 4)


def test_absent_helpers():
    rng = np.random.default_rng(0)
    env = sample_placements(30, 20, 25, rng)
    a = absent_items(env, 25, rng)
    assert not np.any(env == a[:, None])
    w = build_world(seek_config_from_raw(_raw(2)), 0)
    q = sample_absent_queries(w.room.box, [1, 2, 4], 50, np.random.default_rng(1))
    assert len(q) == 50 and set(np.unique(q.k)) <= {1, 2, 4}
    assert np.all(w.room.route_index(q.start) >= 0) and np.all(w.room.route_index(q.dest) >= 0)


# --- scripted rule, rollout, outcomes ------------------------------------------------------------

def test_scripted_full_readback_is_exact(world):
    conf = world.conf
    b = make_batch(world, conf.test_k, 6, np.random.default_rng(3), n_absent=6)
    pol = ScriptedSeek(world.vocab, world.n_moves, Readback.full())
    res = rollout(pol, world, b, "closed", record=True)
    m = trial_metrics(world, b, res)
    assert m["correct"].all() and np.array_equal(res["actions"][:, b.present], b.targets[:, b.present])
    assert np.all(m["answer"][~b.present] == -1)
    assert np.array_equal(m["answer"][b.present], b.queries.k[b.present])
    est = np.stack(pol.last_state["est_hist"])
    assert np.max(np.abs(est[1:] - res["e_mse"][1:])) < 1e-4
    assert np.all(np.isfinite(res["content_err"])) and np.max(res["content_err"]) < 1e-6


def test_redundancy_of_the_content_channel(world):
    """s~ = X with r* = V^T[X; 0] and s~ = 0 with r* = V^T[X; -X] give the same estimates from step 1 on."""
    conf = world.conf
    b = make_batch(world, conf.test_k, 6, np.random.default_rng(3), n_absent=6)
    rb = Readback.random(world.vocab.shape[0], 3, np.random.default_rng(0))
    p1 = ScriptedSeek(world.vocab, world.n_moves, rb, content="goal", reference="content")
    p2 = ScriptedSeek(world.vocab, world.n_moves, rb, content="none", reference="goal")
    r1, r2 = rollout(p1, world, b, "closed"), rollout(p2, world, b, "closed")
    assert np.array_equal(r1["actions"], r2["actions"])
    e1, e2 = np.stack(p1.last_state["est_hist"]), np.stack(p2.last_state["est_hist"])
    assert np.max(np.abs(e1[1:] - e2[1:])) < 1e-4


def test_rollout_cuts_and_detach(world):
    conf = world.conf
    b = make_batch(world, conf.train_k, 3, np.random.default_rng(0), n_absent=3)
    model = make_model(world)
    with torch.no_grad():
        model.content_W.normal_()
    rt = rollout(model, world, b, "teacher", record=True)
    assert np.array_equal(rt["sent"], b.targets) and len(rt["content"]) == conf.horizon
    rc = rollout(model, world, b, "closed", cut_content=True, record=True)
    assert np.all(np.isfinite(rc["content_err"]))                     # s~ is still produced, only not placed
    rn = rollout(model, world, b, "closed", content_to_lec=False, record=True)
    assert np.array_equal(rn["actions"], rc["actions"]) and np.allclose(rn["e_mse"], rc["e_mse"])
    rv = rollout(model, world, b, "closed", cut_velocity=True)
    assert np.all(rv["sent"] == stay_action(world.dim)) and np.all(rv["path_flat"] == rv["path_flat"][0])
    # detached: the velocity loss does not reach the content weights; not detached: it does
    for detach, reaches in ((True, False), (False, True)):
        model.zero_grad()
        r = rollout(model, world, b, "teacher", detach_content=detach)
        r["velocity_logits"].sum().backward()
        g = model.content_W.grad
        assert (g is not None and bool(g.abs().sum() > 0)) == reaches


def test_trial_metrics_outcomes(world):
    """Hand-built action sequences for one present goal -> each outcome."""
    conf = world.conf
    b = make_batch(world, [2], 1, np.random.default_rng(0))
    T, d, stay = conf.horizon, b.dir_idx[0], stay_action(world.dim)
    start_flat = world.room.grid.flatten(b.queries.start)[0]

    def outcome(acts):
        path = np.full((T + 1, 1), start_flat)
        hb = HPCBatch(world.room, world.vocab, b.env_items)
        hb.reset(b.queries.start)
        for t in range(T):
            hb.step(acts[t:t + 1])
            path[t + 1] = hb.address()
        m = trial_metrics(world, b, {"actions": acts[:, None], "path_flat": path})
        return SEEK_OUTCOMES[m["outcome"][0]], m

    right = np.array([d, d] + [stay] * (T - 2))
    assert outcome(right)[0] == "right" and outcome(right)[1]["correct"][0]
    assert outcome(np.array([d] + [stay] * (T - 1)))[0] == "false_in_env"
    assert outcome(np.array([d] * T))[0] == "not_found"
    o, m = outcome(np.array([d, d, stay, d] + [stay] * (T - 4)))
    assert o == "right" and m["resumed"][0]


# --- training, evaluation, check -----------------------------------------------------------------

def test_content_not_in_lec_control_trains_content_only_by_supervision(tmp_path):
    """seek.content_to_lec = False: the content channel still learns from its supervision, CA1 never gets s~."""
    w = build_world(seek_config_from_raw(_raw(1, seek={"content_to_lec": False},
                                              train={"n_steps": 6, "eval_every": 3, "lr": 0.01})), 0)
    train(w, tmp_path, log=lambda s: None)
    log = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert log[-1]["train"]["content"] < log[0]["train"]["content"]
    summary, arrays = evaluate(make_model(w), w)
    cond = {c["name"]: c for c in summary["conditions"]}
    assert np.array_equal(arrays["closed/answer"], arrays["cut_content/answer"])   # nothing is ever placed
    assert cond["closed"]["overall"]["acc"] == cond["cut_content"]["overall"]["acc"]


def test_training_resume_is_exact(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = train(build_world(seek_config_from_raw(_raw(1)), 0), tmp_path / "a", log=lambda s: None)
    train(build_world(seek_config_from_raw(_raw(1, train={"n_steps": 2})), 0), tmp_path / "b", log=lambda s: None)
    b = train(build_world(seek_config_from_raw(_raw(1)), 0), tmp_path / "b", log=lambda s: None)
    for (na, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), na


def test_training_learns_content_and_evaluates(tmp_path):
    w = build_world(seek_config_from_raw(_raw(2, train={"n_steps": 30, "eval_every": 10, "checkpoint_every": 30,
                                                          "lr": 0.01})), 0)
    model = train(w, tmp_path, log=lambda s: None)
    log = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert log[-1]["train"]["velocity"] < log[0]["train"]["velocity"]
    assert log[-1]["train"]["content"] < log[0]["train"]["content"]
    summary, arrays = evaluate(model, w)
    names = [c["name"] for c in summary["conditions"]]
    assert names == ["teacher", "closed", "cut_readback", "cut_content", "cut_velocity", "q=0.1"]
    assert summary["n_absent"] == w.conf.t1.n_per_k
    assert arrays["closed/path_flat"].shape == (w.conf.horizon + 1, summary["n_test"])


def test_seek_check_passes(world):
    summary, _ = seek_check(world)
    failed = [r for r in evaluate_checks(summary) if not r["passed"]]
    assert not failed, failed
    full = summary["by_readback"]["full"]
    assert full["present"]["right"] == 1.0 and full["absent"]["not_found"] == 1.0
    assert summary["content"]["48"]["present"]["right"] == 1.0            # r_c = K: s~ = X exactly


def test_shipped_configs_and_validation():
    for path in sorted(CONFIGS.glob("*.json")):
        conf, _ = load_t1_seek_config(path)
        assert conf.horizon == max(conf.test_k) + conf.seek.extra_steps
        assert conf.lr_readback == pytest.approx(1e-4)
        assert conf.pfc.content_source == "state" and conf.pfc.content_rank is None
    with pytest.raises(ValueError):
        seek_config_from_raw(_raw(1, task={"horizon": 5}))                      # must exceed the largest k
    with pytest.raises(ValueError):
        seek_config_from_raw(_raw(1, seek={"bogus": 1}))
