"""T1 first form with the I-query interface: the key-value memory (pfc.query), the query channel (pfc.rnn), the address
readback of the I-command control (t1_rnn), the rollout, losses, training and evaluation (t1_query) and the
no-training check (t1_query_check), on small settings."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.pfc.bridge import HPCBatch
from hpcpfc_lab.pfc.query import QueryMemory, key_weights, room_keys
from hpcpfc_lab.pfc.rnn import PFCParams, PFCRNN
from hpcpfc_lab.t1_query import (ScriptedQuery, evaluate, load_t1_query_config, losses, make_model, memory, n_key,
                                 query_config_from_raw, rollout, slot_targets, train, trial_metrics, vocab_t)
from hpcpfc_lab.t1_ood import evaluate_new_room, interface_of, new_room_world
from hpcpfc_lab.t1_query_check import evaluate_checks, run_checks
from hpcpfc_lab.t1_rnn import ScriptedT1, build_world, config_from_raw, eval_batch
from hpcpfc_lab.t1_rnn import train as rnn_train
from hpcpfc_lab.t1_rnn import rollout as rnn_rollout
from hpcpfc_lab.t1_rnn import trial_metrics as rnn_trial_metrics
from hpcpfc_lab.t1_task import sample_placements

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "t1_query"
HPC = {1: {"periods": [9, 16, 25], "dim": 1, "n_place": 150, "conn_prob": 0.6, "theta": 0.5, "n_sensory": 300},
       2: {"periods": [3, 4, 5], "dim": 2, "n_place": 150, "conn_prob": 0.6, "theta": 0.5, "n_sensory": 300}}
T1 = {1: {"env_size": 40, "k_values": [1, 2, 3, 5], "n_per_k": 12},
      2: {"env_size": 6, "env_lower": [2, 3], "k_values": [1, 2, 4], "n_per_k": 12}}
NEW_ROOM = {1: [500], 2: [20, 30]}


def _raw(dim: int, **sections) -> dict:
    raw = {"hpc": HPC[dim], "t1": T1[dim], "task": {"n_items": 48, "address_readback": True},
           "query": {"keys": "grid_item", "score_scale": 10.0},
           "pfc": {"cell": "gru", "hidden": 16, "readback_rank": 4, "readback_v": "learned", "query_rank": 4},
           "split": {"n_val_envs": 4, "n_test_envs": 6},
           "train": {"n_steps": 4, "n_per_k": 4, "eval_every": 2, "checkpoint_every": 2, "n_val_per_k": 4,
                     "torch_threads": 1},
           "check": {"n_envs": 4, "n_per_k": 10, "betas": [5, 100], "ranks": [2, 50], "n_random": 2,
                     "new_room_lower": NEW_ROOM[dim]},
           "seeds": [0]}
    for sec, d in sections.items():
        raw[sec] = {**raw.get(sec, {}), **d}
    return raw


@pytest.fixture(scope="module", params=[1, 2])
def world(request):
    return build_world(query_config_from_raw(_raw(request.param)), 0)


def _batch(world, n_envs=4, n_per_k=6):
    return eval_batch(world, "check", n_envs, world.conf.test_k, n_per_k)


# --- the memory ----------------------------------------------------------------------------------

def test_memory_reads_the_bridge_episode(world):
    """A one-hot read of slot i is [grid code of route position i; I-command's s_hat there], soft or exact."""
    room = world.room
    env = sample_placements(3, room.n_positions, world.conf.task.n_items, np.random.default_rng(1))
    mem = memory(world, env)
    hb = HPCBatch(room, world.vocab, env)
    for i in (0, 5, room.n_positions - 1):
        g, s = mem.read_slots(np.full(3, i))
        assert np.array_equal(g.numpy(), np.repeat(room.grid.encode(room.route[i:i + 1]).T, 3, axis=0))
        ref = hb.reset(np.repeat(room.route[i:i + 1], 3, axis=0))["s_hat"].T
        assert np.max(np.abs(s.numpy() - ref)) < 1e-5
        att = torch.zeros(3, room.n_positions)
        att[:, i] = 1.0
        g2, s2 = mem.read(att)
        assert torch.equal(g2, g) and torch.equal(s2, s)


def test_memory_mixture_and_scores(world):
    room = world.room
    env = sample_placements(2, room.n_positions, world.conf.task.n_items, np.random.default_rng(2))
    mem = memory(world, env)
    att = torch.zeros(2, room.n_positions)
    att[:, 1], att[:, 3] = 0.25, 0.75
    g, s = mem.read(att)
    V = vocab_t(world)
    assert torch.allclose(s[0], 0.25 * V[:, env[0, 1]] + 0.75 * V[:, env[0, 3]])
    assert torch.allclose(g, 0.25 * mem.keys_g[1] + 0.75 * mem.keys_g[3])
    # a query equal to slot 3's full key scores score_scale * 2 there (both parts of unit norm)
    ns, M = world.vocab.shape[0], len(room.grid.periods)
    q = torch.cat([mem.keys_g[3][None].repeat(2, 1) / M**0.5, V[:, env[:, 3]].T / ns**0.5], dim=1)
    sc = mem.scores(q)
    assert torch.allclose(sc[:, 3], torch.full((2,), 2.0 * mem.score_scale), atol=1e-4)
    assert torch.equal(sc.argmax(dim=1), torch.tensor([3, 3]))
    # key kinds: "grid" ignores the item part, "item" the grid part
    for keys, part in (("grid", slice(room.grid.n_grid, None)), ("item", slice(0, room.grid.n_grid))):
        m2 = QueryMemory(room, V, env, keys, 1.0)
        q2 = q.clone()
        q2[:, part] = torch.randn(2, q2[:, part].shape[1])
        assert torch.allclose(m2.scores(q2), m2.scores(q), atol=1e-5)
    assert key_weights("grid_item") == (1.0, 1.0)
    with pytest.raises(ValueError):
        key_weights("place")
    hard = mem.attention(sc, "hard")
    assert torch.equal(hard.argmax(dim=1), torch.tensor([3, 3])) and torch.equal(hard.sum(dim=1), torch.ones(2))


# --- the query channel ---------------------------------------------------------------------------

def test_query_channel_shapes_and_init():
    for r, n_q in ((4, 4 * (16 + 30)), (None, 30 * 16)):
        m = PFCRNN(PFCParams(hidden=16, readback_rank=4, query_rank=r), 5, 20, 0, 7, n_query=30)
        h = torch.randn(3, 16)
        q = m.query(h)
        assert q.shape == (3, 30) and torch.equal(q, torch.zeros(3, 30))      # U_q = 0 (W_q = 0)
        assert m.n_params()["query"] == n_q and m.n_params()["velocity_head"] == 0
        with pytest.raises(RuntimeError):
            m.velocity_logits(h)
    with pytest.raises(ValueError):
        PFCRNN(PFCParams(hidden=16, query_rank=2), 5, 20, 3, 7)                 # no n_query
    with pytest.raises(ValueError):
        PFCParams(query_rank=-1)


def test_query_channel_does_not_change_other_weights():
    torch.manual_seed(0)
    a = PFCRNN(PFCParams(hidden=16, readback_rank=4), 5, 20, 3, 7)
    torch.manual_seed(0)
    b = PFCRNN(PFCParams(hidden=16, readback_rank=4, query_rank=3), 5, 20, 3, 7, n_query=30)
    sb = b.state_dict()
    assert set(sb) - set(a.state_dict()) == {"query_U", "query_V"}
    for k, v in a.state_dict().items():
        assert torch.equal(v, sb[k]), k


# --- the I-command control: address readback -----------------------------------------------------

class _Recorder(ScriptedT1):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cues = []

    def step(self, h, cue, z):
        self.cues.append(cue)
        return super().step(h, cue, z)


def test_icommand_address_readback_is_mec_state(world):
    """t1_rnn with task.address_readback appends MEC's grid code to the cue at every readback (zeros when cut)."""
    b = _batch(world)
    pol = _Recorder(world.vocab, world.n_moves, world.conf.k_scale)
    res = rnn_rollout(pol, world, b, "closed", record=True)
    assert rnn_trial_metrics(world, b, res)["correct"].all()
    nq = world.n_task_cue
    assert pol.cues[0].shape[1] == world.n_cue == nq + world.n_grid
    for t, cue in enumerate(pol.cues):
        ref = world.room.grid.encode(world.room.grid.unflatten(res["path_flat"][t])).T
        assert np.array_equal(cue[:, nq:].numpy(), ref)
        assert torch.equal(cue[:, :nq], b.cue)
    pol.cues = []
    res = rnn_rollout(pol, world, b, "closed", cut_address=True)
    assert all(torch.count_nonzero(c[:, nq:]) == 0 for c in pol.cues)
    raw = _raw(world.dim, task={"address_readback": False})
    raw.pop("query"), raw.pop("check")
    off = build_world(config_from_raw(raw), 0)
    assert off.n_cue == off.n_task_cue and eval_batch(off, "check", 2, off.conf.test_k, 2).cue.shape[1] == nq


# --- the rollout ---------------------------------------------------------------------------------

def test_slot_targets(world):
    b = _batch(world)
    tg = slot_targets(world, b)
    q = b.queries
    assert tg.shape == (world.conf.horizon, len(b))
    assert np.array_equal(tg[-1], q.answer)
    for t in range(world.conf.horizon):
        pos = q.start + np.minimum(t + 1, q.k)[:, None] * q.direction
        assert np.array_equal(world.room.route[tg[t]], pos)


def test_scripted_query_and_cuts(world):
    b = _batch(world)
    pol = ScriptedQuery(world, 100.0)
    mem = memory(world, b.env_items)
    for kw in ({"mode": "teacher"}, {"mode": "closed"}, {"mode": "closed", "retrieval": "hard"}):
        m = trial_metrics(world, b, rollout(pol, world, b, mem=mem, **kw))
        assert m["correct"].all() and m["addr_ok"].all() and np.all(m["count_err"] == 0), kw
    m = trial_metrics(world, b, rollout(pol, world, b, "closed", freeze_query=True, mem=mem))
    assert np.array_equal(m["answer"], b.start_item)
    m = trial_metrics(world, b, rollout(pol, world, b, "closed", cut_readback=True, mem=mem))
    assert m["addr_ok"].all() and len(np.unique(m["answer"])) == 1           # navigates, answers from zeros
    res = rollout(pol, world, b, "closed", cut_query=True, mem=mem)
    assert np.allclose(res["att_max"], 1.0 / world.room.n_positions)          # uniform attention
    item_mem = QueryMemory(world.room, vocab_t(world), b.env_items, "item", world.conf.query.score_scale)
    m = trial_metrics(world, b, rollout(ScriptedQuery(world, 100.0, keys="item"), world, b, "closed", mem=item_mem))
    assert np.array_equal(m["answer"], b.start_item)                          # content only: it stays where it is


def test_losses_and_gradients(world):
    b = _batch(world)
    model = make_model(world)
    res = rollout(model, world, b, "teacher")
    ls = losses(res, b, 1.0)
    assert ls["query"].item() == pytest.approx(np.log(world.room.n_positions), rel=1e-5)   # q = 0: uniform
    ls["total"].backward()
    assert model.query_U.grad is not None and model.query_U.grad.abs().sum() > 0
    assert model.V.grad is not None
    assert n_key(world) == world.n_grid + world.vocab.shape[0]


# --- training, evaluation, check -----------------------------------------------------------------

def test_training_resume_is_exact(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = train(build_world(query_config_from_raw(_raw(1)), 0), tmp_path / "a", log=lambda s: None)
    train(build_world(query_config_from_raw(_raw(1, train={"n_steps": 2})), 0), tmp_path / "b", log=lambda s: None)
    b = train(build_world(query_config_from_raw(_raw(1)), 0), tmp_path / "b", log=lambda s: None)
    for (na, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), na


def test_training_learns_and_evaluates(tmp_path):
    w = build_world(query_config_from_raw(_raw(1, train={"n_steps": 30, "eval_every": 10, "checkpoint_every": 30,
                                                         "lr": 0.01})), 0)
    model = train(w, tmp_path, log=lambda s: None)
    log = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert log[-1]["train"]["query"] < log[0]["train"]["query"]
    summary, arrays = evaluate(model, w)
    names = [c["name"] for c in summary["conditions"]]
    assert names == ["teacher", "closed", "closed_hard", "cut_readback", "cut_query", "freeze_query", "cut_address"]
    assert arrays["closed/read"].shape == (w.conf.horizon, summary["n_test"])


def test_query_check_passes(world):
    out = run_checks(world, log=lambda s: None)
    failed = [k for k, v in evaluate_checks(out, world.conf.check.tol32).items() if not v]
    assert not failed, failed


def test_new_room_keeps_relative_queries(world):
    w2 = new_room_world(world, NEW_ROOM[world.dim])
    assert w2.room.n_positions == world.room.n_positions and w2.vocab is world.vocab
    assert not np.array_equal(room_keys(w2.room), room_keys(world.room))
    b1, b2 = _batch(world), _batch(w2)
    assert np.array_equal(b1.queries.start_idx, b2.queries.start_idx) and np.array_equal(b1.env_items, b2.env_items)


def test_shipped_configs_and_validation():
    for path in sorted(CONFIGS.glob("*.json")):
        conf, _ = load_t1_query_config(path)
        assert conf.task.address_readback and conf.query.keys == "grid_item"
        assert conf.pfc.readback_rank == 32 and conf.pfc.query_rank is None
        assert conf.lr_readback == pytest.approx(1e-4)
    with pytest.raises(ValueError):
        query_config_from_raw(_raw(1, pfc={"query_rank": 0}))                  # I-query needs a query channel
    with pytest.raises(ValueError):
        query_config_from_raw(_raw(1, query={"keys": "place"}))


def test_new_room_evaluation_of_trained_runs(tmp_path):
    """evaluate_new_room loads a finished run of either interface and evaluates it in the new room."""
    rq = tmp_path / "query"
    rq.mkdir()
    raw_q = _raw(1)
    model = train(build_world(query_config_from_raw(raw_q), 0), rq, log=lambda s: None)
    torch.save(model.state_dict(), rq / "model.pt")
    (rq / "config.json").write_text(json.dumps({"raw": raw_q, "seed": 0}))
    rc = tmp_path / "command"
    rc.mkdir()
    raw_c = _raw(1)
    raw_c.pop("query"), raw_c.pop("check")
    raw_c["pfc"] = {**raw_c["pfc"], "query_rank": 0}
    model = rnn_train(build_world(config_from_raw(raw_c), 0), rc, log=lambda s: None)
    torch.save(model.state_dict(), rc / "model.pt")
    (rc / "config.json").write_text(json.dumps({"raw": raw_c, "seed": 0}))
    assert interface_of(raw_q) == "query" and interface_of(raw_c) == "command"
    for rd, kind, first in ((rq, "query", "teacher"), (rc, "command", "teacher")):
        k, summary, _ = evaluate_new_room(rd, NEW_ROOM[1])
        assert k == kind and summary["room_lower"] == NEW_ROOM[1] and summary["conditions"][0]["name"] == first
