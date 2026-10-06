"""Multi-room training and evaluation of T1's first form (hpcpfc_lab.rooms, t1_rooms, t1_rooms_check; the rooms hooks
in t1_rnn.train and t1_query.train), on small settings."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.rooms import EVAL_SETS, Region, RoomSchedule, RoomsParams, eval_lowers, room_positions, with_room
from hpcpfc_lab.t1_query import ScriptedQuery, load_t1_query_config, query_config_from_raw, vocab_t
from hpcpfc_lab.t1_query import train as query_train
from hpcpfc_lab.t1_rnn import ScriptedT1, build_world, config_from_raw, load_t1_rnn_config
from hpcpfc_lab.t1_rnn import train as rnn_train
from hpcpfc_lab.t1_rooms import evaluate_sets, room_sets, rooms_from_config
from hpcpfc_lab.t1_rooms_check import evaluate_checks, run_checks
from hpcpfc_lab.t1_seek import seek_config_from_raw

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "t1_rooms"
HPC = {1: {"periods": [9, 16, 25], "dim": 1, "n_place": 150, "conn_prob": 0.6, "theta": 0.5, "n_sensory": 300},
       2: {"periods": [3, 4, 5], "dim": 2, "n_place": 150, "conn_prob": 0.6, "theta": 0.5, "n_sensory": 300}}
T1 = {1: {"env_size": 40, "k_values": [1, 2, 3, 5], "n_per_k": 12},
      2: {"env_size": 6, "env_lower": [2, 3], "k_values": [1, 2, 4], "n_per_k": 12}}
ROOMS = {1: {"train_region": [[0, 200]], "test_region": [[200, 400]]},
         2: {"train_region": [[0, 30], None], "test_region": [[30, 60], None]}}


def _raw(dim: int, query: bool = True, **sections) -> dict:
    raw = {"hpc": HPC[dim], "t1": T1[dim], "task": {"n_items": 48, "address_readback": True},
           "pfc": {"cell": "gru", "hidden": 16, "readback_rank": 4, "readback_v": "learned"},
           "split": {"n_val_envs": 4, "n_test_envs": 6},
           "rooms": {**ROOMS[dim], "n_val_rooms": 2, "n_test_rooms": 3, "n_per_k_room": 4},
           "train": {"n_steps": 4, "n_per_k": 4, "eval_every": 2, "checkpoint_every": 2, "n_val_per_k": 4,
                     "torch_threads": 1},
           "seeds": [0]}
    if query:
        raw["query"] = {"keys": "grid_item", "score_scale": 10.0}
        raw["pfc"]["query_rank"] = 4
        raw["check"] = {"n_envs": 4, "n_per_k": 4, "scripted_beta": 100.0}
    for sec, d in sections.items():
        raw[sec] = {**raw.get(sec, {}), **d}
    return raw


def _world(dim: int, query: bool = True, **sections):
    raw = _raw(dim, query, **sections)
    return build_world(query_config_from_raw(raw) if query else config_from_raw(raw), 0)


@pytest.fixture(scope="module", params=[1, 2])
def world(request):
    return _world(request.param)


# --- regions and the schedule --------------------------------------------------------------------

def test_region_geometry(world):
    p, grid = world.conf.rooms, world.room.grid
    tr, te = Region.of(p.train_region, world), Region.of(p.test_region, world)
    size = world.room.box.size
    lowers = tr.lowers()
    assert len(lowers) == tr.n_lowers == len(np.unique(lowers, axis=0))
    assert lowers[:, 0].min() == p.train_region[0][0] and lowers[:, 0].max() == p.train_region[0][1] - size
    if world.dim == 2:
        assert set(lowers[:, 1]) == set(range(grid.side))                       # y unrestricted, wraps
    cov_tr, cov_te = tr.covered(grid), te.covered(grid)
    assert len(np.intersect1d(cov_tr, cov_te)) == 0
    union = np.unique(np.concatenate([room_positions(dataclasses.replace(world.room.box, lower=tuple(lo)), grid)
                                      for lo in lowers]))
    assert np.array_equal(union, cov_tr)
    draws = tr.draw(200, np.random.default_rng(0))
    assert all(tr.contains_room(lo) for lo in draws) and not any(te.contains_room(lo) for lo in draws)
    with pytest.raises(ValueError):
        Region(((0, size - 1),) + (None,) * (world.dim - 1), world.dim, size, grid.side)   # narrower than a room


def test_schedule_is_deterministic_and_stays_in_the_region(world):
    tr = Region.of(world.conf.rooms.train_region, world)
    a, b = RoomSchedule(world), RoomSchedule(world)
    la = np.array([a.next_lower() for _ in range(30)])
    assert np.array_equal(la, [b.next_lower() for _ in range(30)])
    assert all(tr.contains_room(lo) for lo in la) and len(np.unique(la, axis=0)) > 1
    wp = dataclasses.replace(world, conf=dataclasses.replace(
        world.conf, rooms=dataclasses.replace(world.conf.rooms, n_train_rooms=3)))
    sched = RoomSchedule(wp)
    assert sched.pool.shape == (3, world.dim)
    picks = {tuple(sched.next_lower()) for _ in range(40)}
    assert picks == {tuple(lo) for lo in sched.pool}
    rooms = {id(sched.next_world().room) for _ in range(40)}
    assert len(rooms) == len(sched._cache) == 3                                   # pool rooms are built once


def test_with_room_keeps_scaffold_vocab_and_caches(world):
    vt = vocab_t(world)
    lo = Region.of(world.conf.rooms.test_region, world).draw(1, np.random.default_rng(1))[0]
    w2 = with_room(world, lo, test=np.random.SeedSequence(5))
    assert w2.room.scaffold is world.room.scaffold and w2.vocab is world.vocab and vocab_t(w2) is vt
    assert tuple(w2.room.box.lower) == tuple(int(c) for c in lo) and w2.room.n_positions == world.room.n_positions
    assert w2.streams["test"] is not world.streams["test"] and w2.streams["val"] is world.streams["val"]


def test_eval_rooms_depend_only_on_seed_and_set(world):
    p = world.conf.rooms
    te = Region.of(p.test_region, world)
    a = eval_lowers(world, "test_test", 3)
    wp = dataclasses.replace(world, conf=dataclasses.replace(world.conf, rooms=dataclasses.replace(
        p, n_train_rooms=5, n_val_rooms=1)))
    assert np.array_equal(a, eval_lowers(wp, "test_test", 3))
    assert all(te.contains_room(lo) for lo in a)
    assert all(Region.of(p.train_region, world).contains_room(lo) for lo in eval_lowers(world, "test_train", 3))
    assert not np.array_equal(eval_lowers(world, "val_test", 3), a)
    sets = room_sets(world)
    assert set(sets) == {"train_region", "test_region"}                            # a new room per batch
    assert np.array_equal(sets["test_region"], a)
    single = build_world(query_config_from_raw({k: v for k, v in _raw(world.dim).items() if k != "rooms"}), 0)
    sets1 = room_sets(single, world.conf.rooms)
    assert np.array_equal(sets1["train_rooms"], [single.room.box.lower]) and np.array_equal(sets1["test_region"], a)
    assert set(EVAL_SETS) >= {"val_train", "val_test", "test_train", "test_test", "train_rooms"}


def test_config_validation():
    assert not RoomsParams().on
    with pytest.raises(ValueError):
        RoomsParams(train_region=[[0, 100]])                                       # needs a test region
    with pytest.raises(ValueError):
        query_config_from_raw(_raw(1, rooms={"train_region": [[0, 100], None]}))  # wrong dimension
    with pytest.raises(ValueError, match="rooms"):
        seek_config_from_raw(_raw(1, query=False))                                 # seek does not take rooms
    for path in sorted(CONFIGS.glob("*.json")):
        conf = (load_t1_query_config if path.stem.startswith("query") else load_t1_rnn_config)(path)[0]
        assert conf.rooms.on and conf.rooms.n_train_rooms is None and conf.train.n_steps == 15000
        assert conf.task.address_readback and conf.pfc.readback_rank == 32
        assert (conf.pfc.query_rank == 16) if path.stem.startswith("query") else not conf.pfc.has_query
        assert rooms_from_config(path) == conf.rooms


# --- training and evaluation ---------------------------------------------------------------------

@pytest.mark.parametrize("query", [True, False])
def test_training_with_rooms_resume_is_exact(tmp_path, query):
    train = query_train if query else rnn_train
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = train(_world(1, query), tmp_path / "a", log=lambda s: None)
    train(_world(1, query, train={"n_steps": 2}), tmp_path / "b", log=lambda s: None)
    b = train(_world(1, query), tmp_path / "b", log=lambda s: None)
    for (na, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), na
    log = [json.loads(l) for l in (tmp_path / "a" / "train_log.jsonl").read_text().splitlines()]
    assert {"val", "val_test"} <= set(log[-1]) and "closed" in log[-1]["val_test"]
    assert "rooms_rng" in torch.load(tmp_path / "a" / "checkpoint.pt", weights_only=False)


def test_training_without_rooms_logs_one_validation(tmp_path):
    raw = {k: v for k, v in _raw(1).items() if k != "rooms"}
    query_train(build_world(query_config_from_raw(raw), 0), tmp_path, log=lambda s: None)
    log = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert "val" in log[-1] and "val_test" not in log[-1]
    assert "rooms_rng" not in torch.load(tmp_path / "checkpoint.pt", weights_only=False)


def test_training_batches_move_between_rooms(tmp_path, monkeypatch):
    """Every training batch is in the room the schedule names (the training stream is untouched)."""
    from hpcpfc_lab import t1_query

    seen = []
    orig = t1_query.rollout

    def spy(policy, world, batch, mode="teacher", **kw):
        if mode == "teacher" and len(batch) == 4 * len(world.conf.train_k):
            seen.append(tuple(world.room.box.lower))
        return orig(policy, world, batch, mode, **kw)

    monkeypatch.setattr(t1_query, "rollout", spy)
    w = _world(1, train={"n_steps": 3, "eval_every": 10})
    query_train(w, tmp_path, log=lambda s: None)
    sched = RoomSchedule(w)
    assert seen == [tuple(int(c) for c in sched.next_lower()) for _ in range(3)]


@pytest.mark.parametrize("query", [True, False])
def test_evaluate_sets_scripted_is_right_everywhere(world, query):
    w = world if query else build_world(config_from_raw(_raw(world.dim, query=False)), 0)
    pol = ScriptedQuery(w, 100.0) if query else ScriptedT1(w.vocab, w.n_moves, w.conf.k_scale)
    summary, arrays = evaluate_sets("query" if query else "command", pol, w)
    p = w.conf.rooms
    n_room = p.n_per_k_room * len(w.conf.test_k)
    assert set(summary) == {"train_region", "test_region"}
    for name, s in summary.items():
        assert s["pooled"]["closed"]["acc"] == 1.0 and s["pooled"]["teacher"]["acc"] == 1.0
        assert s["steps"]["move_acc"] == 1.0 and s["steps"]["stay_acc"] == 1.0
        if query:                                                                  # the scripted query names the
            assert s["steps"]["module_vote_acc_move"] == [1.0] * 3                 # destination in every module
        assert len(arrays[f"{name}/room"]) == p.n_test_rooms * n_room
        assert len(s["per_room"]) == p.n_test_rooms
    # different rooms hold different trials
    k0 = arrays["test_region/test/start"][arrays["test_region/room"] == 0]
    k1 = arrays["test_region/test/start"][arrays["test_region/room"] == 1]
    assert not np.array_equal(k0, k1)


def test_rooms_check_passes(world):
    out = run_checks(world, n_draws=50, pool_sizes=[2], log=lambda s: None)
    failed = [k for k, v in evaluate_checks(out, 1e-5).items() if not v]
    assert not failed, failed
    full = out["region"]["subsets"][-1]
    assert full["frac_test_positions_seen"] == 0.0
