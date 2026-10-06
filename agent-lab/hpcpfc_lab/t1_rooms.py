"""Evaluation of trained T1 first-form PFCs (I-command: t1_rnn; I-query: t1_query) over sets of rooms
(hpcpfc_lab.rooms; docs/decisions.md, 2026-10-06, multi-room I-query): does what PFC learned in its training rooms carry
over to rooms whose grid codes it never saw?

Sets (each a list of rooms of the config's size; room i has its own test placements and queries, rooms.n_per_k_room
queries per k, from its own eval_rooms child):
    train_rooms    the rooms the model was trained in: its pool (rooms.n_train_rooms; at most n_test_rooms of them), or
                   the config's room for a single-room run; absent when every batch had a new room
    train_region   n_test_rooms new rooms of the training region
    test_region    n_test_rooms rooms of the test region (positions no training room covers)
The rooms depend only on the seed and the rooms section, so every run of a seed (either interface, any number of
training rooms, single-room runs evaluated with a rooms section) is tested in the same rooms.

Per set: the interface's own evaluation conditions (t1_rnn.evaluate / t1_query.evaluate) in every room, pooled over the
rooms, and a teacher-forced step diagnosis: the fraction of right choices on "move" steps (steps 1..k: name / move to
the next position along d) and "stay" steps (steps > k), and among the wrong move steps the fraction that stayed where
they were; for I-query also how many of the M modules of the chosen slot have the right phase on wrong move steps, and
each module's "vote": a slot's grid score is sum_m q_g[module m, phase_m(slot)] / sqrt(M) (one active cell per module),
so the argmax of the query within module m's block is the phase that module votes for; module_vote_right[m] is the
fraction of move / stay steps on which it is the destination's phase in module m.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.pfc.bridge import stay_action
from hpcpfc_lab.rooms import EVAL_SETS, RoomSchedule, RoomsParams, eval_lowers, eval_seq, with_room
from hpcpfc_lab.t1_rnn import RNN_SECTIONS, World, eval_batch

SETS = ("train_rooms", "train_region", "test_region")
_SET_STREAM = {"train_rooms": "train_rooms", "train_region": "test_train", "test_region": "test_test"}


def rooms_from_config(path: str | Path) -> RoomsParams:
    """The rooms section of a config file."""
    raw = json.loads(Path(path).read_text())
    if "rooms" not in raw:
        raise ValueError(f"{path} has no rooms section")
    return RNN_SECTIONS["rooms"](**{k: v for k, v in raw["rooms"].items() if not k.startswith("_")})


def room_sets(world: World, rooms: RoomsParams | None = None) -> dict[str, np.ndarray]:
    """Lower corners (n, dim) of every set for a trained model's world. rooms: the regions and sizes to use (default:
    the world's own rooms section, which must be on); the training rooms always come from the world's own section."""
    own = world.conf.rooms
    rooms = rooms or own
    if not rooms.on:
        raise ValueError("no regions: the run was trained in one room; pass a rooms section")
    w = dataclasses.replace(world, conf=dataclasses.replace(world.conf, rooms=rooms))
    out = {}
    if not own.on:
        out["train_rooms"] = np.array([world.room.box.lower])
    elif own.n_train_rooms is not None:
        out["train_rooms"] = RoomSchedule(world).pool[:rooms.n_test_rooms]
    out["train_region"] = eval_lowers(w, "test_train", rooms.n_test_rooms)
    out["test_region"] = eval_lowers(w, "test_test", rooms.n_test_rooms)
    return out


def room_world(world: World, set_name: str, i: int, lower, n_per_k: int) -> World:
    """Room i of a set: the world moved to `lower`, with its own test stream and n_per_k test queries per k."""
    w = with_room(world, lower, test=eval_seq(world, EVAL_SETS.index(_SET_STREAM[set_name]), i + 1))
    conf = dataclasses.replace(w.conf, t1=dataclasses.replace(w.conf.t1, n_per_k=n_per_k))
    return dataclasses.replace(w, conf=conf)


class _QueryRecorder:
    """Wraps an I-query policy and keeps the queries it sends."""

    def __init__(self, policy):
        self.policy = policy
        self.queries = []

    def init_state(self, n):
        return self.policy.init_state(n)

    def step(self, h, cue, z):
        return self.policy.step(h, cue, z)

    def query(self, h):
        q = self.policy.query(h)
        self.queries.append(q.detach().numpy())
        return q

    def answer_logits(self, h):
        return self.policy.answer_logits(h)


@torch.no_grad()
def step_diagnosis(kind: str, policy, world: World) -> dict:
    """Teacher-forced choices on the room's test set: counts of right / wrong move and stay steps (see the module
    docstring)."""
    from hpcpfc_lab import t1_query, t1_rnn

    conf = world.conf
    test = eval_batch(world, "test", conf.split.n_test_envs, conf.test_k, conf.t1.n_per_k)
    T = conf.horizon
    move = np.arange(T)[:, None] < test.queries.k[None, :]                                 # (T, n) steps 1..k
    out = {}
    if kind == "query":
        rec = _QueryRecorder(policy)
        res = t1_query.rollout(rec, world, test, "teacher")
        right = res["chosen"] == res["targets"]
        prev = np.concatenate([test.queries.start_idx[None], res["targets"][:-1]])
        stayed = res["chosen"] == prev
        grid = world.room.grid
        wrong = move & ~right
        ph_c = grid.phases(world.room.route[res["chosen"][wrong]] if world.dim == 2
                           else world.room.route[res["chosen"][wrong], 0])
        ph_t = grid.phases(world.room.route[res["targets"][wrong]] if world.dim == 2
                           else world.room.route[res["targets"][wrong], 0])
        n_match = np.sum(ph_c == ph_t, axis=0)
        out["wrong_move_modules_right"] = np.bincount(n_match, minlength=len(grid.periods) + 1).tolist()
        q = np.stack(rec.queries)                                                       # (T, n, n_key)
        tgt = world.room.route[res["targets"].reshape(-1)]
        ph = grid.phases(tgt if world.dim == 2 else tgt[:, 0]).reshape(len(grid.periods), T, -1)
        votes_move, votes_stay = [], []
        for m, (off, size) in enumerate(zip(grid.offsets, grid.module_sizes)):
            ok = q[..., off:off + size].argmax(axis=-1) == ph[m]
            votes_move.append(int((ok & move).sum()))
            votes_stay.append(int((ok & ~move).sum()))
        out["module_vote_right_move"] = votes_move
        out["module_vote_right_stay"] = votes_stay
    else:
        res = t1_rnn.rollout(policy, world, test, "teacher")
        right = res["actions"] == test.targets
        stayed = res["actions"] == stay_action(world.dim)
    out.update(n_move=int(move.sum()), n_stay=int((~move).sum()), move_right=int((move & right).sum()),
               stay_right=int((~move & right).sum()), move_wrong_stayed=int((move & ~right & stayed).sum()))
    return out


def _pool_steps(rows: list[dict]) -> dict:
    lists = ("wrong_move_modules_right", "module_vote_right_move", "module_vote_right_stay")
    out = {k: sum(r[k] for r in rows) for k in rows[0] if k not in lists}
    for k in lists:
        if k in rows[0]:
            out[k] = np.sum([r[k] for r in rows], axis=0).tolist()
    if "module_vote_right_move" in out:
        out["module_vote_acc_move"] = [v / max(out["n_move"], 1) for v in out["module_vote_right_move"]]
        out["module_vote_acc_stay"] = [v / max(out["n_stay"], 1) for v in out["module_vote_right_stay"]]
    n_wrong = out["n_move"] - out["move_right"]
    out.update(move_acc=out["move_right"] / max(out["n_move"], 1), stay_acc=out["stay_right"] / max(out["n_stay"], 1),
               wrong_move_frac_stayed=out["move_wrong_stayed"] / n_wrong if n_wrong else None)
    return out


def _per_trial(arrays: dict, n: int) -> dict:
    """The per-trial arrays of an evaluation (first axis = trials)."""
    return {k: v for k, v in arrays.items() if v.shape[0] == n and (v.ndim == 1 or k.startswith("test/"))}


def _pooled_summary(arrays: dict, names: list[str]) -> dict:
    k = arrays["test/k"]
    out = {}
    for name in names:
        c, a = arrays[f"{name}/correct"], arrays[f"{name}/addr_ok"]
        out[name] = {"acc": float(c.mean()), "addr_ok": float(a.mean()),
                     "acc_given_addr_ok": float(c[a].mean()) if a.any() else None,
                     "acc_by_k": [float(c[k == kk].mean()) for kk in np.unique(k)],
                     "addr_ok_by_k": [float(a[k == kk].mean()) for kk in np.unique(k)]}
    return out


@torch.no_grad()
def evaluate_sets(kind: str, policy, world: World, rooms: RoomsParams | None = None, sets=SETS,
                  log=lambda s: None) -> tuple[dict, dict]:
    """Every set of room_sets (those in `sets`). Returns (summary, arrays): summary[set] = {"lowers", "pooled" (per
    condition: acc, addr_ok, acc | addr ok, by k), "per_room" (lower, n, closed acc and addr ok, the room's own
    evaluation summary), "steps" (pooled step diagnosis), "k"}; arrays "<set>/<key>" the pooled per-trial arrays and
    "<set>/room" the room index of every trial."""
    from hpcpfc_lab import t1_query, t1_rnn

    evaluate = t1_query.evaluate if kind == "query" else t1_rnn.evaluate
    rooms = rooms or world.conf.rooms
    lowers = room_sets(world, rooms)
    summary, arrays = {}, {}
    for name in sets:
        if name not in lowers:
            continue
        per_room, pooled, steps = [], {}, []
        for i, lo in enumerate(lowers[name]):
            w = room_world(world, name, i, lo, rooms.n_per_k_room)
            s, arr = evaluate(policy, w)
            arr = _per_trial(arr, s["n_test"])
            arr["room"] = np.full(s["n_test"], i, dtype=np.int16)
            for key, v in arr.items():
                pooled.setdefault(key, []).append(v)
            steps.append(step_diagnosis(kind, policy, w))
            closed = next(c["overall"] for c in s["conditions"] if c["name"] == "closed")
            per_room.append({"lower": [int(c) for c in lo], "n": s["n_test"], "closed_acc": closed["acc"],
                             "closed_addr_ok": closed["addr_ok"], "summary": s})
            log(f"  {name} room {i} {list(map(int, lo))}: closed {closed['acc']:.3f}")
        pooled = {key: np.concatenate(v) for key, v in pooled.items()}
        names = [c["name"] for c in per_room[0]["summary"]["conditions"]]
        summary[name] = {"lowers": lowers[name].tolist(), "pooled": _pooled_summary(pooled, names),
                         "per_room": per_room, "steps": _pool_steps(steps),
                         "k": [int(k) for k in np.unique(pooled["test/k"])]}
        for key, v in pooled.items():
            arrays[f"{name}/{key}"] = v
    return summary, arrays
