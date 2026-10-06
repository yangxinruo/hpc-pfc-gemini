"""T1 first form with the I-query interface: "from where you are, go k steps in direction d; what is there?", with
PFC naming each position by a query to an episodic key-value memory instead of moving MEC (docs/PLAN.md, I-query;
the design confirmed with the user on 2026-10-05). I-command's version is t1_rnn.

Everything but the PFC -> HPC channel is t1_rnn's: world (scaffold, vocabulary, room), placements, queries, cue,
horizon, splits, random streams (the same seed gives the same training draws and test trials), the trained PFC
(GRU, readback V^T [s_hat; -s_hat]) and the training method. HPC is pfc.query.QueryMemory: one slot per route
position of the environment, key = [g / sqrt(M); s / sqrt(Ns)], value = [g; s].

A trial (horizon T = the largest k, as t1_rnn):
    t = 0        bottom-up read of the slot where the animal is (the start; I-command: MEC at the start). PFC receives
                 the cue, the address readback g_hat (task.address_readback: the grid code of the slot read, full rank,
                 appended to the cue) and the readback V^T [s_hat; -s_hat] (as CA1 with x = 0 in I-command)
    t = 1..T     PFC's query q -> scores over the L slots -> attention -> read [g_hat; s_hat] -> PFC receives
                 cue + g_hat + readback
    answer       logits from the state after the last read
The correct slot at step t is the position start + min(t, k) d: where I-command's MEC is after t steps. PFC has no
velocity: to name the next position it must know where it is (g_hat) and shift it by d itself, and count k.

Training (supervised, teacher forcing, as t1_rnn): the read at step t is the correct slot (one-hot attention), so
nothing flows back through the memory; loss = mean over the T steps of the cross-entropy of the scores against the
correct slot (the counterpart of I-command's velocity cross-entropy) + answer_weight * answer cross-entropy.
The weights acting on the 2 Ns-dimensional readback learn at the fan-in-scaled rate (t1_rnn.readback_lr); the query
channel and the address readback weights at the normal rate. Rooms (rooms.train_region; hpcpfc_lab.rooms) as t1_rnn:
every training batch in its own room of the training region, the memory built from that room's route.

Evaluation conditions (test set; each one change from "closed"):
    teacher        reads driven by the correct slots
    closed         reads driven by PFC's own queries, soft attention (the mechanism)
    closed_hard    closed, the read is the argmax slot (one-hot attention)
    cut_readback   closed, PFC receives zeros instead of the item readback (every step, t = 0 included)
    cut_address    closed, PFC receives zeros instead of the address readback (only with task.address_readback)
    cut_query      closed, q = 0: uniform attention, s_hat = the mean of the environment's items
    freeze_query   closed, the memory ignores PFC's queries and returns the start's slot every step (the counterpart
                   of I-command's cut_velocity)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hpcpfc_lab.hpc.pi_noise import encode_phases, phases_of_state, shift_phases
from hpcpfc_lab.hpc.routes import unit_moves
from hpcpfc_lab.pfc.query import KEYS, QueryMemory, vocab_tensor
from hpcpfc_lab.pfc.rnn import PFCRNN
from hpcpfc_lab.t1_rnn import (RNN_SECTIONS, T1Batch, T1RNNConfig, World, _save, apply_overrides, config_dict,
                               config_from_raw, eval_batch, make_batch, readback_lr, training_rooms, val_test_note,
                               validate)
from hpcpfc_lab.t1_task import sample_placements


# --- configuration -------------------------------------------------------------------------------

@dataclass(frozen=True)
class QueryParams:
    """keys: "grid_item" (main), "grid" or "item" (pfc.query.KEYS); score_scale: the memory's fixed score gain
    (a training-method choice: it sets how fast the query's norm, i.e. the attention's sharpness, can grow)."""

    keys: str = "grid_item"
    score_scale: float = 10.0

    def __post_init__(self):
        if self.keys not in KEYS:
            raise ValueError(f"unknown keys {self.keys!r}; expected one of {KEYS}")
        if self.score_scale <= 0:
            raise ValueError(f"score_scale must be > 0, got {self.score_scale}")


@dataclass(frozen=True)
class QueryCheckParams:
    """No-training check (t1_query_check): n_envs placements and n_per_k queries per k of the check set; tol32:
    float32 tolerance; betas: effective inverse temperatures of the hand-set address query (score of the target =
    beta); ranks / n_random: hand-set low-rank queries (random subspaces drawn n_random times); scripted_beta: beta of
    the scripted policy; new_room_lower: lower corner of the new room (same size as the training room)."""

    n_envs: int = 20
    n_per_k: int = 50
    tol32: float = 1e-5
    betas: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0)
    ranks: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 50)
    n_random: int = 5
    scripted_beta: float = 100.0
    new_room_lower: tuple[int, ...] = (1000,)

    def __post_init__(self):
        object.__setattr__(self, "betas", tuple(float(b) for b in self.betas))
        object.__setattr__(self, "ranks", tuple(int(r) for r in self.ranks))
        object.__setattr__(self, "new_room_lower", tuple(int(c) for c in self.new_room_lower))


@dataclass(frozen=True)
class T1QueryConfig(T1RNNConfig):
    check: QueryCheckParams = QueryCheckParams()
    query: QueryParams = QueryParams()


QUERY_SECTIONS = {**RNN_SECTIONS, "check": QueryCheckParams, "query": QueryParams}


def query_config_from_raw(raw: dict, source: str = "config") -> T1QueryConfig:
    conf = config_from_raw(raw, source, QUERY_SECTIONS, T1QueryConfig)
    if not conf.pfc.has_query:
        raise ValueError(f"{source}: the I-query PFC needs a query channel (pfc.query_rank != 0)")
    return conf


def load_t1_query_config(path: str | Path, overrides: list[str] | None = None) -> tuple[T1QueryConfig, dict]:
    """Read {"hpc", "t1", "task", "query", "pfc", "split", "train", "eval", "check", "rooms", "seeds"}; returns
    (config, raw)."""
    raw = apply_overrides(json.loads(Path(path).read_text()), overrides or [], QUERY_SECTIONS)
    return query_config_from_raw(raw, str(path)), raw


def query_config_dict(conf: T1QueryConfig) -> dict:
    return config_dict(conf, QUERY_SECTIONS)


# --- the memory and the correct slots ------------------------------------------------------------

def vocab_t(world: World) -> torch.Tensor:
    """The world's vocabulary as a float32 tensor (cached on the world)."""
    if "_vocab_t" not in world.__dict__:
        world.__dict__["_vocab_t"] = vocab_tensor(world.vocab)
    return world.__dict__["_vocab_t"]


def memory(world: World, env_items: np.ndarray) -> QueryMemory:
    q = world.conf.query
    return QueryMemory(world.room, vocab_t(world), env_items, q.keys, q.score_scale)


def n_key(world: World) -> int:
    """Dimension of the memory's keys and of PFC's query: n_grid + Ns."""
    return world.n_grid + world.vocab.shape[0]


def slot_targets(world: World, batch: T1Batch) -> np.ndarray:
    """Route index of the correct slot at steps t = 1..T, (T, n): the position start + min(t, k) d."""
    q = batch.queries
    T, n, dim = world.conf.horizon, len(batch), world.dim
    steps = np.minimum(np.arange(1, T + 1)[:, None], q.k[None, :])                     # (T, n)
    pos = q.start[None] + steps[..., None] * q.direction[None]                         # (T, n, dim)
    idx = world.room.route_index(pos.reshape(-1, dim)).reshape(T, n)
    if np.any(idx < 0):
        raise ValueError("a correct position lies outside the room")
    return idx


# --- policies and the rollout --------------------------------------------------------------------

class ScriptedQuery:
    """A hand-written I-query policy with PFCRNN's interface (no training), to check the rollout and the memory. It
    reads d and k from the cue and the address readback g_hat (appended to the cue; needs task.address_readback) and
    names the next address: g_hat shifted by d while fewer than k steps are taken, g_hat afterwards (path integration
    done by PFC, exact on the phases). Query: q = (beta / score_scale) [g_next / sqrt(M); 0], so the target's score is
    beta; with basis B (n_grid, r) orthonormal, the grid part is projected, B B^T g_next (a rank-r query).
    keys "item": the memory has content keys only and the only content PFC has is the item it just read, so
    q = (beta / score_scale) [0; s_hat / sqrt(Ns)] (the content-only control: it can only stay where it is).
    Answer: the matched filter argmax_i <vocab_i, s_hat> over the vocabulary."""

    def __init__(self, world: World, beta: float, keys: str = "grid_item", basis: np.ndarray | None = None):
        if not world.conf.task.address_readback and keys != "item":
            raise ValueError("ScriptedQuery reads the address readback: task.address_readback must be on")
        self.grid = world.room.grid
        self.n_moves = world.n_moves
        self.n_grid = world.n_grid
        self.k_scale = world.conf.k_scale
        self.vocab = vocab_t(world)
        self.ns = world.vocab.shape[0]
        self.n_mod = len(self.grid.periods)
        self.gain = beta / world.conf.query.score_scale
        self.keys = keys
        self.basis = basis
        self.moves = unit_moves(world.dim).reshape(-1, world.dim)

    def init_state(self, n: int) -> dict:
        return {"t": -1, "cue": None, "s": None}

    def step(self, h: dict, cue: torch.Tensor, z: torch.Tensor) -> dict:
        return {"t": h["t"] + 1, "cue": cue, "s": z[:, :self.ns]}

    def next_address(self, h: dict) -> np.ndarray:
        """g_next (n, n_grid): the address readback shifted by d if fewer than k steps are taken."""
        cue = h["cue"].numpy()
        d = cue[:, :self.n_moves].argmax(axis=1)
        k = np.rint(cue[:, self.n_moves] * self.k_scale).astype(np.int64)
        g = cue[:, self.n_moves + 1:self.n_moves + 1 + self.n_grid]
        v = np.where((h["t"] < k)[:, None], self.moves[d], 0)                           # (n, dim)
        return encode_phases(self.grid, shift_phases(self.grid, phases_of_state(self.grid, g.T), v.T)).T

    def query(self, h: dict) -> torch.Tensor:
        n = h["cue"].shape[0]
        q = torch.zeros(n, self.n_grid + self.ns)
        if self.keys == "item":
            q[:, self.n_grid:] = h["s"] / self.ns**0.5
        else:
            g = self.next_address(h)
            if self.basis is not None:
                g = g @ self.basis @ self.basis.T
            q[:, :self.n_grid] = torch.from_numpy(g.astype(np.float32)) / self.n_mod**0.5
        return self.gain * q

    def answer_logits(self, h: dict) -> torch.Tensor:
        return h["s"] @ self.vocab


def rollout(policy, world: World, batch: T1Batch, mode: str = "teacher", retrieval: str = "soft",
            cut_readback: bool = False, cut_address: bool = False, cut_query: bool = False,
            freeze_query: bool = False, mem: QueryMemory | None = None) -> dict:
    """Run every trial of the batch through PFC -> memory -> PFC (see the module docstring). mem: the memory to use
    (default: the world's, built from the batch's environments).

    Returns scores (T, n, L) and answer_logits (n, K) as tensors (with gradients when the policy has them), and numpy
    arrays: targets (T, n) the correct slots, chosen (T, n) the argmax of PFC's scores, read (T, n) the slot read (soft
    retrieval: the argmax of the attention), att_target / att_max (T, n) the attention on the correct slot and its
    largest weight (softmax of PFC's scores, whatever was read)."""
    if mode not in ("teacher", "closed"):
        raise ValueError(f"mode must be 'teacher' or 'closed', got {mode!r}")
    conf = world.conf
    n, T = len(batch), conf.horizon
    mem = mem or memory(world, batch.env_items)
    targets = slot_targets(world, batch)
    start = batch.queries.start_idx
    rows = torch.arange(n)

    def inputs(g, s):
        z = torch.zeros(n, world.n_ca1) if cut_readback else torch.cat([s, -s], dim=1)
        if not conf.task.address_readback:
            return batch.cue, z
        return torch.cat([batch.cue, torch.zeros_like(g) if cut_address else g], dim=1), z

    g, s = mem.read_slots(start)
    h = policy.step(policy.init_state(n), *inputs(g, s))
    scores = []
    chosen, read = np.empty((T, n), dtype=np.int64), np.empty((T, n), dtype=np.int64)
    att_target, att_max = np.empty((T, n)), np.empty((T, n))
    for t in range(T):
        q = policy.query(h)
        if cut_query:
            q = torch.zeros_like(q)
        sc = mem.scores(q)
        scores.append(sc)
        with torch.no_grad():
            a = torch.softmax(sc.detach(), dim=1)
            chosen[t] = a.argmax(dim=1).numpy()
            att_target[t] = a[rows, torch.from_numpy(targets[t])].numpy()
            att_max[t] = a.max(dim=1).values.numpy()
        read[t] = targets[t] if mode == "teacher" else start if freeze_query else chosen[t]
        if mode == "closed" and not freeze_query and retrieval == "soft":
            g, s = mem.read(mem.attention(sc, "soft"))
        else:
            g, s = mem.read_slots(read[t])
        h = policy.step(h, *inputs(g, s))
    return {"scores": torch.stack(scores), "answer_logits": policy.answer_logits(h), "targets": targets,
            "chosen": chosen, "read": read, "att_target": att_target, "att_max": att_max}


def losses(res: dict, batch: T1Batch, answer_weight: float) -> dict[str, torch.Tensor]:
    sc = res["scores"]
    loss_q = F.cross_entropy(sc.reshape(-1, sc.shape[-1]), torch.from_numpy(res["targets"]).reshape(-1))
    loss_a = F.cross_entropy(res["answer_logits"], torch.from_numpy(batch.answer_item))
    return {"query": loss_q, "answer": loss_a, "total": loss_q + answer_weight * loss_a}


def trial_metrics(world: World, batch: T1Batch, res: dict) -> dict[str, np.ndarray]:
    """Per-trial outcomes.
        answer         PFC's answer (vocabulary id)
        correct        answer == the item at the destination
        addr_ok        the slot read at the last step is the destination
        step_acc       fraction of steps whose argmax slot is the correct one
        on_line        the last slot read lies on the ray start + j d (j >= 0 integer)
        count_err      j - k for those (0 elsewhere; see on_line)
        final_item     the item in the last slot read
        att_final      attention on the destination at the last step (softmax of PFC's scores)
    """
    q = batch.queries
    rows = np.arange(len(batch))
    answer = res["answer_logits"].detach().argmax(dim=1).numpy()
    final = res["read"][-1]
    disp = world.room.route[final] - q.start
    j = np.sum(disp * q.direction, axis=1)
    on_line = np.all(disp == j[:, None] * q.direction, axis=1) & (j >= 0)
    return {"answer": answer, "correct": answer == batch.answer_item, "addr_ok": final == q.answer,
            "step_acc": np.mean(res["chosen"] == res["targets"], axis=0), "on_line": on_line,
            "count_err": np.where(on_line, j - q.k, 0), "final_item": batch.env_items[rows, final],
            "att_final": res["att_target"][-1]}


def summarize(world: World, batch: T1Batch, m: dict) -> dict:
    """Per-k and overall summary of trial_metrics."""
    k = batch.queries.k

    def row(sel):
        ok, on = m["addr_ok"][sel], m["on_line"][sel]
        ce = m["count_err"][sel][on]
        return {"n": int(sel.sum()), "acc": float(m["correct"][sel].mean()), "addr_ok": float(ok.mean()),
                "acc_given_addr_ok": float(m["correct"][sel][ok].mean()) if ok.any() else None,
                "acc_given_addr_wrong": float(m["correct"][sel][~ok].mean()) if (~ok).any() else None,
                "answer_is_final_item": float(np.mean(m["answer"][sel] == m["final_item"][sel])),
                "answer_is_start_item": float(np.mean(m["answer"][sel] == batch.start_item[sel])),
                "step_acc": float(m["step_acc"][sel].mean()), "frac_off_line": float(1 - on.mean()),
                "att_final": float(m["att_final"][sel].mean()),
                "count_err_hist": {int(v): int(c) for v, c in zip(*np.unique(ce, return_counts=True))}}

    return {"overall": row(np.ones(len(k), dtype=bool)),
            "by_k": [{"k": int(kk), **row(k == kk)} for kk in np.unique(k)]}


# --- training ------------------------------------------------------------------------------------

def make_model(world: World) -> PFCRNN:
    conf = world.conf
    torch.manual_seed(int(world.streams["torch"].generate_state(1)[0]))
    return PFCRNN(conf.pfc, world.n_cue, world.n_ca1, 0, conf.task.n_items, n_query=n_key(world))


@torch.no_grad()
def quick_eval(model, world: World, batch: T1Batch) -> dict:
    """Teacher-forced and closed-loop (soft) performance on a batch."""
    out = {}
    for mode in ("teacher", "closed"):
        res = rollout(model, world, batch, mode)
        m = trial_metrics(world, batch, res)
        out[mode] = {"acc": float(m["correct"].mean()), "addr_ok": float(m["addr_ok"].mean()),
                     "step_acc": float(m["step_acc"].mean()), "att_final": float(m["att_final"].mean())}
        if mode == "teacher":
            out[mode]["loss"] = {k: float(v) for k, v in losses(res, batch, world.conf.train.answer_weight).items()}
    return out


def train(world: World, run_dir: Path, log=print) -> PFCRNN:
    """Supervised training with teacher forcing (as t1_rnn.train). Resumes from run_dir/checkpoint.pt if it exists.
    Writes train_log.jsonl (one line per evaluation) and checkpoint.pt."""
    conf, tp = world.conf, world.conf.train
    torch.set_num_threads(tp.torch_threads)
    model = make_model(world)
    rb = model.readback_params()
    rest = [p for p in model.parameters() if p.requires_grad and all(p is not q for q in rb)]
    groups = [{"params": rest}] + ([{"params": rb, "lr": readback_lr(tp, model.n_ca1)}] if rb else [])
    opt = torch.optim.Adam(groups, lr=tp.lr)
    rng = world.rng("train")
    pool = None
    if conf.split.n_train_envs is not None:
        pool = sample_placements(conf.split.n_train_envs, world.room.n_positions, conf.task.n_items, rng)
    rooms, val = training_rooms(world)
    ckpt, log_path = run_dir / "checkpoint.pt", run_dir / "train_log.jsonl"
    start, entries = 0, []
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if rooms is not None:
            rooms.rng.bit_generator.state = state["rooms_rng"]
        start = state["step"]
        entries = [e for e in (json.loads(l) for l in log_path.read_text().splitlines()) if e["step"] <= start]
        log(f"resumed from step {start}")
    log_path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    keys = ("query", "answer", "step_acc", "acc", "att_final")
    run = dict.fromkeys(keys, 0.0) | {"n": 0}
    t0 = time.time()
    for step in range(start, tp.n_steps):
        w = world if rooms is None else rooms.next_world()
        batch = make_batch(w, conf.train_k, tp.n_per_k, rng, pool)
        res = rollout(model, w, batch, "teacher")
        ls = losses(res, batch, tp.answer_weight)
        opt.zero_grad()
        ls["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tp.grad_clip)
        opt.step()
        m = trial_metrics(w, batch, res)
        run["query"] += ls["query"].item()
        run["answer"] += ls["answer"].item()
        run["step_acc"] += float(m["step_acc"].mean())
        run["acc"] += float(m["correct"].mean())
        run["att_final"] += float(m["att_final"].mean())
        run["n"] += 1
        done = step + 1
        if done % tp.eval_every == 0 or done == tp.n_steps:
            nn_ = max(run.pop("n"), 1)
            entry = {"step": done, "time": time.time() - t0, "train": {k: v / nn_ for k, v in run.items()},
                     **validate(quick_eval, model, world, val)}
            entries.append(entry)
            with log_path.open("a") as f:
                f.write(json.dumps(entry) + "\n")
            tr, vc = entry["train"], entry["val"]["closed"]
            log(f"step {done:6d}  loss q {tr['query']:.4f} a {tr['answer']:.4f}  train acc {tr['acc']:.3f} "
                f"(step acc {tr['step_acc']:.3f}, att {tr['att_final']:.3f})  val teacher "
                f"{entry['val']['teacher']['acc']:.3f}  val closed {vc['acc']:.3f} (addr {vc['addr_ok']:.3f}, "
                f"att {vc['att_final']:.3f}){val_test_note(entry)}  {entry['time']:.0f} s")
            run = dict.fromkeys(keys, 0.0) | {"n": 0}
        if done % tp.checkpoint_every == 0 or done == tp.n_steps:
            _save(ckpt, {"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state,
                         "torch_rng": torch.get_rng_state(), "step": done,
                         **({} if rooms is None else {"rooms_rng": rooms.rng.bit_generator.state})})
    return model


# --- final evaluation ----------------------------------------------------------------------------

def conditions(world: World) -> list[tuple[str, dict]]:
    conds = [("teacher", {"mode": "teacher"}), ("closed", {"mode": "closed"}),
             ("closed_hard", {"mode": "closed", "retrieval": "hard"}),
             ("cut_readback", {"mode": "closed", "cut_readback": True}),
             ("cut_query", {"mode": "closed", "cut_query": True}),
             ("freeze_query", {"mode": "closed", "freeze_query": True})]
    if world.conf.task.address_readback:
        conds.append(("cut_address", {"mode": "closed", "cut_address": True}))
    return conds


@torch.no_grad()
def evaluate(policy, world: World) -> tuple[dict, dict]:
    """All evaluation conditions on the test set (the same trials as t1_rnn.evaluate for the same seed). Returns
    (summary, arrays)."""
    conf = world.conf
    test = eval_batch(world, "test", conf.split.n_test_envs, conf.test_k, conf.t1.n_per_k)
    q = test.queries
    arrays = {"test/k": q.k, "test/start": q.start, "test/direction": q.direction,
              "test/answer_item": test.answer_item, "test/start_item": test.start_item}
    summary = {"n_test": len(test), "chance": 1.0 / world.room.n_positions, "horizon": conf.horizon, "conditions": []}
    mem = memory(world, test.env_items)
    for name, kw in conditions(world):
        res = rollout(policy, world, test, mem=mem, **kw)
        m = trial_metrics(world, test, res)
        summary["conditions"].append({"name": name, **summarize(world, test, m)})
        for key in ("correct", "answer", "addr_ok", "count_err", "on_line", "att_final"):
            arrays[f"{name}/{key}"] = m[key]
        if name == "closed":
            arrays["closed/read"] = res["read"].astype(np.int16)
            arrays["closed/chosen"] = res["chosen"].astype(np.int16)
            arrays["closed/att_target"] = res["att_target"].astype(np.float32)
            arrays["closed/att_max"] = res["att_max"].astype(np.float32)
    return summary, arrays
