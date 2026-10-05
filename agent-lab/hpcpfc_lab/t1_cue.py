"""T1 second form, variant 1 ("jump by content") with a trained PFC: "from where X is, go k steps in d; what is
there?" (docs/decisions.md, 2026-10-03 / 2026-10-05; the hand-set ceiling is t1_goal_check, variant 1; world,
vocabulary, placements, HPC bridge and training method from t1_rnn / t1_seek).

Query: landmark A (the query's start), a unit move d and k with A + k d in the environment; X = the item at A;
answer = the item at A + k d (a vocabulary id, read as the first form: a softmax over the vocabulary after the last
readback). The animal is at a current position P, uniform over the environment and independent of the query
(as t1_goal_check); only the control without pattern completion depends on it.

Cue (the whole trial): d's one-hot and k / k_scale (as the first form). Where X goes is pfc.content_source:
    "goal"   (default) the content channel reads X's one-hot directly (s~ = U_c V_c^T onehot(X)); the recurrent
             network never sees X, which it does not need (the answer is at A + k d, and there is no retry)
    "state"  X's one-hot is also part of the cell's cue and the content channel reads the RNN state; s~ then has
             rank <= H = 128, and a cue projected on 128 dimensions recalls the right address only ~85% of the time
             (t1_cue_check, content ceiling)
Actions: the unit moves, stay, and jump (index n_moves + 1, jump_action). Jump = LEC -> CA3 pattern completion
(interface.Command.complete): PFC's content s~ is placed in LEC, MEC is set to the address recalled from it through
the scaffold (bridge.HPCBatch.complete), and CA1 compares s_hat there with s~. LEC holds content only on a jump step;
on every other step it is empty (x = 0, e = -s_hat, as the first form). An empty LEC recalls nothing: a jump without
content leaves MEC where it is.

A trial (horizon T = the largest k + 1):
    t = 0        MEC at P; PFC receives cue + readback there (x = 0)
    t = 1..T     from its state PFC gives action logits and s~ -> HPC moves or jumps -> readback
    answer       logits from the state after the last readback
Correct actions: jump at t = 1, d at t = 2..k+1, stay afterwards (PFC counts k after the jump).

Training (supervised, teacher forcing: HPC is driven by the correct actions; LEC gets PFC's own s~ at the jump, as
variant 2): loss = mean action cross-entropy over the T steps + answer_weight * answer cross-entropy
+ cue.content_weight * mean over the steps whose correct action is the jump of ||s~ - X||^2 / Ns. With
cue.content_detach the s~ placed in LEC is detached, so the content channel learns only from its own supervision
(the pattern completion is numpy and not differentiable anyway; the detach keeps the task loss from reaching s~
through CA1's comparison at the jump). Control cue.content_teacher: in teacher mode LEC gets X itself at the jump
(the content is teacher-forced too), so the RNN trains on right recalls whatever its own s~; the content channel is
still supervised the same way, and the closed loop uses PFC's own s~. It separates "a poor cue recalls the wrong
place" from "training on recalls that went wrong" (with PFC's own s~ in training, the answer label is out of reach
whenever the recall is wrong).

Evaluation conditions (test set; each one change from "closed"):
    teacher        HPC driven by the correct actions (with cue.content_teacher also X in LEC at the jump)
    closed         HPC driven by PFC's own actions (argmax), exact path integration
    cut_readback   closed, PFC receives zeros instead of the CA1 output
    cut_content    closed, LEC empty at the jump: nothing to complete from, MEC stays (at P)
    cut_complete   closed, s~ is placed in LEC (CA1's target) but there is no pattern completion: MEC stays (at P)
    cut_velocity   closed, HPC ignores the moves (MEC stays at the recalled address; the jump still happens)
    f = ...        closed, cue noise: each component of the s~ placed in LEC has its sign flipped with probability f
                   (as T0 / t1_goal_check's flipped cue when s~ = X); CA1 compares s_hat with the flipped s~
    q = ...        closed, imagined-velocity noise ("velocity" model) on the steps PFC moves
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hpcpfc_lab.ca1_check import auc
from hpcpfc_lab.hpc.pi_noise import NoiseModel
from hpcpfc_lab.pfc.bridge import HPCBatch, ca1_z, move_index, stay_action
from hpcpfc_lab.pfc.rnn import PFCRNN
from hpcpfc_lab.t1_handset_check import p_zero_displacement
from hpcpfc_lab.t1_rnn import (SECTIONS, T1RNNConfig, World, _save, apply_overrides, config_dict, config_from_raw,
                               readback_lr)
from hpcpfc_lab.t1_task import T1Queries, route_index, sample_placements, sample_queries


def jump_action(dim: int) -> int:
    """Index of the jump (pattern completion): after the unit moves and stay."""
    return stay_action(dim) + 1


# --- configuration -------------------------------------------------------------------------------

@dataclass(frozen=True)
class CueParams:
    """content_weight: weight of the content loss; content_detach: the s~ placed in LEC is detached (see the module
    docstring); content_teacher: in teacher mode LEC gets X at the jump instead of PFC's s~ (a control, see the module
    docstring); eval_flip: cue-noise levels f of the evaluation."""

    content_weight: float = 1.0
    content_detach: bool = True
    content_teacher: bool = False
    eval_flip: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4)

    def __post_init__(self):
        f = tuple(float(x) for x in self.eval_flip)
        if any(x <= 0 or x >= 1 for x in f):
            raise ValueError(f"eval_flip must lie in (0, 1), got {f}")
        object.__setattr__(self, "eval_flip", f)


@dataclass(frozen=True)
class CueCheckParams:
    """No-training check (t1_cue_check): n_envs placements of the check set; tol: zero tolerance in float64; tol32:
    where the float32 CA1 output is involved; flip_fracs: cue-noise levels; content_ranks: ranks of the content
    ceiling (s~ = X projected on the top principal directions of the vocabulary); velocity_q: noise levels."""

    n_envs: int = 20
    tol: float = 1e-9
    tol32: float = 1e-4
    flip_fracs: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4)
    content_ranks: tuple[int, ...] = (16, 32, 64, 96, 128, 160, 192, 224, 256)
    velocity_q: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)

    def __post_init__(self):
        object.__setattr__(self, "flip_fracs", tuple(float(f) for f in self.flip_fracs))
        object.__setattr__(self, "content_ranks", tuple(int(r) for r in self.content_ranks))
        object.__setattr__(self, "velocity_q", tuple(float(q) for q in self.velocity_q))


@dataclass(frozen=True)
class T1CueConfig(T1RNNConfig):
    check: CueCheckParams = CueCheckParams()
    cue: CueParams = CueParams()

    @property
    def horizon(self) -> int:
        k_max = max(self.train_k + self.test_k)
        h = self.task.horizon or k_max + 1
        if h < k_max + 1:
            raise ValueError(f"horizon {h} must be at least the largest k + 1 ({k_max + 1}): the jump, then k moves")
        return int(h)


CUE_SECTIONS = {**SECTIONS, "check": CueCheckParams, "cue": CueParams}


def cue_config_from_raw(raw: dict, source: str = "config") -> T1CueConfig:
    return config_from_raw(raw, source, CUE_SECTIONS, T1CueConfig)


def load_t1_cue_config(path: str | Path, overrides: list[str] | None = None) -> tuple[T1CueConfig, dict]:
    """Read {"hpc", "t1", "task", "cue", "pfc", "split", "train", "eval", "check", "seeds"}; returns (config, raw)."""
    raw = apply_overrides(json.loads(Path(path).read_text()), overrides or [], CUE_SECTIONS)
    return cue_config_from_raw(raw, str(path)), raw


def cue_config_dict(conf: T1CueConfig) -> dict:
    d = config_dict(conf, CUE_SECTIONS)
    d["resolved"] = {"train_k": list(conf.train_k), "test_k": list(conf.test_k), "k_scale": conf.k_scale,
                     "horizon": conf.horizon, "lr_readback": conf.lr_readback, "n_cue": n_cue(conf)}
    return d


def n_moves(dim: int) -> int:
    return 2 * dim


def n_actions(dim: int) -> int:
    """Unit moves, stay and jump."""
    return n_moves(dim) + 2


def n_cue(conf: T1CueConfig) -> int:
    """Size of the cell's cue: d's one-hot and k / k_scale, plus X's one-hot with content_source "state"."""
    return n_moves(conf.hpc.dim) + 1 + (conf.task.n_items if conf.pfc.content_source == "state" else 0)


# --- batches -------------------------------------------------------------------------------------

@dataclass
class CueBatch:
    queries: T1Queries          # start = A (where X is), direction, k, dest = A + k d, answer (route index of dest)
    current: np.ndarray         # (n, dim) P, where MEC is at t = 0
    env_items: np.ndarray       # (n, L) vocabulary id at each route position of trial j's environment
    goal_item: np.ndarray       # (n,) vocabulary id of X (the item at A)
    answer_item: np.ndarray     # (n,) vocabulary id at A + k d
    dir_idx: np.ndarray         # (n,) action index of d
    targets: np.ndarray         # (T, n) correct action at each step
    cue: torch.Tensor           # (n, n_cue) the cell's cue
    goal: torch.Tensor          # (n, K) one-hot of X
    goal_pattern: torch.Tensor  # (n, Ns) X's LEC pattern (the content channel's supervision)

    def __len__(self) -> int:
        return len(self.goal_item)


def make_batch(world: World, k_values, n_per_k: int, rng: np.random.Generator, env_pool: np.ndarray | None = None,
               pick: str = "random") -> CueBatch:
    """n_per_k queries per k, each in its own environment (a fresh placement, or one from env_pool: random or trial
    j -> env j mod n with pick "cycle"), and a current position P uniform over the room's positions.
    Draw order: queries, placements / picks, current positions."""
    conf, room = world.conf, world.room
    K, dim = conf.task.n_items, world.dim
    q = sample_queries(room.box, k_values, n_per_k, rng)
    n = len(q)
    if env_pool is None:
        env_items = sample_placements(n, room.n_positions, K, rng)
    elif pick == "cycle":
        env_items = env_pool[np.arange(n) % len(env_pool)]
    else:
        env_items = env_pool[rng.integers(0, len(env_pool), size=n)]
    current = room.route[rng.integers(0, room.n_positions, size=n)]
    rows = np.arange(n)
    goal_item, answer_item = env_items[rows, q.start_idx], env_items[rows, q.answer]
    dir_idx = move_index(q.direction, dim)
    T = conf.horizon
    t = np.arange(T)[:, None]
    targets = np.where(t == 0, jump_action(dim), np.where(t <= q.k[None, :], dir_idx[None, :], stay_action(dim)))
    d_hot = F.one_hot(torch.from_numpy(dir_idx), n_moves(dim)).float()
    k_col = torch.from_numpy((q.k / conf.k_scale).astype(np.float32))[:, None]
    goal = F.one_hot(torch.from_numpy(goal_item), K).float()
    parts = [d_hot, k_col] + ([goal] if conf.pfc.content_source == "state" else [])
    pattern = torch.from_numpy(np.ascontiguousarray(world.vocab[:, goal_item].T, dtype=np.float32))
    return CueBatch(q, current, env_items, goal_item, answer_item, dir_idx, targets, torch.cat(parts, dim=1), goal,
                    pattern)


def eval_batch(world: World, stream: str, n_envs: int, k_values, n_per_k: int) -> CueBatch:
    """Validation / test set: n_envs placements, then the queries (trial j in env j mod n_envs)."""
    rng = world.rng(stream)
    pool = sample_placements(n_envs, world.room.n_positions, world.conf.task.n_items, rng)
    return make_batch(world, k_values, n_per_k, rng, pool, pick="cycle")


# --- policies and the rollout --------------------------------------------------------------------

class ScriptedCue:
    """HandsetT1Cue's commands with PFCRNN's interface (no training), to check the rollout, the bridge's pattern
    completion and the content channel: jump at t = 1, d at t = 2..k+1 (d and k read from the cue), stay
    afterwards; answer = the matched filter argmax_i <vocab_i, s_hat> over the vocabulary (the hand-set ideal decoder
    with the full readback).

    content    "goal": s~ = X (read from the goal one-hot the rollout passes); "basis": s~ = B B^T X for an
               orthonormal basis B (Ns, r_c) (the best a content channel of rank r_c can do on average when B spans
               the top principal directions of the vocabulary); "none": no content (as a PFC without a channel)
    """

    def __init__(self, vocab: np.ndarray, dim: int, k_scale: float, content: str = "goal",
                 basis: np.ndarray | None = None):
        if content not in ("goal", "basis", "none"):
            raise ValueError(f"unknown content {content!r}")
        if content == "basis" and basis is None:
            raise ValueError("content 'basis' needs a basis")
        self.vocab = vocab
        self.vocab_t = torch.from_numpy(vocab.astype(np.float32))
        self.ns = vocab.shape[0]
        self.dim = dim
        self.k_scale = k_scale
        self.content_kind = content
        self.basis = basis

    def init_state(self, n: int) -> dict:
        return {"t": -1, "s": None, "cue": None}

    def step(self, h: dict, cue: torch.Tensor, z: torch.Tensor) -> dict:
        return {"t": h["t"] + 1, "s": z[:, :self.ns], "cue": cue}

    def velocity_logits(self, h: dict) -> torch.Tensor:
        cue, nm, t = h["cue"], n_moves(self.dim), h["t"]
        d = cue[:, :nm].argmax(dim=1)
        k = torch.round(cue[:, nm] * self.k_scale).long()
        if t == 0:
            a = torch.full_like(d, jump_action(self.dim))
        else:
            a = torch.where(t <= k, d, torch.full_like(d, stay_action(self.dim)))
        return 10.0 * F.one_hot(a, n_actions(self.dim)).float()

    def content(self, h: dict, goal: torch.Tensor | None = None) -> torch.Tensor | None:
        if self.content_kind == "none":
            return None
        X = self.vocab[:, goal.numpy().argmax(axis=1)]
        sx = X if self.content_kind == "goal" else self.basis @ (self.basis.T @ X)
        return torch.from_numpy(np.ascontiguousarray(sx.T, dtype=np.float32))

    def answer_logits(self, h: dict) -> torch.Tensor:
        return h["s"] @ self.vocab_t


def rollout(policy, world: World, batch: CueBatch, mode: str = "teacher", noise: NoiseModel | None = None,
            rng: np.random.Generator | None = None, flip: float = 0.0, flip_rng: np.random.Generator | None = None,
            cut_readback: bool = False, cut_content: bool = False, cut_complete: bool = False,
            cut_velocity: bool = False, detach_content: bool = True, teacher_content: bool = False,
            record: bool = False) -> dict:
    """Run every trial of the batch through PFC -> HPC -> PFC (see the module docstring).

    Returns action_logits (T, n, n_actions), answer_logits (n, K) and content (a list of T tensors (n, Ns), with
    gradients when the policy has them; None without a content channel), and numpy arrays: actions (T, n) PFC's
    argmax choices (in teacher mode not sent to HPC), sent (T, n) what HPC received, placed (T, n) whether LEC held
    content, path_flat (T + 1, n) the address after each step; with record also e_mse (T + 1, n) = ||e||^2 / Ns of
    CA1 and content_err (T, n) = ||s~ - X||^2 / Ns of the content PFC produced (before cue noise; nan without a
    content channel).
    flip: cue noise (flip_rng draws one mask (n, Ns) per step on which some trial jumps). teacher_content: in teacher
    mode LEC gets X's pattern at the jump instead of PFC's s~ (cue.content_teacher).
    """
    if mode not in ("teacher", "closed"):
        raise ValueError(f"mode must be 'teacher' or 'closed', got {mode!r}")
    if flip > 0 and flip_rng is None:
        raise ValueError("cue noise needs flip_rng")
    dim = world.dim
    n, T, ns = len(batch), world.conf.horizon, world.vocab.shape[0]
    stay, jump = stay_action(dim), jump_action(dim)
    hpc = HPCBatch(world.room, world.vocab, batch.env_items, noise, rng, n_iter=world.conf.hpc.n_iter)
    hpc.reset(batch.current)
    z = ca1_z(hpc.s_hat())

    def rb(z):
        return torch.zeros_like(z) if cut_readback else z

    path, e_mse, c_err = [hpc.address()], [], []
    if record:
        e_mse.append((z[:, ns:] ** 2).mean(dim=1).numpy())
    h = policy.step(policy.init_state(n), batch.cue, rb(z))
    a_logits, contents = [], []
    actions, sent = np.empty((T, n), dtype=np.int64), np.empty((T, n), dtype=np.int64)
    placed = np.zeros((T, n), dtype=bool)
    for t in range(T):
        la = policy.velocity_logits(h)
        sx = policy.content(h, batch.goal)
        a_logits.append(la)
        contents.append(sx)
        actions[t] = la.detach().argmax(dim=1).numpy()
        a = batch.targets[t] if mode == "teacher" else actions[t]
        is_jump = a == jump
        sent[t] = np.where(is_jump, jump, stay) if cut_velocity else a
        hpc.move(np.where(is_jump, stay, sent[t]))
        lec = None
        placed[t] = is_jump & (sx is not None) & (not cut_content)
        if placed[t].any():
            if teacher_content and mode == "teacher":
                x = batch.goal_pattern
            else:
                x = sx.detach() if detach_content else sx
            if flip > 0:
                mask = torch.from_numpy(flip_rng.random((n, ns)) < flip)
                x = torch.where(mask, -x, x)
            x = x * torch.from_numpy(placed[t].astype(np.float32))[:, None]       # LEC empty where no jump
            if not cut_complete:
                hpc.complete(x.detach().numpy().T.astype(np.float64), placed[t])
            lec = x
        z = ca1_z(hpc.s_hat(), lec)
        h = policy.step(h, batch.cue, rb(z))
        path.append(hpc.address())
        if record:
            e_mse.append((z[:, ns:].detach() ** 2).mean(dim=1).numpy())
            c_err.append(np.full(n, np.nan) if sx is None
                         else ((sx.detach() - batch.goal_pattern) ** 2).mean(dim=1).numpy())
    res = {"action_logits": torch.stack(a_logits), "answer_logits": policy.answer_logits(h),
           "content": None if contents[0] is None else contents, "actions": actions, "sent": sent, "placed": placed,
           "path_flat": np.stack(path)}
    if record:
        res.update(e_mse=np.stack(e_mse), content_err=np.stack(c_err))
    return res


def losses(res: dict, batch: CueBatch, answer_weight: float, content_weight: float,
           dim: int) -> dict[str, torch.Tensor]:
    la = res["action_logits"]
    loss_v = F.cross_entropy(la.reshape(-1, la.shape[-1]), torch.from_numpy(batch.targets).reshape(-1))
    loss_a = F.cross_entropy(res["answer_logits"], torch.from_numpy(batch.answer_item))
    if res["content"] is None:
        loss_c = torch.zeros(())
    else:
        at_jump = batch.targets == jump_action(dim)                                  # (T, n)
        errs = [((c - batch.goal_pattern) ** 2).mean(dim=1)[torch.from_numpy(at_jump[t])]
                for t, c in enumerate(res["content"]) if at_jump[t].any()]
        loss_c = torch.cat(errs).mean()
    return {"action": loss_v, "answer": loss_a, "content": loss_c,
            "total": loss_v + answer_weight * loss_a + content_weight * loss_c}


def trial_metrics(world: World, batch: CueBatch, res: dict) -> dict[str, np.ndarray]:
    """Per-trial outcomes (closed loop; in teacher mode the addresses follow the correct actions).
        answer          PFC's answer (vocabulary id); correct: answer == the item at A + k d
        first_jump      step index (0-based) of the first jump HPC received (-1: none); n_jumps: jumps PFC chose
        recalled_flat   the address right after that jump (-1: none); recall_ok: it is A
        n_toward        moves in d after the first jump; n_other: moves other than d (whole trial)
        count_err       n_toward - k
        final_flat      the address after the last step; addr_ok: it is A + k d
        final_item      the item bound at the final address (-1 outside the room)
        p_kd_item       the item at P + k d (-1 outside): the answer expected without pattern completion
        jump_e_mse      ||e||^2 / Ns at the first jump (needs record; nan without a jump)
        step_acc        fraction of steps whose action is the correct one; seq_ok: all of them
    """
    acts, sent, path = res["actions"], res["sent"], res["path_flat"]
    room, dim = world.room, world.dim
    jump = jump_action(dim)
    T, n = acts.shape
    rows = np.arange(n)
    q = batch.queries
    sent_jump = sent == jump
    has_jump = sent_jump.any(axis=0)
    first = np.where(has_jump, sent_jump.argmax(axis=0), -1)
    recalled = np.where(has_jump, path[np.maximum(first, 0) + 1, rows], -1)
    after = np.arange(T)[:, None] > first[None, :]
    is_move = acts < stay_action(dim)
    n_toward = np.sum(after & has_jump[None] & (acts == batch.dir_idx[None]), axis=0)
    n_other = np.sum(is_move & (acts != batch.dir_idx[None]), axis=0)
    grid = room.grid
    final = path[-1]
    ri = room.route_index(grid.unflatten(final))
    final_item = np.where(ri >= 0, batch.env_items[rows, np.maximum(ri, 0)], -1)
    pk = route_index(room.box, batch.current + q.k[:, None] * q.direction)
    p_kd_item = np.where(pk >= 0, batch.env_items[rows, np.maximum(pk, 0)], -1)
    answer = res["answer_logits"].detach().argmax(dim=1).numpy()
    step_ok = acts == batch.targets
    out = {"answer": answer, "correct": answer == batch.answer_item, "first_jump": first,
           "n_jumps": np.sum(acts == jump, axis=0), "recalled_flat": recalled,
           "recall_ok": recalled == grid.flatten(q.start),
           "recalled_in_env": room.route_index(grid.unflatten(np.maximum(recalled, 0))) >= 0,
           "n_toward": n_toward, "n_other": n_other, "count_err": n_toward - q.k, "final_flat": final,
           "addr_ok": final == grid.flatten(q.dest), "final_item": final_item, "p_kd_item": p_kd_item,
           "step_acc": step_ok.mean(axis=0), "seq_ok": step_ok.all(axis=0)}
    if "e_mse" in res:
        out["jump_e_mse"] = np.where(has_jump, res["e_mse"][np.maximum(first, 0) + 1, rows], np.nan)
    return out


def summarize(world: World, batch: CueBatch, m: dict, q_noise: float | None = None) -> dict:
    """Overall and by k. Rates conditional on the recall (right / wrong) and on the final address."""
    k = batch.queries.k

    def frac(x, sel):
        return float(np.mean(x[sel])) if sel.any() else None

    def row(sel):
        ok, rec = m["addr_ok"], m["recall_ok"]
        clean = sel & (m["n_other"] == 0) & (m["first_jump"] >= 0)
        pk = sel & (m["p_kd_item"] >= 0)
        r = {"n": int(sel.sum()), "acc": frac(m["correct"], sel), "seq_ok": frac(m["seq_ok"], sel),
             "step_acc": frac(m["step_acc"], sel), "jumped_first": frac(m["first_jump"] == 0, sel),
             "one_jump": frac(m["n_jumps"] == 1, sel), "recall_ok": frac(rec, sel),
             "recall_wrong_in_env": frac(~rec & m["recalled_in_env"] & (m["first_jump"] >= 0), sel),
             "recall_wrong_out_env": frac(~rec & ~m["recalled_in_env"] & (m["first_jump"] >= 0), sel),
             "addr_ok": frac(ok, sel), "acc_given_addr_ok": frac(m["correct"], sel & ok),
             "acc_given_recall_ok": frac(m["correct"], sel & rec),
             "acc_given_recall_wrong": frac(m["correct"], sel & ~rec),
             "right_despite_wrong_recall": frac(m["correct"] & ~rec, sel),
             "answer_is_final_item": frac(m["answer"] == m["final_item"], sel),
             "answer_is_goal": frac(m["answer"] == batch.goal_item, sel),
             "answer_is_p_kd_item": frac(m["answer"] == m["p_kd_item"], pk),
             "frac_other_moves": frac(m["n_other"] > 0, sel),
             "count_err_hist": {int(v): int(c) for v, c in zip(*np.unique(m["count_err"][clean], return_counts=True))}}
        if "jump_e_mse" in m:
            e = m["jump_e_mse"]
            good, bad = sel & rec & np.isfinite(e), sel & ~rec & np.isfinite(e)
            qs = lambda x: [float(v) for v in np.quantile(x, [0, 0.5, 1])] if x.size else None
            r["jump_e_mse_recall_ok"] = qs(e[good])
            r["jump_e_mse_recall_wrong"] = qs(e[bad])
            r["auc_jump_e_detects_wrong_recall"] = auc(e[good], e[bad]) if good.any() and bad.any() else None
        return r

    by_k = []
    for kk in np.unique(k):
        r = {"k": int(kk), **row(k == kk)}
        if q_noise is not None:
            r["p_zero"] = p_zero_displacement(int(kk), q_noise, world.dim)
        by_k.append(r)
    return {"overall": row(np.ones(len(k), dtype=bool)), "by_k": by_k}


# --- training ------------------------------------------------------------------------------------

def make_model(world: World) -> PFCRNN:
    conf = world.conf
    torch.manual_seed(int(world.streams["torch"].generate_state(1)[0]))
    return PFCRNN(conf.pfc, n_cue(conf), world.n_ca1, n_actions(world.dim), conf.task.n_items,
                  n_goal=conf.task.n_items)


def _losses(world: World, res: dict, batch: CueBatch) -> dict[str, torch.Tensor]:
    conf = world.conf
    return losses(res, batch, conf.train.answer_weight, conf.cue.content_weight, world.dim)


@torch.no_grad()
def quick_eval(model, world: World, batch: CueBatch) -> dict:
    """Teacher-forced and closed-loop performance on a batch (exact path integration)."""
    out = {}
    for mode in ("teacher", "closed"):
        res = rollout(model, world, batch, mode, detach_content=world.conf.cue.content_detach,
                      teacher_content=world.conf.cue.content_teacher)
        m = trial_metrics(world, batch, res)
        out[mode] = {"acc": float(m["correct"].mean()), "seq_ok": float(m["seq_ok"].mean()),
                     "recall_ok": float(m["recall_ok"].mean()), "addr_ok": float(m["addr_ok"].mean())}
        if mode == "teacher":
            out[mode]["loss"] = {k: float(v) for k, v in _losses(world, res, batch).items()}
    return out


def train(world: World, run_dir: Path, log=print) -> PFCRNN:
    """Supervised training with teacher forcing (as t1_rnn.train / t1_seek.train). Resumes from
    run_dir/checkpoint.pt if it exists. Writes train_log.jsonl (one line per evaluation) and checkpoint.pt."""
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
    val = eval_batch(world, "val", conf.split.n_val_envs, conf.test_k, tp.n_val_per_k)
    ckpt, log_path = run_dir / "checkpoint.pt", run_dir / "train_log.jsonl"
    start, entries = 0, []
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        start = state["step"]
        entries = [e for e in (json.loads(l) for l in log_path.read_text().splitlines()) if e["step"] <= start]
        log(f"resumed from step {start}")
    log_path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    keys = ("action", "answer", "content", "step_acc", "acc", "recall_ok")
    run = dict.fromkeys(keys, 0.0) | {"n": 0}
    t0 = time.time()
    for step in range(start, tp.n_steps):
        batch = make_batch(world, conf.train_k, tp.n_per_k, rng, pool)
        res = rollout(model, world, batch, "teacher", detach_content=conf.cue.content_detach,
                      teacher_content=conf.cue.content_teacher)
        ls = _losses(world, res, batch)
        opt.zero_grad()
        ls["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tp.grad_clip)
        opt.step()
        m = trial_metrics(world, batch, res)
        for key in ("action", "answer", "content"):
            run[key] += ls[key].item()
        run["step_acc"] += float(m["step_acc"].mean())
        run["acc"] += float(m["correct"].mean())
        run["recall_ok"] += float(m["recall_ok"].mean())
        run["n"] += 1
        done = step + 1
        if done % tp.eval_every == 0 or done == tp.n_steps:
            nn_ = max(run.pop("n"), 1)
            entry = {"step": done, "time": time.time() - t0, "train": {k: v / nn_ for k, v in run.items()},
                     "val": quick_eval(model, world, val)}
            entries.append(entry)
            with log_path.open("a") as f:
                f.write(json.dumps(entry) + "\n")
            tr, vc = entry["train"], entry["val"]["closed"]
            log(f"step {done:6d}  loss a {tr['action']:.4f} ans {tr['answer']:.4f} c {tr['content']:.4f}  "
                f"train acc {tr['acc']:.3f} (recall {tr['recall_ok']:.3f})  val teacher acc "
                f"{entry['val']['teacher']['acc']:.3f}  val closed {vc['acc']:.3f} (recall {vc['recall_ok']:.3f}, "
                f"addr {vc['addr_ok']:.3f}, seq {vc['seq_ok']:.3f})  {entry['time']:.0f} s")
            run = dict.fromkeys(keys, 0.0) | {"n": 0}
        if done % tp.checkpoint_every == 0 or done == tp.n_steps:
            _save(ckpt, {"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state,
                         "torch_rng": torch.get_rng_state(), "step": done})
    return model


# --- final evaluation ----------------------------------------------------------------------------

@torch.no_grad()
def evaluate(policy, world: World) -> tuple[dict, dict]:
    """All evaluation conditions on the test set. Returns (summary, arrays)."""
    conf = world.conf
    test = eval_batch(world, "test", conf.split.n_test_envs, conf.test_k, conf.t1.n_per_k)
    nrng = world.rng("noise")
    noise_seeds = nrng.integers(0, 2**63 - 1, size=len(conf.eval.velocity_q))
    flip_seeds = nrng.integers(0, 2**63 - 1, size=len(conf.cue.eval_flip))
    conds = [("teacher", {"mode": "teacher"}), ("closed", {"mode": "closed"}),
             ("cut_readback", {"mode": "closed", "cut_readback": True}),
             ("cut_content", {"mode": "closed", "cut_content": True}),
             ("cut_complete", {"mode": "closed", "cut_complete": True}),
             ("cut_velocity", {"mode": "closed", "cut_velocity": True})]
    conds += [(f"f={f:g}", {"mode": "closed", "flip": f, "flip_rng": np.random.default_rng(s)})
              for f, s in zip(conf.cue.eval_flip, flip_seeds)]
    conds += [(f"q={q:g}", {"mode": "closed", "noise": NoiseModel("velocity", q), "rng": np.random.default_rng(s)})
              for q, s in zip(conf.eval.velocity_q, noise_seeds)]
    q = test.queries
    arrays = {"test/k": q.k, "test/start": q.start, "test/direction": q.direction, "test/current": test.current,
              "test/goal_item": test.goal_item, "test/answer_item": test.answer_item}
    summary = {"n_test": len(test), "chance": 1.0 / world.room.n_positions, "horizon": conf.horizon, "conditions": []}
    for name, kw in conds:
        res = rollout(policy, world, test, record=True, detach_content=conf.cue.content_detach,
                      teacher_content=conf.cue.content_teacher, **kw)
        m = trial_metrics(world, test, res)
        qn = kw["noise"].level if "noise" in kw else None
        summary["conditions"].append({"name": name, "q": qn, "f": kw.get("flip"), **summarize(world, test, m, qn)})
        for key in ("correct", "answer", "recall_ok", "addr_ok", "seq_ok", "jump_e_mse"):
            arrays[f"{name}/{key}"] = m[key]
        if name in ("teacher", "closed"):
            arrays[f"{name}/content_err"] = res["content_err"].astype(np.float32)
            arrays[f"{name}/e_mse"] = res["e_mse"].astype(np.float32)
        if name == "closed":
            arrays["closed/actions"] = res["actions"].astype(np.int8)
            arrays["closed/path_flat"] = res["path_flat"]
    ce = arrays["teacher/content_err"][0]
    summary["content_err_at_jump"] = float(np.nanmean(ce)) if np.isfinite(ce).any() else None
    return summary, arrays
