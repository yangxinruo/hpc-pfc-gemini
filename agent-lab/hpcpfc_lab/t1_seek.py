"""T1 second form, variant 2 ("walk until it matches") with a trained PFC: "from here, going in d, after how
many steps is X?" (docs/decisions.md, 2026-10-03 / 2026-10-04; the hand-set ceiling is t1_goal_check,
variant 2; the first form with a trained PFC is t1_rnn, whose world, vocabulary, placements, HPC bridge and
training method are reused here).

Goal X: a vocabulary item, given to PFC as a one-hot over the vocabulary (K), with the one-hot of d, for the
whole trial. Where it goes is pfc.content_source:
    "state"  variant 2A: the cell's cue is [d, X]; the content channel reads the RNN state
    "goal"   variant 2B: the cell's cue is d only; the content channel reads X's one-hot directly, so the
             recurrent network never sees X and can only learn of it through CA1
Content channel (pfc.content_rank; 0: none): with every walk command PFC places s~ in LEC as CA1's comparison
target x (no pattern completion), and CA1 returns [s_hat; s~ - s_hat] (bridge.ca1_z). At t = 0, before
PFC's first command, x = 0.

Present goal: X is the item bound at start + k d (k >= 1). Absent goal: X is a vocabulary item that is not
in this environment (decisions: K > L leaves K - L of them); its trial's (start, d) are drawn as those of a
present trial with a k drawn uniformly from the k values.

A trial (horizon T = the largest k + seek.extra_steps):
    t = 0        MEC at the start; PFC receives cue + readback there (x = 0)
    t = 1..T     from its state PFC gives velocity logits and s~ -> action -> HPC moves; CA1 compares the new
                 address with s~ -> readback
Correct actions: present goal, d for steps 1..k then stay; absent goal, d at every step. "Stay" is the stop:
PFC's answer is the number of moves before its first stay (none within T: "not found").

Training (supervised, teacher forcing): loss = mean velocity cross-entropy over all T steps
+ seek.content_weight * mean over steps of ||s~_t - X||^2 / Ns. With seek.content_detach the readback is
built from s~ detached, so the content channel learns only from its own supervision and the task loss does
not reach it through CA1 (otherwise PFC -> LEC -> CA1 -> PFC could become an extra memory loop and s~ would
no longer be "what X looks like"). Control seek.content_to_lec = False: s~ is produced and supervised as above but
never placed in LEC (x = 0 in training and test), which separates the effect of the content supervision on the
RNN from the effect of CA1's comparison. Batches: n_per_k present-goal trials per k, plus n_per_k absent-goal
trials (seek.absent).

Evaluation conditions (test set; each one change from "closed"):
    teacher        HPC driven by the correct actions
    closed         HPC driven by PFC's own actions (argmax), exact path integration
    cut_readback   closed, PFC receives zeros instead of the CA1 output
    cut_content    closed, nothing in LEC (x = 0, e = -s_hat at every step)
    cut_velocity   closed, HPC ignores PFC's velocity (MEC stays at the start)
    q = ...        closed, imagined-velocity noise ("velocity" model) on the steps PFC moves
Outcomes (SEEK_OUTCOMES, from PFC's first stay and where the walk was then):
    right               present goal: stopped at the target after exactly k moves;
                        absent goal: never stopped (= not_found, which is right there)
    target_wrong_count  stopped at the target after a number of moves other than k (velocity noise)
    false_in_env        stopped at another position of the environment
    false_out_env       stopped outside the environment
    not_found           never stopped within T
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hpcpfc_lab.hpc.pi_noise import NoiseModel
from hpcpfc_lab.hpc.routes import Box
from hpcpfc_lab.interface import Readback
from hpcpfc_lab.pfc.bridge import HPCBatch, ca1_z, move_index, stay_action
from hpcpfc_lab.pfc.rnn import PFCRNN
from hpcpfc_lab.t1_goal_check import p_first_hit_at_k
from hpcpfc_lab.t1_rnn import (SECTIONS, T1RNNConfig, World, _save, apply_overrides, build_world, config_dict,
                               config_from_raw, readback_lr)
from hpcpfc_lab.t1_task import T1Queries, route_index, sample_placements, sample_queries, valid_pairs

SEEK_OUTCOMES = ("right", "target_wrong_count", "false_in_env", "false_out_env", "not_found")


# --- configuration -------------------------------------------------------------------------------

@dataclass(frozen=True)
class SeekParams:
    """extra_steps: horizon = largest k + extra_steps (task.horizon overrides it); absent: add n_per_k
    absent-goal trials to every training batch and to the validation / test sets; content_weight: weight of
    the content loss; content_detach: the readback is built from s~ detached (see the module docstring);
    content_to_lec: s~ is placed in LEC (False: produced and supervised, never placed; a control)."""

    extra_steps: int = 4
    absent: bool = True
    content_weight: float = 1.0
    content_detach: bool = True
    content_to_lec: bool = True


@dataclass(frozen=True)
class SeekCheckParams:
    """No-training check (t1_seek_check): n_envs placements of the check set; tol: zero tolerance in float64;
    tol32: tolerance where the float32 CA1 output is involved; theta: the hand-set stopping threshold on the
    mismatch estimate; ranks: random readback ranks; content_ranks: ranks of the content ceiling (s~ = X
    projected on the top principal directions of the vocabulary); velocity_q: noise levels."""

    n_envs: int = 20
    tol: float = 1e-9
    tol32: float = 1e-4
    theta: float = 1.0
    ranks: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    content_ranks: tuple[int, ...] = (1, 4, 16, 32, 64, 128, 256)
    velocity_q: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)

    def __post_init__(self):
        for name in ("ranks", "content_ranks"):
            object.__setattr__(self, name, tuple(int(r) for r in getattr(self, name)))
        object.__setattr__(self, "velocity_q", tuple(float(q) for q in self.velocity_q))


@dataclass(frozen=True)
class T1SeekConfig(T1RNNConfig):
    check: SeekCheckParams = SeekCheckParams()
    seek: SeekParams = SeekParams()

    @property
    def horizon(self) -> int:
        k_max = max(self.train_k + self.test_k)
        h = self.task.horizon or k_max + self.seek.extra_steps
        if h <= k_max:
            raise ValueError(f"horizon {h} must exceed the largest k ({k_max}) so that the stop is observed")
        return int(h)


SEEK_SECTIONS = {**SECTIONS, "check": SeekCheckParams, "seek": SeekParams}


def seek_config_from_raw(raw: dict, source: str = "config") -> T1SeekConfig:
    return config_from_raw(raw, source, SEEK_SECTIONS, T1SeekConfig)


def load_t1_seek_config(path: str | Path, overrides: list[str] | None = None) -> tuple[T1SeekConfig, dict]:
    """Read {"hpc", "t1", "task", "seek", "pfc", "split", "train", "eval", "check", "seeds"}; returns
    (config, raw)."""
    raw = apply_overrides(json.loads(Path(path).read_text()), overrides or [], SEEK_SECTIONS)
    return seek_config_from_raw(raw, str(path)), raw


def seek_config_dict(conf: T1SeekConfig) -> dict:
    d = config_dict(conf, SEEK_SECTIONS)
    d["resolved"] = {"train_k": list(conf.train_k), "test_k": list(conf.test_k), "horizon": conf.horizon,
                     "lr_readback": conf.lr_readback, "n_cue": n_cue(conf)}
    return d


def n_cue(conf: T1SeekConfig) -> int:
    """Size of the cell's cue: d's one-hot (2 dim unit moves), plus X's one-hot in variant 2A."""
    n_moves = 2 * conf.hpc.dim
    return n_moves + (conf.task.n_items if conf.pfc.content_source == "state" else 0)


# --- batches -------------------------------------------------------------------------------------

@dataclass
class SeekBatch:
    queries: T1Queries         # start, direction, k, dest; absent goals: the k their (start, d) were drawn with
    present: np.ndarray        # (n,) the goal is bound in the environment, at dest
    env_items: np.ndarray      # (n, L) vocabulary id at each route position of trial j's environment
    goal_item: np.ndarray      # (n,) vocabulary id of X
    dir_idx: np.ndarray        # (n,) action index of d
    targets: np.ndarray        # (T, n) correct action at each step
    cue: torch.Tensor          # (n, n_cue) the cell's cue
    goal: torch.Tensor         # (n, K) one-hot of X
    goal_pattern: torch.Tensor  # (n, Ns) X's LEC pattern (the content channel's supervision)

    def __len__(self) -> int:
        return len(self.goal_item)


def _concat(a: T1Queries, b: T1Queries) -> T1Queries:
    return T1Queries(*(np.concatenate([x, y]) for x, y in zip(
        (a.start, a.direction, a.k, a.dest, a.answer, a.start_idx),
        (b.start, b.direction, b.k, b.dest, b.answer, b.start_idx))))


def sample_absent_queries(box: Box, k_values, n: int, rng) -> T1Queries:
    """n (start, d) pairs distributed as those of present-goal queries with k uniform over k_values: one
    rng.integers call for the k's, then one per distinct k (ascending) for the pairs."""
    ks = np.asarray(k_values, dtype=np.int64)[rng.integers(0, len(k_values), size=n)]
    start = np.empty((n, box.dim), dtype=np.int64)
    direction = np.empty((n, box.dim), dtype=np.int64)
    for k in np.unique(ks):
        idx = np.flatnonzero(ks == k)
        s, d = valid_pairs(box, int(k))
        pick = rng.integers(0, len(s), size=len(idx))
        start[idx], direction[idx] = s[pick], d[pick]
    dest = start + ks[:, None] * direction
    return T1Queries(start, direction, ks, dest, route_index(box, dest), route_index(box, start))


def absent_items(env_items: np.ndarray, n_items: int, rng) -> np.ndarray:
    """For each environment (row), a vocabulary id that is not in it, uniform over those; one rng.random call."""
    n = len(env_items)
    score = rng.random((n, n_items))
    score[np.arange(n)[:, None], env_items] = 2.0
    return np.argmin(score, axis=1)


def make_batch(world: World, k_values, n_per_k: int, rng: np.random.Generator, env_pool: np.ndarray | None = None,
               pick: str = "random", n_absent: int = 0) -> SeekBatch:
    """n_per_k present-goal queries per k, then n_absent absent-goal queries; each trial in its own environment
    (a fresh placement, or one from env_pool: random or trial j -> env j mod n with pick "cycle").
    Draw order: present queries, absent queries, placements / picks, absent goals."""
    conf, room = world.conf, world.room
    K = conf.task.n_items
    q = sample_queries(room.box, k_values, n_per_k, rng)
    n_present = len(q)
    if n_absent:
        q = _concat(q, sample_absent_queries(room.box, k_values, n_absent, rng))
    n = len(q)
    if env_pool is None:
        env_items = sample_placements(n, room.n_positions, K, rng)
    elif pick == "cycle":
        env_items = env_pool[np.arange(n) % len(env_pool)]
    else:
        env_items = env_pool[rng.integers(0, len(env_pool), size=n)]
    present = np.arange(n) < n_present
    rows = np.arange(n)
    goal_item = np.empty(n, dtype=np.int64)
    goal_item[present] = env_items[rows[present], q.answer[present]]
    if n_absent:
        goal_item[~present] = absent_items(env_items[~present], K, rng)
    dir_idx = move_index(q.direction, world.dim)
    T = conf.horizon
    walk = (np.arange(T)[:, None] < q.k[None, :]) | ~present[None, :]
    targets = np.where(walk, dir_idx[None, :], stay_action(world.dim))
    d_hot = F.one_hot(torch.from_numpy(dir_idx), world.n_moves).float()
    goal = F.one_hot(torch.from_numpy(goal_item), K).float()
    cue = torch.cat([d_hot, goal], dim=1) if conf.pfc.content_source == "state" else d_hot
    pattern = torch.from_numpy(np.ascontiguousarray(world.vocab[:, goal_item].T, dtype=np.float32))
    return SeekBatch(q, present, env_items, goal_item, dir_idx, targets, cue, goal, pattern)


def eval_batch(world: World, stream: str, n_envs: int, k_values, n_per_k: int) -> SeekBatch:
    """Validation / test set: n_envs placements, then the queries (trial j in env j mod n_envs), with n_per_k
    absent-goal trials when seek.absent."""
    rng = world.rng(stream)
    pool = sample_placements(n_envs, world.room.n_positions, world.conf.task.n_items, rng)
    n_absent = n_per_k if world.conf.seek.absent else 0
    return make_batch(world, k_values, n_per_k, rng, pool, pick="cycle", n_absent=n_absent)


# --- policies and the rollout --------------------------------------------------------------------

class ScriptedSeek:
    """HandsetT1Seek's rule with PFCRNN's interface (no training), to check the rollout, the bridge and the
    content channel. Expects variant 2A's cue [d one-hot, X one-hot].

    content    "goal": s~ = X; "basis": s~ = B B^T X for an orthonormal basis B (Ns, r_c) (the best a content
               channel of rank r_c can do on average when B spans the top principal directions of the
               vocabulary); "none": nothing in LEC
    reference  r*, the readback expected at the target: "content" r* = V^T [s~; 0] (a perfect match with the
               content placed, as handset.match_reference); "goal" r* = V^T [X; -X] (the target with nothing
               in LEC). The estimate ||V^T z - r*||^2 / (gain 2 Ns) is the same for s~ = X with "content" and
               for "none" with "goal": both are ||W^T (X - s_hat)||^2 / (gain 2 Ns), W = V_lower - V_upper
               (t1_seek_check D6).
    v = d until the estimate is <= theta at some step t >= 1 (the readback at t = 0 is not used: x = 0 there
    and X is never at the start), then stay. The state records every estimate (est_hist); last_state is the
    state after the latest step (the rollout does not return it).
    """

    def __init__(self, vocab: np.ndarray, n_moves: int, readback: Readback, theta: float = 1.0,
                 content: str = "goal", basis: np.ndarray | None = None, reference: str = "content"):
        if content not in ("goal", "basis", "none") or reference not in ("content", "goal"):
            raise ValueError(f"unknown content {content!r} or reference {reference!r}")
        if content == "basis" and basis is None:
            raise ValueError("content 'basis' needs a basis")
        if content == "none" and reference == "content":
            raise ValueError("with nothing in LEC the reference must be 'goal'")
        self.vocab = vocab
        self.ns = vocab.shape[0]
        self.n_moves = n_moves
        self.readback = readback
        self.theta = theta
        self.content_kind = content
        self.basis = basis
        self.reference = reference

    def init_state(self, n: int) -> dict:
        return {"t": -1, "stopped": np.zeros(n, dtype=bool), "est_hist": []}

    def _setup(self, cue: torch.Tensor) -> dict:
        c = cue.numpy()
        X = self.vocab[:, c[:, self.n_moves:].argmax(axis=1)]                 # (Ns, n)
        if self.content_kind == "goal":
            sx = X
        elif self.content_kind == "basis":
            sx = self.basis @ (self.basis.T @ X)
        else:
            sx = None
        if self.reference == "content":
            ref = self.readback(np.concatenate([sx, np.zeros_like(sx)], axis=0))
        else:
            ref = self.readback(np.concatenate([X, -X], axis=0))
        return {"d": c[:, :self.n_moves].argmax(axis=1), "sx": sx, "ref": ref}

    def step(self, h: dict, cue: torch.Tensor, z: torch.Tensor) -> dict:
        h = dict(h, t=h["t"] + 1)
        if h["t"] == 0:
            h.update(self._setup(cue))
        r = self.readback(z.numpy().T.astype(np.float64))
        dr = r - h["ref"]
        est = np.einsum("ij,ij->j", dr, dr) / (self.readback.gain * 2 * self.ns)
        h["est_hist"] = h["est_hist"] + [est]
        if h["t"] >= 1:
            h["stopped"] = h["stopped"] | (est <= self.theta)
        self.last_state = h
        return h

    def velocity_logits(self, h: dict) -> torch.Tensor:
        a = np.where(h["stopped"], self.n_moves, h["d"])
        return 10.0 * F.one_hot(torch.from_numpy(a), self.n_moves + 1).float()

    def content(self, h: dict, goal: torch.Tensor | None = None) -> torch.Tensor | None:
        sx = h["sx"]
        return None if sx is None else torch.from_numpy(np.ascontiguousarray(sx.T, dtype=np.float32))


def rollout(policy, world: World, batch: SeekBatch, mode: str = "teacher", noise: NoiseModel | None = None,
            rng: np.random.Generator | None = None, cut_readback: bool = False, cut_content: bool = False,
            cut_velocity: bool = False, detach_content: bool = True, content_to_lec: bool = True,
            record: bool = False) -> dict:
    """Run every trial of the batch through PFC -> HPC -> PFC (see the module docstring).

    Returns velocity_logits (T, n, n_actions) and content (a list of T tensors (n, Ns), with gradients when
    the policy has them; None without a content channel), and numpy arrays: actions (T, n) PFC's argmax
    choices (in teacher mode not sent to HPC), sent (T, n) what HPC received, path_flat (T + 1, n) the address
    after each step; with record also e_mse (T + 1, n) = ||e||^2 / Ns of CA1 and content_err (T, n) =
    ||s~ - X||^2 / Ns of the content PFC produced, placed in LEC or not (nan without a content channel).
    content_to_lec False: s~ is produced but never placed in LEC (x = 0), as cut_content.
    """
    if mode not in ("teacher", "closed"):
        raise ValueError(f"mode must be 'teacher' or 'closed', got {mode!r}")
    n, T, ns = len(batch), world.conf.horizon, world.vocab.shape[0]
    stay = stay_action(world.dim)
    hpc = HPCBatch(world.room, world.vocab, batch.env_items, noise, rng)
    out = hpc.reset(batch.queries.start)
    z = ca1_z(out["s_hat"])

    def rb(z):
        return torch.zeros_like(z) if cut_readback else z

    path, e_mse, c_err = [hpc.address()], [], []
    if record:
        e_mse.append((z[:, ns:] ** 2).mean(dim=1).numpy())
    h = policy.step(policy.init_state(n), batch.cue, rb(z))
    v_logits, contents = [], []
    actions, sent = np.empty((T, n), dtype=np.int64), np.empty((T, n), dtype=np.int64)
    for t in range(T):
        lv = policy.velocity_logits(h)
        sx = policy.content(h, batch.goal)
        v_logits.append(lv)
        contents.append(sx)
        actions[t] = lv.detach().argmax(dim=1).numpy()
        a = batch.targets[t] if mode == "teacher" else actions[t]
        sent[t] = np.full(n, stay) if cut_velocity else a
        out = hpc.step(sent[t])
        lec = None if (sx is None or cut_content or not content_to_lec) else (sx.detach() if detach_content else sx)
        z = ca1_z(out["s_hat"], lec)
        h = policy.step(h, batch.cue, rb(z))
        path.append(hpc.address())
        if record:
            e_mse.append((z[:, ns:].detach() ** 2).mean(dim=1).numpy())
            c_err.append(np.full(n, np.nan) if sx is None
                         else ((sx.detach() - batch.goal_pattern) ** 2).mean(dim=1).numpy())
    res = {"velocity_logits": torch.stack(v_logits), "content": None if contents[0] is None else contents,
           "actions": actions, "sent": sent, "path_flat": np.stack(path)}
    if record:
        res.update(e_mse=np.stack(e_mse), content_err=np.stack(c_err))
    return res


def losses(res: dict, batch: SeekBatch, content_weight: float) -> dict[str, torch.Tensor]:
    vl = res["velocity_logits"]
    loss_v = F.cross_entropy(vl.reshape(-1, vl.shape[-1]), torch.from_numpy(batch.targets).reshape(-1))
    if res["content"] is None:
        loss_c = torch.zeros(())
    else:
        loss_c = torch.stack([((c - batch.goal_pattern) ** 2).mean() for c in res["content"]]).mean()
    return {"velocity": loss_v, "content": loss_c, "total": loss_v + content_weight * loss_c}


def trial_metrics(world: World, batch: SeekBatch, res: dict) -> dict[str, np.ndarray]:
    """Per-trial outcomes from PFC's actions (closed loop; in teacher mode only step_acc / seq_ok / answer mean
    something, the addresses follow the correct actions).
        answer       moves before PFC's first stay (-1: never stopped within T)
        stop_flat    the address at that first stay (-1: never stopped)
        n_other      moves other than d before the first stay (whole trial when it never stops)
        resumed      a move after the first stay
        step_acc     fraction of steps whose action is the correct one; seq_ok: all of them
        outcome      index into SEEK_OUTCOMES; correct: outcome "right" (absent goal: never stopped)
    """
    acts, room = res["actions"], world.room
    stay = stay_action(world.dim)
    T, n = acts.shape
    is_stay = acts == stay
    stopped = is_stay.any(axis=0)
    first = np.where(stopped, is_stay.argmax(axis=0), -1)
    upto = np.arange(T)[:, None] < np.where(stopped, first, T)[None, :]
    n_other = np.sum(upto & (acts != batch.dir_idx[None]) & ~is_stay, axis=0)
    resumed = np.any(~is_stay & (np.arange(T)[:, None] > first[None, :]), axis=0) & stopped
    rows = np.arange(n)
    stop_flat = np.where(stopped, res["path_flat"][np.maximum(first, 0), rows], -1)
    dest_flat = room.grid.flatten(batch.queries.dest)
    at_target = stopped & batch.present & (stop_flat == dest_flat)
    inside = room.route_index(room.grid.unflatten(np.maximum(stop_flat, 0))) >= 0
    outcome = np.full(n, SEEK_OUTCOMES.index("not_found"))
    outcome[stopped & ~at_target & inside] = SEEK_OUTCOMES.index("false_in_env")
    outcome[stopped & ~at_target & ~inside] = SEEK_OUTCOMES.index("false_out_env")
    outcome[at_target & (first != batch.queries.k)] = SEEK_OUTCOMES.index("target_wrong_count")
    outcome[at_target & (first == batch.queries.k)] = SEEK_OUTCOMES.index("right")
    correct = np.where(batch.present, outcome == SEEK_OUTCOMES.index("right"), ~stopped)
    step_ok = acts == batch.targets
    return {"answer": first, "stop_flat": stop_flat, "n_other": n_other, "resumed": resumed,
            "step_acc": step_ok.mean(axis=0), "seq_ok": step_ok.all(axis=0), "outcome": outcome,
            "correct": correct}


def summarize(world: World, batch: SeekBatch, m: dict, q_noise: float | None = None) -> dict:
    """Present goals overall and by k, absent goals overall."""
    k, pres = batch.queries.k, batch.present

    def row(sel):
        if not sel.any():
            return None
        r = {"n": int(sel.sum()), "acc": float(m["correct"][sel].mean()),
             "step_acc": float(m["step_acc"][sel].mean()), "seq_ok": float(m["seq_ok"][sel].mean()),
             "frac_other_moves": float(np.mean(m["n_other"][sel] > 0)),
             "frac_resumed": float(m["resumed"][sel].mean())}
        r.update({o: float(np.mean(m["outcome"][sel] == i)) for i, o in enumerate(SEEK_OUTCOMES)})
        stopped = sel & (m["answer"] >= 0)
        err = m["answer"][stopped] - k[stopped]
        r["count_err_hist"] = {int(v): int(c) for v, c in zip(*np.unique(err, return_counts=True))}
        return r

    by_k = []
    for kk in np.unique(k[pres]):
        r = {"k": int(kk), **row(pres & (k == kk))}
        if q_noise is not None:
            r["pred_right"] = p_first_hit_at_k(int(kk), q_noise, world.dim)
        by_k.append(r)
    return {"overall": row(np.ones(len(k), dtype=bool)), "present": row(pres), "absent": row(~pres), "by_k": by_k}


# --- training ------------------------------------------------------------------------------------

def make_model(world: World) -> PFCRNN:
    conf = world.conf
    torch.manual_seed(int(world.streams["torch"].generate_state(1)[0]))
    return PFCRNN(conf.pfc, n_cue(conf), world.n_ca1, world.n_actions, 0, n_goal=conf.task.n_items)


def train_batch(world: World, rng: np.random.Generator, pool: np.ndarray | None) -> SeekBatch:
    conf = world.conf
    n_absent = conf.train.n_per_k if conf.seek.absent else 0
    return make_batch(world, conf.train_k, conf.train.n_per_k, rng, pool, n_absent=n_absent)


@torch.no_grad()
def quick_eval(model, world: World, batch: SeekBatch) -> dict:
    """Teacher-forced and closed-loop performance on a batch (exact path integration)."""
    conf = world.conf
    out = {}
    for mode in ("teacher", "closed"):
        res = rollout(model, world, batch, mode, detach_content=conf.seek.content_detach,
                      content_to_lec=conf.seek.content_to_lec)
        m = trial_metrics(world, batch, res)
        out[mode] = {"step_acc": float(m["step_acc"].mean()), "seq_ok": float(m["seq_ok"].mean())}
        if mode == "teacher":
            out[mode]["loss"] = {k: float(v) for k, v in losses(res, batch, conf.seek.content_weight).items()}
        else:
            out[mode].update(acc=float(m["correct"].mean()),
                             acc_present=float(m["correct"][batch.present].mean()),
                             acc_absent=float(m["correct"][~batch.present].mean()) if (~batch.present).any() else None)
    return out


def train(world: World, run_dir: Path, log=print) -> PFCRNN:
    """Supervised training with teacher forcing (as t1_rnn.train). Resumes from run_dir/checkpoint.pt if it
    exists. Writes train_log.jsonl (one line per evaluation) and checkpoint.pt."""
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
    keys = ("velocity", "content", "step_acc", "seq_ok")
    run = dict.fromkeys(keys, 0.0) | {"n": 0}
    t0 = time.time()
    for step in range(start, tp.n_steps):
        batch = train_batch(world, rng, pool)
        res = rollout(model, world, batch, "teacher", detach_content=conf.seek.content_detach,
                      content_to_lec=conf.seek.content_to_lec)
        ls = losses(res, batch, conf.seek.content_weight)
        opt.zero_grad()
        ls["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tp.grad_clip)
        opt.step()
        m = trial_metrics(world, batch, res)
        run["velocity"] += ls["velocity"].item()
        run["content"] += ls["content"].item()
        run["step_acc"] += float(m["step_acc"].mean())
        run["seq_ok"] += float(m["seq_ok"].mean())
        run["n"] += 1
        done = step + 1
        if done % tp.eval_every == 0 or done == tp.n_steps:
            nn_ = max(run.pop("n"), 1)
            entry = {"step": done, "time": time.time() - t0, "train": {k: v / nn_ for k, v in run.items()},
                     "val": quick_eval(model, world, val)}
            entries.append(entry)
            with log_path.open("a") as f:
                f.write(json.dumps(entry) + "\n")
            vc = entry["val"]["closed"]
            log(f"step {done:6d}  loss v {entry['train']['velocity']:.4f} c {entry['train']['content']:.4f}  "
                f"train seq {entry['train']['seq_ok']:.3f}  val teacher seq {entry['val']['teacher']['seq_ok']:.3f}  "
                f"val closed {vc['acc']:.3f} (present {vc['acc_present']:.3f}, absent "
                f"{'-' if vc['acc_absent'] is None else format(vc['acc_absent'], '.3f')})  {entry['time']:.0f} s")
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
    noise_seeds = world.rng("noise").integers(0, 2**63 - 1, size=len(conf.eval.velocity_q))
    conds = [("teacher", {"mode": "teacher"}), ("closed", {"mode": "closed"}),
             ("cut_readback", {"mode": "closed", "cut_readback": True}),
             ("cut_content", {"mode": "closed", "cut_content": True}),
             ("cut_velocity", {"mode": "closed", "cut_velocity": True})]
    conds += [(f"q={q:g}", {"mode": "closed", "noise": NoiseModel("velocity", q), "rng": np.random.default_rng(s)})
              for q, s in zip(conf.eval.velocity_q, noise_seeds)]
    q = test.queries
    arrays = {"test/k": q.k, "test/present": test.present, "test/start": q.start, "test/direction": q.direction,
              "test/goal_item": test.goal_item}
    summary = {"n_test": len(test), "n_present": int(test.present.sum()), "n_absent": int((~test.present).sum()),
               "horizon": conf.horizon, "conditions": []}
    for name, kw in conds:
        res = rollout(policy, world, test, record=True, detach_content=conf.seek.content_detach,
                      content_to_lec=conf.seek.content_to_lec, **kw)
        m = trial_metrics(world, test, res)
        qn = kw["noise"].level if "noise" in kw else None
        summary["conditions"].append({"name": name, "q": qn, **summarize(world, test, m, qn)})
        for key in ("correct", "answer", "outcome", "seq_ok"):
            arrays[f"{name}/{key}"] = m[key]
        if name in ("teacher", "closed"):
            arrays[f"{name}/e_mse"] = res["e_mse"].astype(np.float32)
            arrays[f"{name}/content_err"] = res["content_err"].astype(np.float32)
        if name == "closed":
            arrays["closed/actions"] = res["actions"].astype(np.int8)
            arrays["closed/path_flat"] = res["path_flat"]
    t = arrays["teacher/e_mse"]
    summary["teacher_e_mse"] = e_mse_at_target(t, test)
    return summary, arrays


def e_mse_at_target(e_mse: np.ndarray, batch: SeekBatch) -> dict:
    """Quantiles (0, 0.5, 1) of ||e||^2 / Ns along teacher-forced walks of present goals: at the target (step
    k) and at the positions passed before it (steps 1..k - 1)."""
    k, pres = batch.queries.k, batch.present
    cols = np.flatnonzero(pres)
    at = e_mse[k[cols], cols]
    before = np.concatenate([e_mse[1:k[j], j] for j in cols]) if cols.size else np.array([])
    qs = lambda x: [float(v) for v in np.quantile(x, [0, 0.5, 1])] if x.size else None
    return {"target": qs(at), "before_target": qs(before)}
