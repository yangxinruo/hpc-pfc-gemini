"""v3-M2: does the gradient of an answer loss, sent back through HPC, point at the right command and cue?
(docs/PLAN.md "v3.x 探索线", milestone v3-M2; model spec v3.3 section 8; the method is M2d's, tasks.grad_diag.)

No PFC is trained here, so there is no trained answer head. What is measured is the HPC segment of the gradient,
with a fixed reader in the place of PFC's answer head (variant "scripted reader", the user's choice 2026-11-14):

    reader     the scripted controller's READ made differentiable: logits beta_y * E_j . x_rec over the item classes,
               and beta_y * a_0 on the class "nothing" (the controller answers the item nearest to x_rec, or "nothing"
               where a_0 > 0.5)
    events     the steps on which the scripted controller answers on its own run: every report of a replay rule
               (A1, A5), the first answer of a single-answer rule. An answer given at step s is read from the state
               after step s - 1. The events and their targets (the episode's correct answers) are fixed once
    loss       L = sum over the episode's events of the reader's cross-entropy (nats)

A trajectory is the list of commands and cues of one episode's query phase from t_act on, executed open loop (no
controller in the loop: later commands do not react). For a step s and an alternative k of the executed choice cur
(another of the 6 commands; or another item of the route as the cue):

    Delta_k = L(k at step s, the later commands and cues as they are) - L        the true change (a rerun)
    d_k     = dL/dc_k - dL/dc_cur                                               the change predicted by one backward
                                                                                pass, to first order (c: the one-hot)

Both are "open" in M2d's sense (M2d's closed mode needs PFC's own later choices). tasks.grad_diag.agreement compares
d with Delta on the rows (episode, step) where some alternative changes the loss by more than tau:

    pick    the choice d recommends (the alternative with the most negative d, or the executed one if every d >= 0) is
            within tau of the best option
    sign    alternatives with |Delta| > tau whose d has the sign of Delta (d = 0 counts as wrong)

Trajectories of one batch of episodes:
    own         the scripted controller's own run (every label executed). Here "keep" is right on every row, so a
                gradient that is exactly 0 scores pick = 1; sign and the two trajectories below do not have that flaw
    wrong_cmd   own with the command of one random step q* replaced by a different one (a jump then cues a random
                landmark of the route); the later commands are the own run's (no recovery). Judged at q*: does d
                recommend the controller's command again?
    wrong_cue   own with the cue of one random jump replaced by another item of the route. Judged at q*.

The controller's walk comes in two variants (ControllerParams.align): "jump" is the task's (a landmark read while
walking is cued and jumped onto, so the state an answer is read from follows a jump), "none" reads and answers from
where the landmark is first read (no aligning jump), so the answer depends on every move since the last jump.
After a turn the "none" walker runs 2 - 3 cells beside the route and reads nothing for up to 7 steps in a row, so its
lost_after is none_lost_after (12) instead of the task's 6. An episode in which the controller's answers are not the
correct ones in order (a walk given up: the jump back repeats a report) is not valid and is left out.

d below d_floor in absolute value is taken as exactly 0 ("the gradient says nothing"): rounding leaves 1e-10 .. 1e-36
where the derivative is 0 (a saturated softmax; the cosine of the position match at its maximum, on a landmark),
and a d that is not rounding is above 1e-6 (measured: nothing lies between), so the floor is 1e-8.

Backward-only soft beta (model spec v3.3 sections 8 and 12): the forward pass is unchanged; the backward pass uses the
derivative of the same softmax at another gain, for the query by content (beta_x: the jump) and / or the query by
position (beta_h). It lives in this module's own step (query_step), which is checked against model.step.step(); the
model has no such field.

The diagnostic runs on a memory cut down to the cells in use (compact): the unused cells have weight exactly 0 in
every query, so the readouts are the same to rounding, and a step costs a fraction of the full N_a = 512.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.model.ca1_slots import SlotMemory
from hpcpfc_lab.model.config import PRESETS, ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, N_MOVES, STAY
from hpcpfc_lab.model.step import State, step
from hpcpfc_lab.tasks.grad_diag import agreement, edge
from hpcpfc_lab.tasks.route import REPLAY_RULES, RULES, RouteBatch, RouteParams, make_route_batch, none_index
from hpcpfc_lab.tasks.route_oracle import ALIGNS, ControllerParams, RouteOracle, RouteOraclePFC
from hpcpfc_lab.tasks.seq import make_rng

KINDS = ("cmd", "cue")
TRAJECTORIES = ("own", "wrong_cmd", "wrong_cue")
RNG_KEY = 620                      # spawn key of this diagnostic's random streams


# ---- parameters -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Probe:
    """Episodes of one (rule, L)."""

    rule: str
    L: int

    @property
    def name(self) -> str:
        return f"{self.rule}_L{self.L}"


@dataclass(frozen=True)
class GradParams:
    """probes: the (rule, L) batches; B0 has no command before its answer and is not a probe.
    aligns: the controller's walk variants (ControllerParams.align). batch, delay, region, items: the episodes
    (RouteParams names). reader_beta: beta_y of the scripted reader. tau: |Delta| (nats) above which an alternative
    counts as changing the loss. d_floor: |d| below it is taken as 0. none_lost_after: lost_after of the controller
    with align "none". betas_x, betas_h: backward gains of the query by content and by position; None is the exact
    derivative (the forward gain). Every pair of the two tuples is run. pass_line: the criteria's line on pick, sign
    and fix (M2d's 0.8)."""

    probes: tuple = (Probe("A1", 2), Probe("A1", 4), Probe("A1", 8), Probe("A2", 2), Probe("A2", 4), Probe("A2", 8),
                     Probe("A3", 2), Probe("A3", 4), Probe("A3", 8), Probe("A5", 2), Probe("A5", 4), Probe("A5", 8),
                     Probe("B2", 2), Probe("B2", 4), Probe("B2", 8))
    aligns: tuple = ALIGNS
    batch: int = 64
    delay: int = 0
    region: str = "train"
    items: str = "train"
    reader_beta: float = 10.0
    tau: float = 0.01
    d_floor: float = 1e-8
    none_lost_after: int = 12
    betas_x: tuple = (None, 16.0, 8.0, 4.0, 2.0)
    betas_h: tuple = (None, 8.0, 4.0)
    pass_line: float = 0.8

    def __post_init__(self):
        for p in self.probes:
            if p.rule not in RULES or p.rule == "B0":
                raise ValueError(f"probe rule {p.rule!r}: expected one of {RULES} other than B0 (it has no command)")
        for a in self.aligns:
            if a not in ALIGNS:
                raise ValueError(f"unknown align {a!r}; expected one of {ALIGNS}")

    @classmethod
    def from_dict(cls, d: dict) -> GradParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "probes" in kw:
            kw["probes"] = tuple(Probe(p["rule"], int(p["L"])) for p in kw["probes"])
        if "aligns" in kw:
            kw["aligns"] = tuple(kw["aligns"])
        for k in ("betas_x", "betas_h"):
            if k in kw:
                kw[k] = tuple(None if b is None else float(b) for b in kw[k])
        return cls(**kw)

    @property
    def variants(self) -> list[tuple]:
        """(beta_x_bwd, beta_h_bwd) of every backward variant; (None, None), the exact gradient, comes first."""
        out = [(bx, bh) for bh in self.betas_h for bx in self.betas_x]
        out.sort(key=lambda v: (v[0] is not None) + (v[1] is not None))
        return out


def variant_key(bwd: tuple) -> str:
    """Name of a backward variant, e.g. 'exact', 'bx4', 'bh8', 'bx4_bh8'."""
    bx, bh = bwd
    parts = ([] if bx is None else [f"bx{bx:g}"]) + ([] if bh is None else [f"bh{bh:g}"])
    return "_".join(parts) if parts else "exact"


# ---- states ---------------------------------------------------------------------------------------------------------

_MEM_TENSORS = ("K_val", "K_idx", "K_x", "V_g", "used", "V_in", "V_out")
_STATE_TENSORS = ("g", "h", "x_perc", "x_rec", "r", "n", "blank", "v_in", "v_out", "new_cell")


def _map_mem(mem: SlotMemory, f) -> SlotMemory:
    return mem._replace(**{k: (None if getattr(mem, k) is None else f(getattr(mem, k))) for k in _MEM_TENSORS})


def _map_state(st: State, f) -> State:
    return dataclasses.replace(st, mem=_map_mem(st.mem, f), z=None,
                               **{k: (None if getattr(st, k) is None else f(getattr(st, k))) for k in _STATE_TENSORS})


def compact(st: State) -> State:
    """st with its memory cut down to the first n cells, n the largest number of cells in use over the batch
    (allocation is sequential, so every cell in use is among them). The cells left out are unused: their weight is
    exactly 0 in every query."""
    n = max(1, int(st.mem.n_used.max()))
    if bool(st.mem.used[:, n:].any()):
        raise RuntimeError("cells in use beyond the first n_used: the memory is not sequentially allocated")
    return dataclasses.replace(st, mem=_map_mem(st.mem, lambda a: a[:, :n]))


def detach(st: State) -> State:
    return _map_state(st, lambda a: a.detach())


def tile(st: State, k: int) -> State:
    """Every episode of st repeated k times in a row (episode b becomes rows b k .. b k + k - 1)."""
    return _map_state(st, lambda a: a.repeat_interleave(k, dim=0))


def take(st: State, idx: torch.Tensor) -> State:
    """The episodes idx (a long tensor) of st."""
    return _map_state(st, lambda a: a[idx])


# ---- one PFC-driven step --------------------------------------------------------------------------------------------

def _attend(mem: SlotMemory, h, x, gains: tuple, query: str, beta_bwd: float | None) -> torch.Tensor:
    """mem.attend(...); with beta_bwd, the same value in the forward pass and the derivative of the same softmax at
    gain beta_bwd (same scores, same null score) in the backward pass."""
    a = mem.attend(h, x, gains=gains, query=query)
    if beta_bwd is None:
        return a
    which = "beta_x" if query == "content" else "beta_h"
    soft = mem._replace(prm=dataclasses.replace(mem.prm, **{which: float(beta_bwd)})).attend(h, x, gains=gains,
                                                                                             query=query)
    return a.detach() + (soft - soft.detach())      # exactly a in the forward pass


def advance(model, mem: SlotMemory, g: torch.Tensor, h: torch.Tensor, cmd: torch.Tensor, cue: torch.Tensor,
            E_ep: torch.Tensor | None, bwd: tuple = (None, None)):
    """MEC, CA3 and the query by position of a step driven by the command cmd (B, N_COMMANDS) and the cue
    cue (B, V + 3), given as (leaf) vectors; nothing is observed, nothing moves for real, nothing is written.
    Returns the new g, h, the activity a of the query by position and x_cue. bwd = (beta_x_bwd, beta_h_bwd)."""
    cfg, mec = model.cfg, model.mec
    x_cue = model.cortex.cue(cue, E_ep)
    g_move = mec.move(g, cmd[:, :N_MOVES])
    a_jump = _attend(mem, h, x_cue, (cfg.slot_jump_gain_h, 1.0), "content", bwd[0])
    g_jump = mec.jump(mem.read_g(a_jump) + a_jump[:, :1] * g)
    g_new = g_move + cmd[:, JUMP:JUMP + 1] * g_jump
    h_new = model.ca3.address(g_new)
    a = _attend(mem, h_new, None, (1.0, 0.0), "position", bwd[1])
    return g_new, h_new, a, x_cue


def query_step(model, st: State, cmd: torch.Tensor, cue: torch.Tensor, E_ep: torch.Tensor | None = None,
               bwd: tuple = (None, None)) -> State:
    """model.step.step for a step of the query phase from t_act on (PFC drives MEC; no observation, no real move, no
    write, no lesion), with the executed command and cue given as vectors instead of PFC's logits. For one-hot
    vectors the new state equals step()'s bit for bit (tests)."""
    cfg = model.cfg
    if cfg.memory != "slots" or cfg.heading != "landmark" or cfg.lesion != "none":
        raise ValueError("query_step needs memory 'slots', heading 'landmark' and no lesion (model spec v3.3)")
    g, h, a, x_cue = advance(model, st.mem, st.g, st.h, cmd, cue, E_ep, bwd)
    v_in, v_out = st.mem.read_heading(a)
    return State(g=g, h=h, x_perc=torch.zeros_like(st.x_perc), x_rec=st.mem.read_x(a), r=model.exit1(h),
                 n=st.mem.mismatch(a, x_cue), W_sh=None, W_hs=None, z=None, mem=st.mem, blank=a[:, 0], v_in=v_in,
                 v_out=v_out, new_cell=torch.full_like(st.new_cell, -1))


def onehots(idx: np.ndarray, n: int, dtype, device=None) -> torch.Tensor:
    """One-hot vectors (..., n) of an index array."""
    return nn.functional.one_hot(torch.as_tensor(idx, dtype=torch.long, device=device), n).to(dtype)


def rollout(model, st: State, cmd: torch.Tensor, cue: torch.Tensor, E_ep: torch.Tensor | None,
            bwd: tuple = (None, None)) -> tuple[torch.Tensor, torch.Tensor]:
    """Open loop from st: the commands cmd (S, B, N_COMMANDS) and cues cue (S, B, V + 3) one after the other.
    Returns what the reader reads after each step: x_rec (S, B, N_s) and a_0 (S, B)."""
    mem, g, h = st.mem, st.g, st.h
    xs, blanks = [], []
    for s in range(cmd.shape[0]):
        g, h, a, _ = advance(model, mem, g, h, cmd[s], cue[s], E_ep, bwd)
        xs.append(mem.read_x(a))
        blanks.append(a[:, 0])
    return torch.stack(xs), torch.stack(blanks)


# ---- the scripted reader and its loss -------------------------------------------------------------------------------

def reader_logits(model, x_rec: torch.Tensor, blank: torch.Tensor, E_ep: torch.Tensor | None, beta: float,
                  none: int) -> torch.Tensor:
    """Answer logits (..., V + 3) of the scripted reader from x_rec (..., N_s) and a_0 (...): beta * E_j . x_rec on
    the item classes and beta * a_0 on the class `none`."""
    lead = x_rec.shape[:-1]
    flat = x_rec.reshape(-1, x_rec.shape[-1])
    if E_ep is None:
        ov = model.cortex.overlaps(flat)
    else:       # x_rec may carry a leading step axis over the batch of E_ep
        reps = flat.shape[0] // E_ep.shape[0]
        ov = torch.einsum("sbn,bvn->sbv", flat.reshape(reps, E_ep.shape[0], -1), E_ep).reshape(flat.shape[0], -1)
    ov = ov.reshape(*lead, -1)
    is_none = torch.zeros(ov.shape[-1], dtype=torch.bool, device=ov.device)
    is_none[none] = True
    return beta * torch.where(is_none, blank.unsqueeze(-1), ov)


def event_ce(model, x_rec: torch.Tensor, blank: torch.Tensor, E_ep: torch.Tensor | None, mask: torch.Tensor,
             target: torch.Tensor, beta: float, none: int) -> torch.Tensor:
    """(S, B) cross-entropy of the reader on the states (x_rec (S, B, N_s), a_0 (S, B)) that are events (mask (S, B)),
    against target (S, B); 0 elsewhere."""
    y = reader_logits(model, x_rec, blank, E_ep, beta, none)
    ce = -torch.log_softmax(y, dim=-1).gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return torch.where(mask, ce, torch.zeros_like(ce))


# ---- the controller's own run ---------------------------------------------------------------------------------------

@dataclass
class Base:
    """The scripted controller's own run of one batch, from t_act on. State index s is the state after s PFC-driven
    steps (s = 0: before the first); step s takes state s to state s + 1, and an answer given at step s is read from
    state s. Q steps are kept: up to the last event of the batch."""

    batch: RouteBatch
    align: str
    st0: State                 # state 0, compact and detached
    E_ep: torch.Tensor | None  # (B, V + 3, N_s) per-episode embedding
    cmd: np.ndarray            # (Q, B) executed command (= the controller's label)
    cue: np.ndarray            # (Q, B) executed cue
    ev_mask: np.ndarray        # (Q + 1, B) bool: state s is read by an answer that counts
    ev_target: np.ndarray      # (Q + 1, B) its correct answer, -1 elsewhere
    last_event: np.ndarray     # (B,) state index of the episode's last event (0 if it has none)
    valid: np.ndarray          # (B,) the controller's answers are the episode's correct answers, in order
    n_jumps: np.ndarray        # (B,) jumps the controller made up to its last answer
    n_lost: np.ndarray         # (B,) walks it gave up
    n_reader_right: np.ndarray  # (B,) events at which the reader's argmax is the target
    n_events: np.ndarray       # (B,)

    @property
    def Q(self) -> int:
        return self.cmd.shape[0]

    @property
    def B(self) -> int:
        return self.cmd.shape[1]

    @property
    def active(self) -> np.ndarray:
        """(Q, B) step s can still change an event of its episode (a valid episode, and an event after state s)."""
        return (np.arange(self.Q)[:, None] < self.last_event[None, :]) & self.valid[None, :]


def probe_batch(model, rp: RouteParams, gp: GradParams, probe: Probe, rng: np.random.Generator) -> RouteBatch:
    E = model.cortex.E.cpu().numpy() if gp.items in rp.resample_sets else None
    return make_route_batch(probe.rule, probe.L, gp.delay, gp.batch, rng, model.cfg.n_items, rp, gp.region, gp.items,
                            E)


@torch.no_grad()
def own_run(model, batch: RouteBatch, cp: ControllerParams, gp: GradParams) -> Base:
    """Run the batch through step() with the scripted controller in PFC's place and record its query phase."""
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    oracle = RouteOracle(batch, model, cp)
    pfc = RouteOraclePFC(model, oracle)
    T_q, B = batch.T - batch.t_act, batch.B
    cmd, cue = np.zeros((T_q, B), dtype=np.int64), np.zeros((T_q, B), dtype=np.int64)
    answer = np.full((T_q, B), -1)
    st = model.init_state(batch.start)
    st0 = None
    for t in range(batch.T):
        if t == batch.t_act:
            st0 = st
        st, out = step(model, pfc, st, batch.step_input(t, dt, dev))
        pfc.observe(t, out)
        if t >= batch.t_act:
            s = t - batch.t_act
            cmd[s], cue[s] = out.cmd.argmax(dim=-1).cpu().numpy(), out.cue.argmax(dim=-1).cpu().numpy()
            answer[s] = pfc.last.answer
    given = answer >= 0
    if batch.rule not in REPLAY_RULES:          # a single answer: the first one counts (the controller then holds it)
        first = given.argmax(axis=0)
        given = given & (np.arange(T_q)[:, None] == first[None, :])
    ev_mask = np.zeros((T_q + 1, B), dtype=bool)
    ev_target = np.full((T_q + 1, B), -1)
    valid = np.zeros(B, dtype=bool)
    for b in range(B):
        steps = np.flatnonzero(given[:, b])
        target = batch.answers[b, :batch.n_ans[b]]
        valid[b] = len(steps) == len(target) and bool((answer[steps, b] == target).all())
        if valid[b]:
            ev_mask[steps, b] = True
            ev_target[steps, b] = target
    last_event = np.where(ev_mask.any(axis=0), T_q - np.argmax(ev_mask[::-1], axis=0), 0)
    Q = max(1, int(last_event.max()))
    before_last = np.arange(T_q)[:, None] < np.maximum(last_event, 1)[None, :]
    base = Base(batch=batch, align=cp.align, st0=detach(compact(st0)), E_ep=batch.E_tensor(dt, dev), cmd=cmd[:Q],
                cue=cue[:Q], ev_mask=ev_mask[:Q + 1], ev_target=ev_target[:Q + 1], last_event=last_event, valid=valid,
                n_jumps=((cmd == JUMP) & before_last).sum(axis=0), n_lost=oracle.n_lost.copy(),
                n_reader_right=np.zeros(B, dtype=np.int64), n_events=ev_mask.sum(axis=0))
    x_rec, blank, mask, target = _read_states(model, base, base.cmd, base.cue)
    y = reader_logits(model, x_rec, blank, base.E_ep, gp.reader_beta, none_index(batch.n_items))
    base.n_reader_right = ((y.argmax(dim=-1) == target) & mask).sum(dim=0).cpu().numpy()
    return base


def _read_states(model, base: Base, cmd: np.ndarray, cue: np.ndarray):
    """What the reader reads in states 0 .. Q of the trajectory (cmd, cue), with the event mask and targets as
    tensors (all (Q + 1, B) on the first two axes)."""
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    n_vocab = model.cortex.n_vocab
    xs, blanks = rollout(model, base.st0, onehots(cmd, N_COMMANDS, dt, dev), onehots(cue, n_vocab, dt, dev), base.E_ep)
    x_rec = torch.cat([base.st0.x_rec.unsqueeze(0), xs])
    blank = torch.cat([base.st0.blank.unsqueeze(0), blanks])
    return x_rec, blank, torch.as_tensor(base.ev_mask, device=dev), torch.as_tensor(base.ev_target, device=dev)


# ---- trajectories ---------------------------------------------------------------------------------------------------

@dataclass
class Trajectory:
    """Commands and cues (Q, B) executed open loop from the base's state 0. q_star (B,): the step that was replaced
    (-1: none); label_cmd / label_cue: what the controller's own run executed at every step."""

    name: str
    cmd: np.ndarray
    cue: np.ndarray
    q_star: np.ndarray
    label_cmd: np.ndarray
    label_cue: np.ndarray


def make_trajectory(base: Base, name: str, rng: np.random.Generator | None = None) -> Trajectory:
    """own: the controller's run. wrong_cmd: one step q* per episode, uniform among the steps before its last event,
    executes a command drawn uniformly among the 5 others; a jump put in cues a uniformly drawn landmark of the route.
    wrong_cue: one jump per episode, uniform among its jumps before the last event, cues a different landmark of the
    route, drawn uniformly. Episodes that are not valid (or have no such step) keep their own run (q_star -1)."""
    cmd, cue = base.cmd.copy(), base.cue.copy()
    q_star = np.full(base.B, -1)
    if name not in TRAJECTORIES:
        raise ValueError(f"unknown trajectory {name!r}; expected one of {TRAJECTORIES}")
    if name != "own":
        tokens = base.batch.tokens
        for b in np.flatnonzero(base.valid):
            steps = np.arange(min(base.last_event[b], base.Q))
            if name == "wrong_cue":
                steps = steps[cmd[steps, b] == JUMP]
            if len(steps) == 0:
                continue
            q = int(steps[rng.integers(len(steps))])
            q_star[b] = q
            if name == "wrong_cmd":
                others = [c for c in range(N_COMMANDS) if c != cmd[q, b]]
                cmd[q, b] = others[rng.integers(len(others))]
                if cmd[q, b] == JUMP:
                    cue[q, b] = tokens[b, rng.integers(tokens.shape[1])]
            else:
                others = tokens[b][tokens[b] != cue[q, b]]
                cue[q, b] = others[rng.integers(len(others))]
    return Trajectory(name=name, cmd=cmd, cue=cue, q_star=q_star, label_cmd=base.cmd, label_cue=base.cue)


def alternatives(base: Base, kind: str) -> np.ndarray:
    """(B, K): every command, or every landmark of the episode's route (BEGIN .. END) as the cue."""
    if kind == "cmd":
        return np.broadcast_to(np.arange(N_COMMANDS), (base.B, N_COMMANDS)).copy()
    return base.batch.tokens.copy()


# ---- the true change Delta ------------------------------------------------------------------------------------------

@torch.no_grad()
def trajectory_ce(model, base: Base, traj: Trajectory, gp: GradParams) -> np.ndarray:
    """(Q + 1, B) the reader's cross-entropy at the events of the trajectory (0 on states that are not events)."""
    x_rec, blank, mask, target = _read_states(model, base, traj.cmd, traj.cue)
    return event_ce(model, x_rec, blank, base.E_ep, mask, target, gp.reader_beta,
                    none_index(base.batch.n_items)).cpu().numpy()


@torch.no_grad()
def true_changes(model, base: Base, traj: Trajectory, kind: str, gp: GradParams) -> np.ndarray:
    """Delta (Q, B, K): the loss with alternative k executed at step s (the rest of the trajectory as it is) minus
    the trajectory's loss. Only episodes with an event after state s are rerun (the others are exactly 0); for cues,
    only where the executed command is a jump (elsewhere the cue reaches nothing the reader reads)."""
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    n_vocab, none = model.cortex.n_vocab, none_index(base.batch.n_items)
    Q, B = base.Q, base.B
    alts = alternatives(base, kind)
    K = alts.shape[1]
    out = np.zeros((Q, B, K))
    cmd_oh, cue_oh = onehots(traj.cmd, N_COMMANDS, dt, dev), onehots(traj.cue, n_vocab, dt, dev)
    # the trajectory's own states and losses
    mem, g, h = base.st0.mem, base.st0.g, base.st0.h
    gs, hs = [g], [h]
    for s in range(Q):
        g, h, _, _ = advance(model, mem, g, h, cmd_oh[s], cue_oh[s], base.E_ep)
        gs.append(g)
        hs.append(h)
    ce0 = trajectory_ce(model, base, traj, gp)
    mask_all = torch.as_tensor(base.ev_mask, device=dev)
    target_all = torch.as_tensor(base.ev_target, device=dev)
    for s0 in range(Q):
        rows = base.active[s0] if kind == "cmd" else base.active[s0] & (traj.cmd[s0] == JUMP)
        idx = np.flatnonzero(rows)
        if len(idx) == 0:
            continue
        end = int(base.last_event[idx].max())                      # no event of these episodes after state `end`
        ti = torch.as_tensor(idx, device=dev)
        rep = lambda a: a[ti].repeat_interleave(K, dim=0)
        mem_k = _map_mem(mem, rep)
        E_k = None if base.E_ep is None else rep(base.E_ep)
        g, h = rep(gs[s0]), rep(hs[s0])
        alt = torch.as_tensor(alts[idx].reshape(-1), device=dev)
        xs, blanks = [], []
        for s in range(s0, end):
            c, u = rep(cmd_oh[s]), rep(cue_oh[s])
            if s == s0:
                if kind == "cmd":
                    c = nn.functional.one_hot(alt, N_COMMANDS).to(dt)
                else:
                    u = nn.functional.one_hot(alt, n_vocab).to(dt)
            g, h, a, _ = advance(model, mem_k, g, h, c, u, E_k)
            xs.append(mem_k.read_x(a))
            blanks.append(a[:, 0])
        ce = event_ce(model, torch.stack(xs), torch.stack(blanks), E_k, rep_steps(mask_all[s0 + 1:end + 1], ti, K),
                      rep_steps(target_all[s0 + 1:end + 1], ti, K), gp.reader_beta, none)
        new = ce.sum(dim=0).reshape(len(idx), K).cpu().numpy()
        out[s0, idx] = new - ce0[s0 + 1:end + 1, idx].sum(axis=0)[:, None]
    return out


def rep_steps(a: torch.Tensor, idx: torch.Tensor, k: int) -> torch.Tensor:
    """a (S, B) -> (S, len(idx) * k): the episodes idx, each repeated k times in a row."""
    return a[:, idx].repeat_interleave(k, dim=1)


# ---- the predicted change d -----------------------------------------------------------------------------------------

def gradients(model, base: Base, traj: Trajectory, gp: GradParams, bwd: tuple = (None, None),
              cmd_value: torch.Tensor | None = None, cue_value: torch.Tensor | None = None) -> tuple[dict, torch.Tensor]:
    """dL/dc of every step's command one-hot (Q, B, N_COMMANDS) and cue one-hot (Q, B, V + 3), for L the sum over
    episodes of their loss (each episode's gradient is its own), and the per-episode losses (B,). The one-hots are
    leaves at the trajectory's values, so later choices are fixed. cmd_value (Q, B, N_COMMANDS), cue_value
    (Q, B, V + 3): vectors to use instead (finite differences along a mix of choices)."""
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    cmd = (onehots(traj.cmd, N_COMMANDS, dt, dev) if cmd_value is None else cmd_value.detach().clone())
    cue = (onehots(traj.cue, model.cortex.n_vocab, dt, dev) if cue_value is None else cue_value.detach().clone())
    cmd.requires_grad_(True)
    cue.requires_grad_(True)
    xs, blanks = rollout(model, base.st0, cmd, cue, base.E_ep, bwd)
    mask = torch.as_tensor(base.ev_mask[1:], device=dev)
    target = torch.as_tensor(base.ev_target[1:], device=dev)
    loss = event_ce(model, xs, blanks, base.E_ep, mask, target, gp.reader_beta,
                    none_index(base.batch.n_items)).sum(dim=0)
    got = torch.autograd.grad(loss.sum(), [cmd, cue], allow_unused=True)
    grads = [torch.zeros_like(t) if g is None else g for g, t in zip(got, (cmd, cue))]
    return {"cmd": grads[0].detach().cpu().numpy(), "cue": grads[1].detach().cpu().numpy()}, loss.detach()


def predicted_changes(grad: np.ndarray, cur: np.ndarray, alts: np.ndarray) -> np.ndarray:
    """d (Q, B, K) = dL/dc[alternative] - dL/dc[executed]."""
    return edge(grad, cur, alts)


# ---- one probe ------------------------------------------------------------------------------------------------------

def next_event_gap(base: Base) -> np.ndarray:
    """(Q, B) steps from step s to the first event it can change: g such that state s + g is the first event after
    state s (0 where there is none)."""
    Q, B = base.Q, base.B
    out = np.zeros((Q, B), dtype=np.int64)
    nxt = np.zeros(B, dtype=np.int64)               # index of the next event state, 0 = none
    for s in range(Q - 1, -1, -1):
        nxt = np.where(base.ev_mask[s + 1], s + 1, nxt)
        out[s] = np.where(nxt > 0, nxt - s, 0)
    return out


def controller_for(cp: ControllerParams, gp: GradParams, align: str) -> ControllerParams:
    """The controller of a walk variant: cp with this align; "none" also gets none_lost_after."""
    if align == "none":
        return dataclasses.replace(cp, align=align, lost_after=gp.none_lost_after)
    return dataclasses.replace(cp, align=align)


def run_probe(model, rp: RouteParams, cp: ControllerParams, gp: GradParams, probe: Probe, align: str, seed: int,
              log=print) -> dict:
    """Everything of one (probe, align): the controller's own run, the three trajectories, Delta for commands and
    cues, and d for every backward variant. Returns the arrays (float32 for Delta and d) and a few counts."""
    rng = make_rng(seed, RNG_KEY, RULES.index(probe.rule), probe.L, ALIGNS.index(align))
    batch = probe_batch(model, rp, gp, probe, rng)
    base = own_run(model, batch, controller_for(cp, gp, align), gp)
    arrays = {"cmd": base.cmd, "cue": base.cue, "ev_mask": base.ev_mask, "ev_target": base.ev_target,
              "last_event": base.last_event, "valid": base.valid, "active": base.active, "gap": next_event_gap(base),
              "n_jumps": base.n_jumps, "n_lost": base.n_lost, "tokens": batch.tokens,
              "alts_cmd": alternatives(base, "cmd"), "alts_cue": alternatives(base, "cue")}
    for name in TRAJECTORIES:
        traj = make_trajectory(base, name, rng)
        arrays[f"{name}/cmd"], arrays[f"{name}/cue"], arrays[f"{name}/q_star"] = traj.cmd, traj.cue, traj.q_star
        arrays[f"{name}/loss"] = trajectory_ce(model, base, traj, gp).sum(axis=0)
        cur = {"cmd": traj.cmd, "cue": traj.cue}
        for kind in KINDS:
            arrays[f"{name}/delta_{kind}"] = true_changes(model, base, traj, kind, gp).astype(np.float32)
        for bwd in gp.variants:
            grads, _ = gradients(model, base, traj, gp, bwd)
            for kind in KINDS:
                arrays[f"{name}/d_{kind}/{variant_key(bwd)}"] = predicted_changes(
                    grads[kind], cur[kind], arrays[f"alts_{kind}"]).astype(np.float32)
    info = {"probe": probe.name, "rule": probe.rule, "L": probe.L, "align": align, "n": base.B, "Q": base.Q,
            "n_valid": int(base.valid.sum()), "n_lost": int(base.n_lost.sum()),
            "jumps_mean": float(base.n_jumps[base.valid].mean()) if base.valid.any() else None,
            "events_mean": float(base.n_events[base.valid].mean()) if base.valid.any() else None,
            "reader_right": float(base.n_reader_right[base.valid].sum() / max(1, base.n_events[base.valid].sum())),
            "own_loss_mean": float(arrays["own/loss"][base.valid].mean()) if base.valid.any() else None}
    log(f"  {probe.name} align={align}: Q {base.Q}, valid {info['n_valid']}/{base.B}, jumps {info['jumps_mean']:.2f}, "
        f"reader right {info['reader_right']:.3f}, own loss {info['own_loss_mean']:.4f}")
    return {"arrays": arrays, "info": info}


# ---- comparing d with Delta -----------------------------------------------------------------------------------------

STEP_KINDS = ("all", "jump", "walk")


def _rows(arrays: dict, traj: str, step_kind: str, at_q_star: bool) -> np.ndarray:
    """(Q, B) bool: the rows of a summary. own: the active steps; a wrong trajectory: its replaced step q*.
    step_kind by the controller's own command at the step: a jump, or a move ("walk")."""
    act, lab = arrays["active"], arrays["cmd"]
    Q = act.shape[0]
    rows = act.copy()
    if at_q_star:
        q = arrays[f"{traj}/q_star"]
        rows = rows & (np.arange(Q)[:, None] == q[None, :])
    if step_kind == "jump":
        rows = rows & (lab == JUMP)
    elif step_kind == "walk":
        rows = rows & (lab < N_MOVES) & (lab != STAY)
    return rows


def _floored(d: np.ndarray, gp: GradParams) -> np.ndarray:
    d = d.astype(np.float64)
    return np.where(np.abs(d) < gp.d_floor, 0.0, d)


def summarize(arrays: dict, gp: GradParams, info: dict) -> list[dict]:
    """agreement() of every backward variant's d with Delta, per trajectory, kind (command / cue) and kind of step.

    own: over the active steps; the label is the executed choice. wrong_cmd (commands) and wrong_cue (cues): at the
    replaced step q*, with the controller's own choice as the label, so `fix` is the fraction of those rows on which
    d recommends the controller's choice again (agreement's oracle_d_off), and `fix_true` the fraction on which the
    controller's choice is truly the best option (oracle_delta_off).
    label_near (wrong trajectories): the controller's choice is within tau of the best option.
    matters: rows where some alternative changes the loss by more than tau, of all rows of the summary.
    label_best (own): rows that matter on which no alternative is better than the executed choice by more than tau.
    ratio: median of d / Delta over the alternatives that count. d_zero: the share of those alternatives whose d is
    0 (below d_floor)."""
    out = []
    cells = [("own", "cmd", sk, False) for sk in STEP_KINDS] + [("own", "cue", "jump", False)]
    cells += [("wrong_cmd", "cmd", sk, True) for sk in STEP_KINDS] + [("wrong_cue", "cue", "jump", True)]
    for traj, kind, step_kind, at_q in cells:
        rows = _rows(arrays, traj, step_kind, at_q).reshape(-1)
        delta = arrays[f"{traj}/delta_{kind}"].astype(np.float64)
        N, K = delta.shape[0] * delta.shape[1], delta.shape[2]
        cur = arrays[f"{traj}/{kind}"].reshape(N)
        label = arrays[kind].reshape(N)
        alts = np.broadcast_to(arrays[f"alts_{kind}"], delta.shape).reshape(N, K)
        delta = delta.reshape(N, K)
        valid = alts != cur[:, None]
        rel = valid & (np.abs(delta) > gp.tau)
        use = rel.any(axis=1) & rows
        best = np.where(valid, delta, np.inf).min(axis=1)
        for bwd in gp.variants:
            key = variant_key(bwd)
            d = _floored(arrays[f"{traj}/d_{kind}/{key}"], gp).reshape(N, K)
            res = agreement(d, delta, cur, alts, gp.tau, rows=rows, oracle=label)
            res["d_zero"] = res.pop("frac_d_zero", None)
            row = {**{k: info[k] for k in ("probe", "rule", "L", "align")}, "trajectory": traj, "kind": kind,
                   "step_kind": step_kind, "variant": key, "n_candidates": int(rows.sum()),
                   "matters": float(use.sum() / rows.sum()) if rows.any() else None, **res}
            if use.any():
                sel = rel & use[:, None]
                with np.errstate(divide="ignore", invalid="ignore"):
                    row["ratio"] = float(np.median(d[sel] / delta[sel]))
                if traj == "own":
                    row["label_best"] = float((best[use] >= -gp.tau).mean())
                else:
                    row["fix"], row["fix_true"] = res.get("oracle_d_off"), res.get("oracle_delta_off")
                    off = use & (cur != label)
                    if off.any():
                        d_lab = np.where(alts == label[:, None], delta, np.inf).min(axis=1)
                        row["label_near"] = float((d_lab[off] <= np.minimum(best[off], 0.0) + gp.tau).mean())
            out.append(row)
    return out


def by_gap(arrays: dict, gp: GradParams, info: dict, max_gap: int = 8) -> list[dict]:
    """Commands on the own trajectory's walking steps, exact gradient, by the steps to the next event: how far back
    from an answer the gradient still says something."""
    out = []
    delta = arrays["own/delta_cmd"].astype(np.float64)
    d = _floored(arrays["own/d_cmd/exact"], gp)
    N, K = delta.shape[0] * delta.shape[1], delta.shape[2]
    cur = arrays["own/cmd"].reshape(N)
    alts = np.broadcast_to(arrays["alts_cmd"], delta.shape).reshape(N, K)
    walk = _rows(arrays, "own", "walk", False)
    for gap in range(1, max_gap + 1):
        rows = (walk & (arrays["gap"] == gap)).reshape(-1)
        if not rows.any():
            continue
        res = agreement(d.reshape(N, K), delta.reshape(N, K), cur, alts, gp.tau, rows=rows)
        out.append({**{k: info[k] for k in ("probe", "rule", "L", "align")}, "gap": gap,
                    "n_candidates": int(rows.sum()), "matters": float(res["n_rows"] / rows.sum()), **res})
    return out


# ---- config ---------------------------------------------------------------------------------------------------------

def load_config(path) -> tuple[ModelConfig, RouteParams, ControllerParams, GradParams, list[int], dict]:
    """The model is a preset of model.config.PRESETS ("preset") plus changes ("model"), as configs/v3/m1.json."""
    raw = load_json(path)
    preset = raw.get("preset", "v3.3")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r} in {path}")
    changes = {k: v for k, v in raw.get("model", {}).items() if not k.startswith("_")}
    cfg = model_config_from_dict({**PRESETS[preset], **changes}, str(path))
    return (cfg, RouteParams.from_dict(raw.get("route", {})), ControllerParams.from_dict(raw.get("controller", {})),
            GradParams.from_dict(raw.get("v3_m2_grad", {})), [int(x) for x in raw["seeds"]], raw)


# ---- checks of the diagnostic itself (no numbers to judge a model by) -----------------------------------------------

@torch.no_grad()
def check_step_equality(model, batch: RouteBatch, cp: ControllerParams) -> dict:
    """query_step against step() on the controller's own run, with the full memory: every tensor of the state after
    every step from t_act on, bit for bit. Then the same commands open loop on the compact memory against those
    states (the unused cells are left out: equal to rounding)."""
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    n_vocab = model.cortex.n_vocab
    pfc = RouteOraclePFC(model, RouteOracle(batch, model, cp))
    E_ep = batch.E_tensor(dt, dev)
    fields = ("g", "h", "x_perc", "x_rec", "r", "n", "blank", "v_in", "v_out", "new_cell")
    st = model.init_state(batch.start)
    identical, worst, n_steps = True, 0.0, 0
    g = h = mem = None
    for t in range(batch.T):
        new, out = step(model, pfc, st, batch.step_input(t, dt, dev))
        pfc.observe(t, out)
        if t >= batch.t_act:
            c = nn.functional.one_hot(out.cmd.argmax(dim=-1), N_COMMANDS).to(dt)
            u = nn.functional.one_hot(out.cue.argmax(dim=-1), n_vocab).to(dt)
            mine = query_step(model, st, c, u, E_ep)
            identical &= all(torch.equal(getattr(new, f), getattr(mine, f)) for f in fields)
            if g is None:
                small = compact(st)
                g, h, mem = small.g, small.h, small.mem
            g, h, a, _ = advance(model, mem, g, h, c, u, E_ep)
            worst = max(worst, float((mem.read_x(a) - new.x_rec).abs().max()), float((a[:, 0] - new.blank).abs().max()),
                        float((g - new.g).abs().max()))
            n_steps += 1
        st = new
    return {"steps": n_steps, "bit_identical": bool(identical), "compact_max_abs_diff": worst}


def check_trajectory(model, base: Base, traj: Trajectory, gp: GradParams, n_fd_steps: int = 6, eps: float = 1e-5,
                     seed: int = 0) -> dict:
    """On one trajectory: (1) the forward pass does not depend on the backward gains; (2) a backward gain equal to
    the forward gain gives the exact gradient; (3) Delta is 0 at the executed choice; (4) d (exact) equals the central
    finite difference of the loss along the edge from the executed choice to each alternative, on n_fd_steps steps
    (fd_abs_err; to be judged against the largest |d|, max_abs_d, which is rounding noise where the gradient is 0)."""
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    n_vocab = model.cortex.n_vocab
    prm = base.st0.mem.prm
    cmd_oh, cue_oh = onehots(traj.cmd, N_COMMANDS, dt, dev), onehots(traj.cue, n_vocab, dt, dev)
    with torch.no_grad():
        x0, b0 = rollout(model, base.st0, cmd_oh, cue_oh, base.E_ep)
        x1, b1 = rollout(model, base.st0, cmd_oh, cue_oh, base.E_ep, bwd=(2.0, 4.0))
    exact, loss = gradients(model, base, traj, gp)
    same, _ = gradients(model, base, traj, gp, bwd=(prm.beta_x, prm.beta_h))
    out = {"forward_invariant": bool(torch.equal(x0, x1) and torch.equal(b0, b1)),
           "bwd_at_forward_gain_max_abs_diff": max(float(np.abs(exact[k] - same[k]).max()) for k in KINDS)}
    rng = np.random.default_rng([seed, RNG_KEY, 99])
    steps = np.flatnonzero(base.active.any(axis=1))
    steps = rng.choice(steps, size=min(n_fd_steps, len(steps)), replace=False) if len(steps) else steps
    rows = np.arange(base.B)
    for kind in KINDS:
        alts = alternatives(base, kind)
        cur = traj.cmd if kind == "cmd" else traj.cue
        with torch.no_grad():
            delta = true_changes(model, base, traj, kind, gp)
        at_cur = np.broadcast_to(alts, delta.shape) == cur[..., None]
        out[f"delta_at_executed_{kind}"] = float(np.abs(delta[at_cur]).max()) if at_cur.any() else 0.0
        d = predicted_changes(exact[kind], cur, alts)
        err = 0.0
        for s0 in steps:
            for j in range(alts.shape[1]):
                fd = []
                for sign in (+1.0, -1.0):
                    val = (cmd_oh if kind == "cmd" else cue_oh).clone()
                    val[s0, rows, cur[s0]] -= sign * eps
                    val[s0, rows, alts[:, j]] += sign * eps
                    kw = {"cmd_value": val} if kind == "cmd" else {"cue_value": val}
                    fd.append(gradients(model, base, traj, gp, **kw)[1])
                num = ((fd[0] - fd[1]) / (2 * eps)).cpu().numpy()
                err = max(err, float(np.abs(num - d[s0, :, j])[base.active[s0]].max()) if base.active[s0].any() else 0.0)
        out[f"fd_abs_err_{kind}"] = err
        out[f"max_abs_d_{kind}"] = float(np.abs(d).max())
    return out


# ---- pooling the summaries ------------------------------------------------------------------------------------------

# how each number of a summary row is averaged over probes: by the rows, the alternatives or the off-label rows it is
# a fraction of (so the pooled value is the fraction over all of them)
_WEIGHT = {"pick": "n_rows", "chance": "n_rows", "label_best": "n_rows", "sign": "n_alts", "d_zero": "n_alts",
           "fix": "n_off_oracle", "fix_true": "n_off_oracle", "label_near": "n_off_oracle"}
POOL_KEYS = ("align", "trajectory", "kind", "step_kind", "variant")


def pool(rows: list[dict], keys: tuple = POOL_KEYS) -> dict:
    """Summary rows of several probes pooled by `keys`: fractions weighted by what they are fractions of, `matters`
    as rows that matter over candidates, `ratio` as the median over probes; plus the counts."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = {}
    for key, rs in groups.items():
        n_cand = sum(r["n_candidates"] for r in rs)
        n_rows = sum(r.get("n_rows", 0) for r in rs)
        res = {"n_candidates": n_cand, "n_rows": n_rows, "n_alts": sum(r.get("n_alts", 0) for r in rs),
               "n_off_oracle": sum(r.get("n_off_oracle", 0) for r in rs),
               "matters": n_rows / n_cand if n_cand else None}
        for name, wname in _WEIGHT.items():
            pairs = [(r[name], r.get(wname, 0)) for r in rs if r.get(name) is not None and r.get(wname, 0) > 0]
            w = sum(x[1] for x in pairs)
            res[name] = sum(v * n for v, n in pairs) / w if w else None
        ratios = [r["ratio"] for r in rs if r.get("ratio") is not None and np.isfinite(r["ratio"])]
        res["ratio"] = float(np.median(ratios)) if ratios else None
        out[key] = res
    return out


def criteria(pooled: dict, gp: GradParams) -> dict:
    """The pass / fail lines on one seed's pooled summaries (exact gradient): M2d's line on sign and pick on the
    controller's own run, and on `fix` at a replaced step. A value that does not exist (no row matters) fails."""
    def ok(key, name):
        v = pooled.get(key, {}).get(name)
        return bool(v is not None and v >= gp.pass_line)

    out = {}
    for align in gp.aligns:
        for step_kind in ("walk", "jump"):
            out[f"{align}: {step_kind} commands, own run, sign >= {gp.pass_line:g}"] = ok(
                (align, "own", "cmd", step_kind, "exact"), "sign")
            out[f"{align}: {step_kind} commands, own run, pick >= {gp.pass_line:g}"] = ok(
                (align, "own", "cmd", step_kind, "exact"), "pick")
            out[f"{align}: {step_kind} commands, wrong step, fix >= {gp.pass_line:g}"] = ok(
                (align, "wrong_cmd", "cmd", step_kind, "exact"), "fix")
        out[f"{align}: cues, own run, sign >= {gp.pass_line:g}"] = ok((align, "own", "cue", "jump", "exact"), "sign")
        out[f"{align}: cues, wrong cue, fix >= {gp.pass_line:g}"] = ok((align, "wrong_cue", "cue", "jump", "exact"),
                                                                     "fix")
    return out
