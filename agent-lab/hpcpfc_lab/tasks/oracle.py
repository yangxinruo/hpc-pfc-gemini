"""Scripted controllers (oracles) for stage A and the fixed HPC-alone driver.

The oracle is a state machine that gives "what to do now" from any state (task spec 1.3, decisions 2026-11-02):
in M2 the forward pass executes PFC's own choices and the oracle labels each step from the true state (DAgger-style),
so after a mistake PFC learns how to recover. It is built from model spec 5's actions only (read, step, cue + jump,
scan by CA1 mismatch) and uses only what PFC could know, apart from the true MEC position (as in DAgger):

    * the rule and k; X from query step 1 on and Y from step 2 on (they are shown at query steps 0 and 1 and PFC
      reads last step's x_perc); the anchors BEGIN and END
    * a frame: the slot of the item PFC last jumped to (the study ends on END, so the first frame is END's slot;
      a jump to an item that is not in the sequence loses the frame). Moves keep the frame: PFC knows its own moves.

Plan. Each episode is a list of visits (anchor slot a, target slot s): A1 visits slots 1 .. L + 1 in BEGIN's frame,
A5 slots L .. 0 in END's frame, A2 slot X + 1 in X's frame, A3 slot k in BEGIN's frame; A4 "compare" visits X
and then Y (each its own frame); A4 "scan" visits X + 1, X + 2, ... in X's frame with Y as the CA1 target.
At each step, for the current visit:

    in frame a and at s          -> visit: read the readouts (below) and go on to the next visit
    in frame a, walk <= jump     -> step towards s (x first, then y), walk = |s - here|_1, jump = 1 + |s - a|
    otherwise, a's item known    -> cue a's item + jump
    otherwise                    -> stay (waiting for X or Y)

Reads come from the model's readouts, never from the task's ground truth: an item is the row of E nearest to x_rec
(what PFC reads through R_r); "compare" records the x-coordinate of the MEC state (an ideal from-MEC readout: whether
exit 1 carries it is the M1 decoding check) and answers by the sign of the torus displacement from X to Y; "scan"
answers "X first" when the mismatch n drops below scan_threshold and "Y first" when x_rec reads END.

Replay rules report each read on the step of the visit (the readouts PFC gets at step t are those of step t - 1);
the others hold their answer from the visit on, to be scored at the last query step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY, move_index
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.tasks.seq import REPLAY_RULES, X_SHOWN_Q, Y_SHOWN_Q, SeqBatch, binary_index, n_answers

A4_STRATEGIES = ("compare", "scan")
WALK = {(1, 0): move_index((1, 0)), (-1, 0): move_index((-1, 0)), (0, 1): move_index((0, 1)), (0, -1): move_index((0, -1))}


def wrap(d: np.ndarray, side: int) -> np.ndarray:
    """Shortest signed displacement on a ring of `side` positions, in [-side / 2, side / 2)."""
    return np.mod(d + side // 2, side) - side // 2


def positions(model, g: torch.Tensor) -> np.ndarray:
    """Torus positions (B, 2) of MEC states g (B, N_g)."""
    return model.mec.grid.unflatten(model.mec.decode(g))


@dataclass
class Labels:
    """The oracle's choice at one query step. cue_used: the cue matters (a jump, or the CA1 target of a scan step)."""

    cmd: np.ndarray        # (B,) command index
    cue: np.ndarray        # (B,) item index
    cue_used: np.ndarray   # (B,) bool
    answer: np.ndarray     # (B,) answer index, -1 none
    answer2: np.ndarray | None = None   # (B,) second answer head (stage B's B1: dy), -1 none; None: no second head
    ctx: np.ndarray | None = None       # (B,) active context target (0=E1, 1=E2, -1 none); None: task supplies env
    w: np.ndarray | None = None         # (B,) write gate label (0=no write, 1=write, -1 none); None: no write gate


class SeqOracle:
    def __init__(self, batch: SeqBatch, model, strategy: str = "compare", scan_threshold: float | None = None):
        """strategy: A4 only. scan_threshold: mismatch n below which a scan step counts as "Y found"
        (default 1 / N_s, half of the typical n = 2 / N_s between two different items of unit norm)."""
        if strategy not in A4_STRATEGIES:
            raise ValueError(f"unknown A4 strategy {strategy!r}; expected one of {A4_STRATEGIES}")
        self.batch, self.model = batch, model
        self.strategy = strategy if batch.rule == "A4" else None
        self.scan_threshold = 1.0 / model.n_s if scan_threshold is None else float(scan_threshold)
        self.END = special_tokens(batch.n_items)["END"]
        B, L = batch.B, batch.L
        self.anchor, self.target, self.avail, self.n_visits = self._plan()
        n_max = self.anchor.shape[1]
        self.v = np.zeros(B, dtype=np.int64)
        self.done = np.zeros(B, dtype=bool)
        self.held = np.full(B, -1)
        self.frame = np.full(B, L + 1)                      # the study ends on END
        self.rec_x = np.zeros((B, 2), dtype=np.int64)       # compare: x of X and of Y
        self.visit_q = np.full((B, n_max), -1)              # query step of each visit
        self.read = np.full((B, n_max), -1)                 # item read at each visit
        self.done_q = np.full(B, -1)                        # query step of the last answer

    # ---- plan --------------------------------------------------------------------------------------------------

    def _plan(self):
        b, B, L = self.batch, self.batch.B, self.batch.L
        rule = b.rule
        X_avail, Y_avail = X_SHOWN_Q + 1, Y_SHOWN_Q + 1
        if rule == "A1":
            target = np.broadcast_to(np.arange(1, L + 2), (B, L + 1))
            anchor = np.zeros_like(target)
            avail = np.zeros_like(target)
        elif rule == "A5":
            target = np.broadcast_to(np.arange(L, -1, -1), (B, L + 1))
            anchor = np.full_like(target, L + 1)
            avail = np.zeros_like(target)
        elif rule == "A2":
            target = (b.x_slot + 1)[:, None]
            anchor = b.x_slot[:, None]
            avail = np.full_like(target, X_avail)
        elif rule == "A3":
            target = b.k[:, None]
            anchor = np.zeros_like(target)
            avail = np.zeros_like(target)
        elif self.strategy == "compare":
            target = np.stack([b.x_slot, b.y_slot], axis=1)
            anchor = target.copy()
            avail = np.broadcast_to(np.array([X_avail, Y_avail]), (B, 2))
        else:   # scan: X + 1 .. END in X's frame
            target = b.x_slot[:, None] + np.arange(1, L + 1)[None, :]
            anchor = np.broadcast_to(b.x_slot[:, None], target.shape)
            avail = np.full_like(target, X_avail)
        n_visits = (L + 2 - (b.x_slot + 1)) if self.strategy == "scan" else np.full(B, target.shape[1])
        return (np.array(anchor, dtype=np.int64), np.array(target, dtype=np.int64), np.array(avail, dtype=np.int64),
                np.asarray(n_visits, dtype=np.int64))

    def _current(self, arr: np.ndarray) -> np.ndarray:
        return arr[np.arange(self.batch.B), np.minimum(self.v, arr.shape[1] - 1)]

    # ---- one query step ---------------------------------------------------------------------------------------

    def label(self, t: int, st) -> Labels | None:
        """The oracle's command, cue and answer for step t, given the state st after step t - 1.
        None outside the query phase. Call once per step (a visit advances the plan)."""
        b = self.batch
        q = t - b.t_query
        if q < 0:
            return None
        B, rows = b.B, np.arange(b.B)
        pos = positions(self.model, st.g)
        item = self.model.cortex.nearest(st.x_rec, getattr(st, "E", None)).cpu().numpy()
        n = st.n.detach().cpu().numpy()
        answer = np.where(self.held >= 0, self.held, -1)

        # visit
        a, s = self._current(self.anchor), self._current(self.target)
        here = (pos == b.slot_position(s)).all(axis=1)
        visit = ~self.done & (self.frame == a) & here
        if visit.any():
            vi = np.flatnonzero(visit)
            self.visit_q[vi, self.v[vi]] = q
            self.read[vi, self.v[vi]] = item[vi]
            if b.rule in REPLAY_RULES:
                answer[vi] = item[vi]
                self._advance(vi, q)
            elif b.rule in ("A2", "A3"):
                self._finish(vi, item[vi], q)
            elif self.strategy == "compare":
                self.rec_x[vi, self.v[vi]] = pos[vi, 0]
                last = vi[self.v[vi] == 1]
                if len(last):
                    x_first = wrap(self.rec_x[last, 1] - self.rec_x[last, 0], b.side) > 0
                    self._finish(last, np.where(x_first, binary_index(b.n_items, 0), binary_index(b.n_items, 1)), q)
                self._advance(vi[self.v[vi] == 0], q)
            else:   # scan
                found = vi[n[vi] < self.scan_threshold]
                self._finish(found, np.full(len(found), binary_index(b.n_items, 0)), q)
                rest = np.setdiff1d(vi, found)
                end = rest[(item[rest] == self.END) | (self.v[rest] + 1 >= self.n_visits[rest])]
                self._finish(end, np.full(len(end), binary_index(b.n_items, 1)), q)
                self._advance(np.setdiff1d(rest, end), q)
            if b.rule not in REPLAY_RULES:
                answer = np.where(self.held >= 0, self.held, -1)

        # command for the (possibly new) current visit
        a, s, av = self._current(self.anchor), self._current(self.target), self._current(self.avail)
        d = wrap(b.slot_position(s) - pos, b.side)
        walk_cost = np.abs(d).sum(axis=1)
        jump_cost = 1 + np.abs(s - a)
        walk = ~self.done & (self.frame == a) & (walk_cost <= jump_cost) & (walk_cost > 0)
        jump = ~self.done & ~walk & (q >= av)
        cmd = np.full(B, STAY)
        cmd[walk] = self._walk_command(d[walk])
        cmd[jump] = JUMP
        cue = b.tokens[rows, a]
        cue_used = jump.copy()
        if self.strategy == "scan":
            scan_walk = walk & (q >= Y_SHOWN_Q + 1)
            cue = np.where(scan_walk, b.tokens[rows, b.y_slot], cue)
            cue_used |= scan_walk
        return Labels(cmd=cmd, cue=cue, cue_used=cue_used, answer=answer)

    def observe(self, t: int, out) -> None:
        """Update the frame from the command and cue executed at step t (PFC's own in M2)."""
        if t < self.batch.t_query:
            return
        cmd = out.cmd.argmax(dim=-1).cpu().numpy()
        jumped = cmd == JUMP
        if jumped.any():
            cue = out.cue.argmax(dim=-1).cpu().numpy()
            slot = self.batch.slot_of_item(cue)
            self.frame = np.where(jumped, slot, self.frame)

    # ---- helpers ----------------------------------------------------------------------------------------------

    @staticmethod
    def _walk_command(d: np.ndarray) -> np.ndarray:
        """Step along x first, then y."""
        dx, dy = d[:, 0], d[:, 1]
        return np.where(dx > 0, WALK[(1, 0)], np.where(dx < 0, WALK[(-1, 0)],
                        np.where(dy > 0, WALK[(0, 1)], WALK[(0, -1)])))

    def _advance(self, idx: np.ndarray, q: int) -> None:
        if len(idx) == 0:
            return
        self.v[idx] += 1
        fin = idx[self.v[idx] >= self.n_visits[idx]]
        self.done[fin] = True
        self.done_q[fin] = q

    def _finish(self, idx: np.ndarray, answer: np.ndarray, q: int) -> None:
        if len(idx) == 0:
            return
        self.held[idx] = answer
        self.done[idx] = True
        self.done_q[idx] = q


def _out(batch_size: int, n_vocab: int, n_ans: int, dtype, device, cmd=None, cue=None, answer=None) -> PFCOut:
    """PFCOut with one-hot logits (all-zero answer logits where answer is -1 or None)."""
    def oh(idx, n):
        return onehot_logits(torch.as_tensor(idx, device=device), n, dtype=dtype)
    cmd = np.full(batch_size, STAY) if cmd is None else cmd
    cue = np.zeros(batch_size, dtype=np.int64) if cue is None else cue
    y = torch.zeros(batch_size, n_ans, dtype=dtype, device=device)
    if answer is not None:
        a = torch.as_tensor(answer, device=device)
        has = a >= 0
        y[has] = oh(a[has], n_ans)
    return PFCOut(oh(cmd, N_COMMANDS), oh(cue, n_vocab), y)


class OraclePFC:
    """The oracle in PFC's place: its labels become hard logits; answers from the model's readouts (see SeqOracle).
    Outside the query phase it idles (real moves drive MEC)."""

    n_neurons = 0

    def __init__(self, model, oracle: SeqOracle):
        self.model, self.oracle = model, oracle
        self.n_ans = n_answers(oracle.batch.n_items)
        self.last: Labels | None = None

    def __call__(self, st, inp) -> PFCOut:
        B, dt, dev = st.g.shape[0], st.g.dtype, st.g.device
        lab = self.oracle.label(inp.t, st)
        self.last = lab
        if lab is None:
            return _out(B, self.model.cortex.n_vocab, self.n_ans, dt, dev)
        return _out(B, self.model.cortex.n_vocab, self.n_ans, dt, dev, lab.cmd, lab.cue, lab.answer)

    def observe(self, t: int, out) -> None:
        self.oracle.observe(t, out)


class HPCAlonePFC:
    """HPC alone (model spec 6): a fixed driver that ignores the rule. Stage A: cue BEGIN + jump at the first query
    step, then +x every step; the answer at every query step is the item nearest to x_rec (no binary answer)."""

    n_neurons = 0

    def __init__(self, model, batch: SeqBatch):
        self.model, self.batch = model, batch
        self.n_ans = n_answers(batch.n_items)
        self.BEGIN = special_tokens(batch.n_items)["BEGIN"]

    def __call__(self, st, inp) -> PFCOut:
        B, dt, dev = st.g.shape[0], st.g.dtype, st.g.device
        q = inp.t - self.batch.t_query
        n_vocab = self.model.cortex.n_vocab
        if q < 0:
            return _out(B, n_vocab, self.n_ans, dt, dev)
        cmd = np.full(B, JUMP if q == 0 else move_index((1, 0)))
        item = self.model.cortex.nearest(st.x_rec, getattr(inp, "E", None)).cpu().numpy()
        return _out(B, n_vocab, self.n_ans, dt, dev, cmd, np.full(B, self.BEGIN), item)


class PerturbPFC:
    """Wraps a PFC and replaces its command at query step q_star[b] of episode b by a different random command
    (a jump then cues a random item of the episode's sequence). Used to check recovery from any state."""

    n_neurons = 0

    def __init__(self, inner, batch: SeqBatch, q_star: np.ndarray, rng: np.random.Generator):
        self.inner, self.batch, self.q_star, self.rng = inner, batch, q_star, rng
        B = batch.B
        self.new_cmd = np.full(B, -1)
        self.new_cue = batch.tokens[np.arange(B), rng.integers(0, batch.L + 2, size=B)]
        self.draw = rng.integers(0, N_COMMANDS - 1, size=B)     # index among the commands != the inner one

    def __call__(self, st, inp) -> PFCOut:
        out = self.inner(st, inp)
        q = inp.t - self.batch.t_query
        hit = self.q_star == q
        if not hit.any():
            return out
        cmd = out.cmd_logits.argmax(dim=-1).cpu().numpy()
        new = np.where(self.draw >= cmd, self.draw + 1, self.draw)      # uniform over the other commands
        self.new_cmd[hit] = new[hit]
        hit_t = torch.as_tensor(hit, device=out.cmd_logits.device)
        dt = out.cmd_logits.dtype
        cmd_logits = torch.where(hit_t.unsqueeze(-1), onehot_logits(torch.as_tensor(new), N_COMMANDS, dtype=dt),
                                 out.cmd_logits)
        cue_logits = torch.where(hit_t.unsqueeze(-1),
                                 onehot_logits(torch.as_tensor(self.new_cue), out.cue_logits.shape[-1], dtype=dt),
                                 out.cue_logits)
        return PFCOut(cmd_logits, cue_logits, out.y, out.z)

    def observe(self, t: int, out) -> None:
        if hasattr(self.inner, "observe"):
            self.inner.observe(t, out)
