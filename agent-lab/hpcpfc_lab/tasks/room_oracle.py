"""Scripted controllers (oracles) for stage B and the fixed HPC-alone driver.

As in stage A (tasks.oracle), the oracle is a state machine that gives "what to do now" from any state, so that in
training the labels can follow PFC's own choices (DAgger-style). It is built from model spec 5's actions only (read,
step, cue + jump, read the address) and uses only what PFC could know, apart from the true MEC position:

    * the rule, d and k; X from query step 1 on and Y from step 2 on (shown at query steps 0 and 1; PFC reads last
      step's x_perc); "me", the address PFC reads at query step 0 (the state after the last delay step)
    * a frame: the cell of the object PFC last jumped to. The query starts in me's frame (ME); a jump to an item that
      is not one of the room's objects (FLOOR included) loses the frame (LOST). Moves keep the frame.

Plan. A list of visits (anchor cell a, target cell s), each to be reached in a's frame: B1 visits X; B2 the cell
k steps from X along d (anchor X); B3, B4 X and then Y (each its own anchor). B0 needs no visit: at query step 0 PFC
reads me's cell, x_perc if the agent has just seen it (D_walk = 0: the last study step reads s_hat before writing
the cell, so x_rec is not yet about it) and x_rec otherwise. At each step, for the current visit:

    in frame a and at s          -> visit: read the readouts and go on to the next visit
    in frame a, walk <= jump     -> step towards s (x first, then y), walk = |s - here|_1, jump = 1 + |s - a|_1
    otherwise, a's item known    -> cue a's item + jump
    otherwise                    -> stay (waiting for X or Y)

Answers come from the model's readouts, never from the task's ground truth: an item is the row of E nearest to x_rec
(B0 at D_walk = 0: to x_perc); addresses are the torus positions of the MEC states (an ideal from-MEC readout, as A4's
"compare" oracle: whether exit 1 carries them is the exit-1 decoding check). B1 answers the torus displacement from
me to X, B3 compares the Manhattan distances of X and Y from me, B4 takes the larger axis of X - Y.
Every answer is held from the step it is read on, to be scored at the last query step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.tasks.oracle import PerturbPFC, SeqOracle, positions, wrap
from hpcpfc_lab.tasks.room import DIR_VEC, RoomBatch, answer_offsets, direction_of, n_answers
from hpcpfc_lab.tasks.seq import X_SHOWN_Q, Y_SHOWN_Q

ME = -2       # frame at the start of the query: me's cell
LOST = -1     # frame after a jump to an item that is not one of the room's objects


@dataclass
class RoomLabels:
    """The oracle's choice at one query step. cue_used: the cue matters (a jump). answer (B, 2): as the batch's
    target (column 1 only for B1's dy), -1 none."""

    cmd: np.ndarray
    cue: np.ndarray
    cue_used: np.ndarray
    answer: np.ndarray


class RoomOracle:
    def __init__(self, batch: RoomBatch, model):
        self.batch, self.model = batch, model
        self.off = answer_offsets(batch.n_items, batch.disp_max)
        B = batch.B
        self.anchor, self.target, self.avail = self._plan()
        n_max = self.anchor.shape[1]
        self.v = np.zeros(B, dtype=np.int64)
        self.done = np.zeros(B, dtype=bool)
        self.held = np.full((B, 2), -1)
        self.frame = np.full(B, ME)
        self.me_pos = np.zeros((B, 2), dtype=np.int64)     # torus position read at query step 0
        self.rec_pos = np.zeros((B, n_max, 2), dtype=np.int64)
        self.visit_q = np.full((B, n_max), -1)
        self.done_q = np.full(B, -1)
        self.read = np.full(B, -1)                          # item read at the visit (B0, B2)

    # ---- plan --------------------------------------------------------------------------------------------------

    def _plan(self):
        b, B = self.batch, self.batch.B
        X_avail, Y_avail = X_SHOWN_Q + 1, Y_SHOWN_Q + 1
        if b.rule == "B0":
            z = np.zeros((B, 0), dtype=np.int64)
            return z, z, z
        if b.rule == "B1":
            target = b.x_cell[:, None]
            anchor = target.copy()
            avail = np.full_like(target, X_avail)
        elif b.rule == "B2":
            xl = b.local(b.x_cell)
            end = xl + b.k[:, None] * DIR_VEC[b.d]
            target = (end[:, 0] * b.n + end[:, 1])[:, None]
            anchor = b.x_cell[:, None]
            avail = np.full_like(target, X_avail)
        else:   # B3, B4: X, then Y
            target = np.stack([b.x_cell, b.y_cell], axis=1)
            anchor = target.copy()
            avail = np.broadcast_to(np.array([X_avail, Y_avail]), (B, 2)).copy()
        return anchor.astype(np.int64), target.astype(np.int64), avail.astype(np.int64)

    def _current(self, arr: np.ndarray) -> np.ndarray:
        if arr.shape[1] == 0:
            return np.full(self.batch.B, -1)
        return arr[np.arange(self.batch.B), np.minimum(self.v, arr.shape[1] - 1)]

    # ---- one query step ---------------------------------------------------------------------------------------

    def label(self, t: int, st, E: torch.Tensor | None = None) -> RoomLabels | None:
        """The oracle's command, cue and answer for step t, given the state st after step t - 1 (E: the episodes'
        own embedding, variant resample_items). None outside the query phase. Call once per step."""
        b = self.batch
        q = t - b.t_query
        if q < 0:
            return None
        B, rows = b.B, np.arange(b.B)
        pos = positions(self.model, st.g)
        item = self.model.cortex.nearest(st.x_rec, E).cpu().numpy()

        if q == 0:
            self.me_pos = pos.copy()
            if b.rule == "B0":
                seen = (st.x_perc != 0).any(dim=-1).cpu().numpy()
                perc = self.model.cortex.nearest(st.x_perc, E).cpu().numpy()
                here = np.where(seen, perc, item)
                self.read[:] = here
                self._finish(rows, np.stack([here, np.full(B, -1)], axis=1), q)

        # visit
        if self.anchor.shape[1]:
            a, s = self._current(self.anchor), self._current(self.target)
            here = (pos == b.to_torus(b.local(s))).all(axis=1)
            visit = ~self.done & (self.frame == a) & here
            vi = np.flatnonzero(visit)
            if len(vi):
                self.visit_q[vi, self.v[vi]] = q
                self.rec_pos[vi, self.v[vi]] = pos[vi]
                if b.rule == "B1":
                    disp = wrap(pos[vi] - self.me_pos[vi], b.side)
                    self._finish(vi, self._disp_answer(disp), q)
                elif b.rule == "B2":
                    self.read[vi] = item[vi]
                    self._finish(vi, np.stack([item[vi], np.full(len(vi), -1)], axis=1), q)
                else:
                    last = vi[self.v[vi] == 1]
                    if len(last):
                        px, py = self.rec_pos[last, 0], self.rec_pos[last, 1]
                        if b.rule == "B3":
                            dx = np.abs(wrap(px - self.me_pos[last], b.side)).sum(axis=1)
                            dy = np.abs(wrap(py - self.me_pos[last], b.side)).sum(axis=1)
                            ans = self.off["near"] + np.where(dx < dy, 0, 1)
                        else:
                            ans = self.off["dirs"] + direction_of(wrap(px - py, b.side))
                        self._finish(last, np.stack([ans, np.full(len(last), -1)], axis=1), q)
                    first = vi[self.v[vi] == 0]
                    self.v[first] += 1

        # command for the (possibly new) current visit
        cmd = np.full(B, STAY)
        cue = np.zeros(B, dtype=np.int64)
        cue_used = np.zeros(B, dtype=bool)
        if self.anchor.shape[1]:
            a, s, av = self._current(self.anchor), self._current(self.target), self._current(self.avail)
            d = wrap(b.to_torus(b.local(s)) - pos, b.side)
            walk_cost = np.abs(d).sum(axis=1)
            jump_cost = 1 + np.abs(b.local(s) - b.local(a)).sum(axis=1)
            walk = ~self.done & (self.frame == a) & (walk_cost <= jump_cost) & (walk_cost > 0)
            jump = ~self.done & ~walk & (q >= av)
            cmd[walk] = SeqOracle._walk_command(d[walk])
            cmd[jump] = JUMP
            cue = b.cells[rows, a]
            cue_used = jump.copy()
        return RoomLabels(cmd=cmd, cue=cue, cue_used=cue_used, answer=self.held.copy())

    def observe(self, t: int, out) -> None:
        """Update the frame from the command and cue executed at step t (PFC's own in training)."""
        if t < self.batch.t_query:
            return
        cmd = out.cmd.argmax(dim=-1).cpu().numpy()
        jumped = cmd == JUMP
        if jumped.any():
            cell = self.batch.cell_of_item(out.cue.argmax(dim=-1).cpu().numpy())
            self.frame = np.where(jumped, np.where(cell >= 0, cell, LOST), self.frame)

    # ---- helpers ----------------------------------------------------------------------------------------------

    def _disp_answer(self, disp: np.ndarray) -> np.ndarray:
        dm = self.batch.disp_max
        disp = np.clip(disp, -dm, dm)
        return np.stack([self.off["dx"] + dm + disp[:, 0], self.off["dy"] + dm + disp[:, 1]], axis=1)

    def _finish(self, idx: np.ndarray, answer: np.ndarray, q: int) -> None:
        if len(idx) == 0:
            return
        self.held[idx] = answer
        self.done[idx] = True
        self.done_q[idx] = q


def _out(B: int, n_vocab: int, n_ans: int, dtype, device, cmd=None, cue=None, answer=None) -> PFCOut:
    """PFCOut with one-hot logits; answer (B, 2): a 1 at each index >= 0 (B1 sets both its dx and dy class)."""
    cmd = np.full(B, STAY) if cmd is None else cmd
    cue = np.zeros(B, dtype=np.int64) if cue is None else cue
    y = torch.zeros(B, n_ans, dtype=dtype, device=device)
    if answer is not None:
        for col in range(answer.shape[1]):
            has = np.flatnonzero(answer[:, col] >= 0)
            y[has, answer[has, col]] = 1.0
    return PFCOut(onehot_logits(torch.as_tensor(cmd, device=device), N_COMMANDS, dtype=dtype),
                  onehot_logits(torch.as_tensor(cue, device=device), n_vocab, dtype=dtype), y)


class RoomOraclePFC:
    """The oracle in PFC's place: its labels become hard logits. Outside the query phase it idles."""

    n_neurons = 0

    def __init__(self, model, oracle: RoomOracle):
        self.model, self.oracle = model, oracle
        self.n_ans = n_answers(oracle.batch.n_items, oracle.batch.disp_max)
        self.last: RoomLabels | None = None

    def __call__(self, st, inp) -> PFCOut:
        B, dt, dev = st.g.shape[0], st.g.dtype, st.g.device
        lab = self.oracle.label(inp.t, st, inp.E)
        self.last = lab
        if lab is None:
            return _out(B, self.model.cortex.n_vocab, self.n_ans, dt, dev)
        return _out(B, self.model.cortex.n_vocab, self.n_ans, dt, dev, lab.cmd, lab.cue, lab.answer)

    def observe(self, t: int, out) -> None:
        self.oracle.observe(t, out)


class RoomHPCAlonePFC:
    """HPC alone (model spec 6) in a room: a fixed driver that ignores the rule. It stays where the delay left it and
    answers, at every query step, the item nearest to x_rec (no address answers, so B1, B3, B4 cannot be scored)."""

    n_neurons = 0

    def __init__(self, model, batch: RoomBatch):
        self.model, self.batch = model, batch
        self.n_ans = n_answers(batch.n_items, batch.disp_max)

    def __call__(self, st, inp) -> PFCOut:
        B, dt, dev = st.g.shape[0], st.g.dtype, st.g.device
        n_vocab = self.model.cortex.n_vocab
        if inp.t < self.batch.t_query:
            return _out(B, n_vocab, self.n_ans, dt, dev)
        item = self.model.cortex.nearest(st.x_rec, inp.E).cpu().numpy()
        return _out(B, n_vocab, self.n_ans, dt, dev, answer=np.stack([item, np.full(B, -1)], axis=1))


class RoomPerturbPFC(PerturbPFC):
    """PerturbPFC for rooms: replaces the command at query step q_star[b] by a different random command; a jump then
    cues the item of a random cell of the room (FLOOR included, whose jump lands wherever W_hs's average points)."""

    def __init__(self, inner, batch: RoomBatch, q_star: np.ndarray, rng: np.random.Generator):
        self.inner, self.batch, self.q_star, self.rng = inner, batch, q_star, rng
        B = batch.B
        self.new_cmd = np.full(B, -1)
        self.new_cue = batch.cells[np.arange(B), rng.integers(0, batch.n * batch.n, size=B)]
        self.draw = rng.integers(0, N_COMMANDS - 1, size=B)
