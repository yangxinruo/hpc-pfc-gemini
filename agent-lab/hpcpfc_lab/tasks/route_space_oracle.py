"""Scripted controller for B1, B3, B4 on the route environment (tasks.route_space), the controller in PFC's place,
and running a batch through model.step.step().

The controller is a state machine that reads only what PFC reads, from the state after the previous step
(tasks.route_oracle.readouts):

    x_perc         the objects of the question, each on the step after it was shown
    x_rec, a_0     READ: the item nearest to x_rec, or nothing where a_0 > blank_threshold
    plus its own executed commands (observe())

It reads no heading, no MEC position and no r, and nothing of CA1 besides those readouts.

    B1      cue X + jump; stop and answer
    B3, B4  cue X + jump; cue Y + jump; stop and answer

"Visited" means that PFC has read the landmark's readouts (r among them): the step after an executed jump whose cue
was that object, with the pointer reading that object. From any state the label is the jump onto the first object of
the question not visited yet, and "stay" with the answer once all are; a jump by content lands on its landmark from
anywhere, so a wrong command in between changes nothing but the step count.

The answer. A displacement cannot be read off the readouts above: it is in r, and reading it takes a trained reader
(that is what the rules are for). So the answer label is the task's own correct answer, given on the step the
controller stops and held after (the commands and cues stay PFC-readable). The no-training ceiling
(tasks.v3_m4_ceiling) puts a reader of r in its place.

PFC reads one step late. On track, the r it reads at step t_act is r at "me", at t_act + 1 r at X, at t_act + 2 r at
Y: tasks.route_space.SpaceBatch.visit_cells are those places.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.model.step import State, step
from hpcpfc_lab.tasks.oracle import Labels
from hpcpfc_lab.tasks.route_episode import decode_cells
from hpcpfc_lab.tasks.route_oracle import ControllerParams, readouts
from hpcpfc_lab.tasks.route_space import SpaceBatch, answer_blocks, n_answers, score


class SpaceOracle:
    """The scripted controller of one SpaceBatch (module docstring). label(t, rd) gives the command, cue and answer
    of step t from the readouts rd of the state after step t - 1; observe(t, out) takes the executed command and cue.
    Call each once per step, label first."""

    def __init__(self, batch: SpaceBatch, model, prm: ControllerParams = ControllerParams()):
        if not model.cfg.has_ca1_layer:
            raise ValueError("the route controllers need memory 'slots' or 'fields' (model specs v3.3, v3.4)")
        self.batch, self.model, self.prm = batch, model, prm
        self.E = batch.E_tensor(model.cfg.torch_dtype, model.cortex.E.device)
        B, n = batch.B, batch.n_show
        self.items = np.full((B, n), -1)                # X (and Y), once read from x_perc
        self.visited = np.zeros((B, n), dtype=bool)     # PFC has read the landmark's readouts
        self.jump_cue = np.full(B, -1)                  # cue of the jump executed at the previous step, -1 none
        self.done_q = np.full(B, -1)                    # steps after t_act at which the controller first stopped
        self.lab_cmd = np.full(B, STAY)
        self.lab_cue = np.zeros(B, dtype=np.int64)

    def _nearest(self, x: torch.Tensor) -> np.ndarray:
        return self.model.cortex.nearest(x, self.E).cpu().numpy()

    def label(self, t: int, rd) -> Labels | None:
        """Labels of step t (None before the query phase). rd: readouts() of the state after step t - 1."""
        b = self.batch
        if t < b.t_query:
            return None
        B = b.B
        cmd = np.full(B, STAY)
        cue = np.zeros(B, dtype=np.int64)
        used = np.zeros(B, dtype=bool)
        answer = np.full(B, -1)
        answer2 = np.full(B, -1)
        shown = t - b.t_query - 1                       # the object shown at step t_query + i is read one step later
        if 0 <= shown < b.n_show:
            self.items[:, shown] = self._nearest(rd.x_perc)
        if t >= b.t_act:                                # before t_act the steps are held by the task: no label
            blank = rd.blank.detach().cpu().numpy()
            item = np.where(blank < self.prm.blank_threshold, self._nearest(rd.x_rec), -1)
            for j in range(b.n_show):
                self.visited[:, j] |= (self.jump_cue == self.items[:, j]) & (item == self.items[:, j])
            todo = ~self.visited.all(axis=1)
            nxt = (~self.visited).argmax(axis=1)
            cmd[todo] = JUMP
            cue[todo] = self.items[todo, nxt[todo]]
            used[todo] = True
            answer[~todo], answer2[~todo] = b.answers[~todo, 0], b.answers[~todo, 1]
            self.done_q = np.where(~todo & (self.done_q < 0), t - b.t_act, self.done_q)
        self.lab_cmd, self.lab_cue = cmd.copy(), cue.copy()
        return Labels(cmd=cmd, cue=cue, cue_used=used, answer=answer, answer2=answer2)

    def observe(self, t: int, out) -> None:
        """Follow the command and cue executed at step t (PFC's own in training)."""
        if t < self.batch.t_act:
            return
        cmd = out.cmd.argmax(dim=-1).cpu().numpy()
        cue = out.cue.argmax(dim=-1).cpu().numpy()
        self.jump_cue = np.where(cmd == JUMP, cue, -1)


class SpaceOraclePFC:
    """The scripted controller in PFC's place: its labels as hard logits. The answer logits have a 1 on each answer
    class of the label (B1: one in the dx block and one in the dy block) and are all zero where it gives none.
    answer_fn (optional): a function (t, st, labels) -> (answer, answer2) that replaces the label's answers, e.g. a
    reader of r. Before the query phase it idles (real moves drive MEC)."""

    n_neurons = 0

    def __init__(self, model, oracle: SpaceOracle, answer_fn=None):
        self.model, self.oracle, self.answer_fn = model, oracle, answer_fn
        self.n_ans = n_answers(oracle.batch.n_items, oracle.batch.prm)
        self.last: Labels | None = None

    def __call__(self, st, inp) -> PFCOut:
        B, dt, dev = st.x_rec.shape[0], st.x_rec.dtype, st.x_rec.device
        lab = self.oracle.label(inp.t, readouts(st))
        self.last = lab
        y = torch.zeros(B, self.n_ans, dtype=dt, device=dev)
        if lab is None:
            return PFCOut(onehot_logits(torch.full((B,), STAY, device=dev), N_COMMANDS, dtype=dt),
                          torch.zeros(B, self.model.cortex.n_vocab, dtype=dt, device=dev), y)
        answers = (lab.answer, lab.answer2) if self.answer_fn is None else self.answer_fn(inp.t, st, lab)
        for a in answers:
            a = torch.as_tensor(a, device=dev)
            has = a >= 0
            y[has, a[has]] = 1.0
        return PFCOut(onehot_logits(torch.as_tensor(lab.cmd, device=dev), N_COMMANDS, dtype=dt),
                      onehot_logits(torch.as_tensor(lab.cue, device=dev), self.model.cortex.n_vocab, dtype=dt), y)

    def observe(self, t: int, out) -> None:
        self.oracle.observe(t, out)


@dataclass
class SpaceRecord:
    pos: np.ndarray        # (T, B, 2) lattice point of the square nearest to MEC's state after each step
    cmd: np.ndarray        # (T, B) executed command index (it acts only where the step has no real move)
    cue: np.ndarray        # (T, B) executed cue
    pred: np.ndarray       # (T, B, 2) answer class given on each head at each step, -1 none (column 1: B1's dy)
    blank: np.ndarray      # (T, B) null weight a_0 of the query by position after each step
    h_dev: np.ndarray | None   # (T, B) largest |h - h of the lattice point pos| after each step; None: not measured
    final: State


def answers_given(y: torch.Tensor, blocks: list[slice]) -> np.ndarray:
    """(B, 2) the class given on each head of a rule from answer logits y (B, n_answers): the argmax within the
    head's block, -1 where the block is all zero (no answer) and in the column of a head the rule does not have."""
    out = np.full((y.shape[0], 2), -1)
    for i, blk in enumerate(blocks):
        part = y[:, blk]
        given = (part != 0).any(dim=-1)
        out[:, i] = torch.where(given, part.argmax(dim=-1) + blk.start, -1).cpu().numpy()
    return out


@torch.no_grad()
def run(model, pfc, batch: SpaceBatch, lattice_h: torch.Tensor | None = None) -> SpaceRecord:
    """Run the batch through step() from each episode's first site with a cleared memory; after every step
    pfc.observe(t, out) is called if PFC has one. lattice_h: h at every lattice point (n_pos, N_h); with it the
    record holds how far the model's h is from the h of the lattice point the pointer decodes to (0 when the pointer
    sits exactly on a lattice point: real moves and jumps onto stored landmarks keep it there)."""
    dt = model.cfg.torch_dtype
    dev = model.cortex.E.device
    env0 = None if getattr(batch, "env", None) is None else torch.as_tensor(batch.env[0], dtype=torch.long, device=dev)
    st = model.init_state(batch.start, env=env0)
    T, B = batch.T, batch.B
    blocks = answer_blocks(batch.rule, batch.n_items, batch.prm)
    rec = SpaceRecord(pos=np.zeros((T, B, 2), dtype=np.int64), cmd=np.full((T, B), -1), cue=np.full((T, B), -1),
                      pred=np.full((T, B, 2), -1), blank=np.zeros((T, B)),
                      h_dev=None if lattice_h is None else np.zeros((T, B)), final=st)
    observe = getattr(pfc, "observe", None)
    for t in range(T):
        st, out = step(model, pfc, st, batch.step_input(t, dt, dev))
        if observe is not None:
            observe(t, out)
        flat = model.mec.decode(st.g)
        rec.pos[t] = model.mec.lattice.unflatten(flat)
        rec.cmd[t] = out.cmd.argmax(dim=-1).cpu().numpy()
        rec.cue[t] = out.cue.argmax(dim=-1).cpu().numpy()
        rec.blank[t] = st.blank.cpu().numpy()
        if lattice_h is not None:
            rec.h_dev[t] = (st.h - lattice_h[torch.as_tensor(flat)]).abs().amax(dim=-1).cpu().numpy()
        if out.y is not None:
            rec.pred[t] = answers_given(out.y, blocks)
    rec.final = st
    return rec


def run_and_score(model, pfc, batch: SpaceBatch, lattice_h: torch.Tensor | None = None) -> tuple[SpaceRecord, dict]:
    rec = run(model, pfc, batch, lattice_h)
    return rec, score(batch, rec.cmd, rec.pred)


def visits_read(batch: SpaceBatch, rec: SpaceRecord) -> np.ndarray:
    """(B, n, 2) the cells the pointer was on when PFC read r at the steps t_act, t_act + 1, ... of an episode that
    follows the scripted controller: the state after step t_act - 1 + i. Compare with batch.visit_cells()."""
    n = batch.n_show + 1
    return np.stack([rec.pos[batch.t_act - 1 + i] for i in range(n)], axis=1)
