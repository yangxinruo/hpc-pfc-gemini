"""Scripted controllers for the route tasks (task spec v2.0 sections 4, 5), the fixed HPC-alone drivers and a
perturbation wrapper.

The controller is a state machine with an internal state of its own (what PFC would hold in z). At every step it reads
only what PFC reads, from the state after the previous step (readouts()):

    x_perc         the object X of the question, on the step after it was shown
    x_rec, a_0     READ: the item nearest to x_rec, or nothing where a_0 > blank_threshold
    v_in, v_out    the headings stored on the landmark under the pointer
    plus its own executed commands (observe()) and the rule, k and d (the token)

It never reads MEC's position, exit 1's r or the mismatch n (the base tasks do not need them).

The action all rules share, "walk the route to the next landmark" (spec section 4): on a landmark, right after a jump,
read its heading (v_out forward, -v_in backward; B2: the given d), take the nearest of the four directions and hold
it; move one cell per step along it; as soon as an item other than the landmark just left is read, cue it and jump,
which puts the pointer exactly on the next landmark.

    A1  cue BEGIN + jump; walk along v_out; report each landmark on the step after its jump; stop on END
    A5  cue END + jump; walk along -v_in; report each landmark; stop on BEGIN
    A2  cue X + jump; walk along v_out to the next landmark; stop and answer what is read
    A3  cue BEGIN + jump; walk along v_out counting landmarks; stop on the k-th and answer what is read
    B0  stay, and answer what is read here ("nothing" where a_0 > blank_threshold)
    B2  cue X + jump; move along d; jump to the first item read that is not X; stop and answer what is read

From any state (v3-M3 uses the labels DAgger-style: the forward pass executes PFC's own commands):
    * a command executed differently from the label that moved the pointer (a move or a jump; a "stay" moves nothing)
      puts the controller off track; its next label is a jump back to the last landmark it reached on track (the
      rule's start item if there is none), from where it goes on with its count intact (agent's addition);
    * lost_after blank steps in a row while following a route do the same (spec section 4). B2 crosses empty sites,
      so it has no such rule;
    * the spec's clause "when the next step would leave the arena" is not implemented: the controller has no wall
      signal, only the CA1 readouts.
A jump back repeats the report of that landmark, so under the spec's scoring a replay episode with any such jump is
wrong; tasks.route.score also gives the `lenient` count that drops repeats.

Variant rejoin = "direct" (v3-M3's training labels; the default "strict" is v3-M1's rule above). Under "strict" the
label after a deviation depends on the deviation and not on anything PFC reads, in two cases that imitation gets
stuck on (found by v3-M3's overfit check):
    * a jump onto the landmark the controller would jump back to (its anchor: the last landmark it reached on track,
      the rule's start item before that), executed when the label was something else, puts the controller off track
      and its next label is that same jump. A PFC that repeats the jump stays on the landmark with unchanged readouts
      and gets labels alternating between "walk on" and "jump back";
    * a PFC that reads the next landmark c and does not jump onto it (label: cue c + jump) is sent back to the anchor
      (cue: the anchor) while it still reads c, so "reading c" is labelled with the cue c once and with the cue of
      the anchor on every step after.
"direct" rejoins the track where the pointer is, when that is safe:
    * an executed jump whose cue is the anchor counts as the jump back whatever the label was (also when the
      controller was on track or had stopped): the next label is what follows a jump back, report the landmark again
      and walk on;
    * once the controller, on track, has asked for the jump onto the next landmark c, it keeps asking for that jump
      (cue c) for as long as the pointer still reads c, whatever PFC does in between (a move, a "stay", a jump whose
      cue is stored nowhere and leaves the pointer where it is). A jump by content lands on c from anywhere, and c
      was identified while on track, so this cannot skip a landmark. The cue of that label is always what PFC reads
      at that step. Once the pointer does not read c any more (it jumped onto another landmark, or walked on past
      c), the controller is off track as under "strict" and asks for the jump back to its anchor.
A wrong move while walking still puts the controller off track (it cannot tell where the pointer went). On track the
two rules give the same labels.

Variant align = "none" (v3-M2's gradient diagnostic only; the tasks use the default "jump"): the controller does not
jump onto the landmark it reads while walking. The step it first reads an item other than the landmark just left is
its arrival: it counts and reports it there, 2 - 3 cells before the landmark, reads the heading from where it stands
and walks on (or stops and answers). Its only jumps are the first one and the jumps back. tasks.route.score cannot
score its replay episodes (the reports do not follow jumps); tasks.route_grad compares the reports with the answers.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY, move_index
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.tasks.oracle import Labels
from hpcpfc_lab.tasks.route import DIR_VEC, REPLAY_RULES, RouteBatch, n_answers

START, ON, WALK, DONE = range(4)       # stages of the controller
ANCHOR, ARRIVE = 0, 1                  # what the pending jump is: back to a known landmark, or on to a new one
PLUS_X = move_index((1, 0))
HPC_ALONE_VARIANTS = ("here", "begin_plus_x")
ALIGNS = ("jump", "none")
REJOINS = ("strict", "direct")


@dataclass(frozen=True)
class ControllerParams:
    """blank_threshold: READ is BLANK where a_0 exceeds it (model spec v3.1 section 6). heading_min: a heading
    shorter than this means the route ends here. lost_after: blank steps in a row, while following a route, before
    the controller jumps back to the landmark it left (task spec v2.0 section 4). align: "jump" (the spec's default):
    a landmark read while walking is cued and jumped onto; "none": it is taken as reached where it is first read
    (module docstring; a variant for v3-M2's gradient diagnostic). rejoin: "strict" (v3-M1): an executed command other
    than the label that moves the pointer or jumps puts the controller off track; "direct": except a jump onto its
    anchor, which counts as the jump back, and a missed jump onto the next landmark, which is asked again while the
    pointer still reads that landmark (module docstring; the labels v3-M3 trains on)."""

    blank_threshold: float = 0.5
    walk_blank_threshold: float | None = None
    heading_min: float = 0.5
    lost_after: int = 6
    align: str = "jump"
    rejoin: str = "strict"

    def __post_init__(self):
        if self.align not in ALIGNS:
            raise ValueError(f"unknown align {self.align!r}; expected one of {ALIGNS}")
        if self.rejoin not in REJOINS:
            raise ValueError(f"unknown rejoin {self.rejoin!r}; expected one of {REJOINS}")
        if self.walk_blank_threshold is not None and not (0.0 < self.walk_blank_threshold <= 1.0):
            raise ValueError(f"walk_blank_threshold must be in (0, 1], got {self.walk_blank_threshold}")

    @classmethod
    def from_dict(cls, d: dict) -> ControllerParams:
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})


def readouts(st) -> SimpleNamespace:
    """What PFC reads from HPC and S in a state, and nothing else (no g, h, r or memory)."""
    out = {"x_perc": st.x_perc, "x_rec": st.x_rec, "blank": st.blank, "v_in": st.v_in, "v_out": st.v_out}
    if getattr(st, "blank_strict", None) is not None:
        out["blank_strict"] = st.blank_strict
    return SimpleNamespace(**out)


def pfc_out(B: int, n_vocab: int, n_ans: int, dtype, device, cmd=None, cue=None, answer=None,
            ctx=None, w=None) -> PFCOut:
    """PFCOut with one-hot logits; all-zero answer logits where answer is -1 or None (no answer given)."""
    cmd = np.full(B, STAY) if cmd is None else cmd
    cue = np.zeros(B, dtype=np.int64) if cue is None else cue
    y = torch.zeros(B, n_ans, dtype=dtype, device=device)
    if answer is not None:
        a = torch.as_tensor(answer, device=device)
        has = a >= 0
        y[has] = onehot_logits(a[has], n_ans, dtype=dtype)
    ctx_l = None
    if ctx is not None:
        c = torch.as_tensor(ctx, device=device)
        ctx_l = torch.zeros(B, 2, dtype=dtype, device=device)
        has_c = c >= 0
        if has_c.any():
            ctx_l[has_c] = onehot_logits(c[has_c], 2, dtype=dtype)
    w_l = None
    if w is not None:
        wt = torch.as_tensor(w, device=device)
        w_l = torch.zeros(B, 2, dtype=dtype, device=device)
        has_w = wt >= 0
        if has_w.any():
            w_l[has_w] = onehot_logits(wt[has_w], 2, dtype=dtype)
    return PFCOut(onehot_logits(torch.as_tensor(cmd, device=device), N_COMMANDS, dtype=dtype),
                  onehot_logits(torch.as_tensor(cue, device=device), n_vocab, dtype=dtype), y,
                  w_logits=w_l, ctx_logits=ctx_l)


class RouteOracle:
    """The scripted controller of one RouteBatch (module docstring). label(t, rd) gives the command, cue and answer
    of step t from the readouts rd of the state after step t - 1; observe(t, out) takes the executed command and cue.
    Call each once per step, label first."""

    def __init__(self, batch: RouteBatch, model, prm: ControllerParams = ControllerParams()):
        if not model.cfg.has_ca1_layer or model.cfg.heading != "landmark":
            raise ValueError("the route controller needs memory 'slots' or 'fields' with heading 'landmark' (model "
                             "specs v3.3, v3.4)")
        self.batch, self.model, self.prm = batch, model, prm
        sp = special_tokens(batch.n_items)
        self.BEGIN, self.END, self.NONE = sp["BEGIN"], sp["END"], sp["FLOOR"]
        self.E = batch.E_tensor(model.cfg.torch_dtype, model.cortex.E.device)
        B = batch.B
        self.stage = np.full(B, START)
        self.off = np.zeros(B, dtype=bool)          # off track: the next label is a jump back
        self.x_item = np.full(B, -1)                # X, once read from x_perc
        self.last = np.full(B, -1)                  # item of the last landmark reached on track
        self.head = np.full(B, STAY)                # the direction held while walking (a move index)
        self.count = np.zeros(B, dtype=np.int64)    # landmarks reached by walking since the start landmark
        self.blank_run = np.zeros(B, dtype=np.int64)
        self.kind = np.full(B, ANCHOR)              # what the pending jump is
        self.jump_cue = np.full(B, -1)              # cue of the jump that was executed as labelled
        self.held = np.full(B, -1)                  # single answers: the answer, from the stop on
        self.done_q = np.full(B, -1)                # steps after t_act at which the controller stopped
        self.lab_cmd = np.full(B, STAY)
        self.lab_cue = np.zeros(B, dtype=np.int64)
        # diagnostics
        self.reports = [[] for _ in range(B)]       # (steps after t_act, item) of every landmark read after a jump
        self.n_off = np.zeros(B, dtype=np.int64)    # executed commands that put the controller off track
        self.pending = np.full(B, -1)               # rejoin "direct": the next landmark, read and not yet jumped onto
        self.n_home = np.zeros(B, dtype=np.int64)   # rejoin "direct": unlabelled jumps onto the anchor
        self.n_missed = np.zeros(B, dtype=np.int64)  # rejoin "direct": moves or wrong jumps in place of the jump onto
        #                                              the next landmark (the jump is asked again)
        self.n_lost = np.zeros(B, dtype=np.int64)   # walks given up after lost_after blank steps
        self.stuck = np.zeros(B, dtype=bool)        # a jump executed as labelled did not land on its cue

    # ---- reading ----------------------------------------------------------------------------------------------------

    def _nearest(self, x: torch.Tensor) -> np.ndarray:
        return self.model.cortex.nearest(x, self.E).cpu().numpy()

    def _start_item(self, i: int) -> int:
        rule = self.batch.rule
        if rule in ("A1", "A3"):
            return self.BEGIN
        if rule == "A5":
            return self.END
        return int(self.x_item[i])

    def _heading(self, i: int, v_in: np.ndarray, v_out: np.ndarray) -> np.ndarray:
        rule = self.batch.rule
        if rule == "A5":
            return -v_in
        if rule == "B2":
            return DIR_VEC[self.batch.d[i]].astype(float)
        return v_out

    def _finished(self, i: int, item: int) -> bool:
        rule = self.batch.rule
        if rule == "A1":
            return item == self.END
        if rule == "A5":
            return item == self.BEGIN
        if rule == "A3":
            return self.count[i] >= self.batch.k[i]
        return self.count[i] >= 1                   # A2, B2: the first landmark reached by walking

    # ---- one step ---------------------------------------------------------------------------------------------------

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
        if t >= b.t_act:
            if b.n_show and t == b.t_act:           # PFC reads X one step after it was shown
                self.x_item = self._nearest(rd.x_perc)
            q = t - b.t_act
            blank = rd.blank.detach().cpu().numpy()
            item = np.where(blank < self.prm.blank_threshold, self._nearest(rd.x_rec), -1)
            v_in, v_out = rd.v_in.detach().cpu().numpy(), rd.v_out.detach().cpu().numpy()
            for i in range(B):
                cmd[i], cue[i], used[i], answer[i] = self._one(i, q, int(item[i]), v_in[i], v_out[i])
        # before t_act the step that shows X is held by the task: PFC's command has no effect there
        self.lab_cmd, self.lab_cue = cmd.copy(), cue.copy()
        return Labels(cmd=cmd, cue=cue, cue_used=used, answer=answer)

    def _one(self, i: int, q: int, item: int, v_in: np.ndarray, v_out: np.ndarray) -> tuple[int, int, bool, int]:
        """(command, cue, cue used, answer) of episode i at step q after t_act; item: what READ gives, -1 = blank."""
        rule = self.batch.rule
        if rule == "B0":                            # no state: stay, and answer what is read here now
            ans = item if item >= 0 else self.NONE
            if self.done_q[i] < 0:
                self.done_q[i], self.held[i] = q, ans
            return STAY, 0, False, ans
        if self.stage[i] == DONE:
            return STAY, 0, False, int(self.held[i])
        if self.stage[i] == START or self.off[i]:   # (re-)anchor on a landmark the controller knows
            self.kind[i] = ANCHOR
            target = int(self.last[i]) if self.last[i] >= 0 else self._start_item(i)
            return JUMP, target, True, -1
        if self.stage[i] == ON:                     # the step after a jump: the pointer is on a landmark
            if item != self.jump_cue[i]:            # the jump did not land on its cue (never happens on track)
                self.stuck[i] = True
                self.stage[i], self.done_q[i] = DONE, q
                return STAY, 0, False, -1
            return self._arrive(i, q, item, v_in, v_out, counted=self.kind[i] == ARRIVE)
        # WALK: along the held direction, until an item other than the landmark just left is read
        if self.pending[i] >= 0:                    # rejoin "direct": that item was read, its jump is still due
            if item == self.pending[i]:             # ... as long as the pointer still reads it
                self.kind[i] = ARRIVE
                return JUMP, item, True, -1
            self.pending[i] = -1                    # it went somewhere else: off track, back to the anchor
            self.off[i] = True
            self.n_off[i] += 1
            self.kind[i] = ANCHOR
            return JUMP, (int(self.last[i]) if self.last[i] >= 0 else self._start_item(i)), True, -1
        if item >= 0 and item != self.last[i]:
            if self.prm.align == "none":            # reached where it is read: no aligning jump
                return self._arrive(i, q, item, v_in, v_out, counted=True)
            self.kind[i] = ARRIVE
            return JUMP, item, True, -1
        self.blank_run[i] = self.blank_run[i] + 1 if item < 0 else 0
        if rule != "B2" and self.blank_run[i] >= self.prm.lost_after:
            self.off[i] = True
            self.n_lost[i] += 1
            self.kind[i] = ANCHOR
            return JUMP, int(self.last[i]), True, -1
        return int(self.head[i]), 0, False, -1

    def _arrive(self, i: int, q: int, item: int, v_in: np.ndarray, v_out: np.ndarray,
                counted: bool) -> tuple[int, int, bool, int]:
        """The pointer reads the landmark `item` it was heading for (on it after a jump; align "none": where the item
        is first read). counted: it was reached by walking. Report it, then stop (the rule is finished or the route
        ends here) or take its heading and walk on."""
        rule = self.batch.rule
        if counted:
            self.count[i] += 1
        self.last[i] = item
        self.reports[i].append((q, item))
        replay = self.batch.replay                  # rule in REPLAY_RULES (tasks.route_grid's cells override it)
        v = self._heading(i, v_in, v_out)
        if self._finished(i, item) or np.linalg.norm(v) < self.prm.heading_min:
            self.stage[i], self.done_q[i] = DONE, q
            self.held[i] = -1 if replay else item
            return STAY, 0, False, item
        self.head[i] = int(np.argmax(DIR_VEC @ v))
        self.blank_run[i] = 0
        self.stage[i] = WALK
        return int(self.head[i]), 0, False, (item if replay else -1)

    def observe(self, t: int, out) -> None:
        """Follow the command and cue executed at step t (PFC's own in training)."""
        b = self.batch
        if t < b.t_act or b.rule == "B0":
            return
        cmd = out.cmd.argmax(dim=-1).cpu().numpy()
        cue = out.cue.argmax(dim=-1).cpu().numpy()
        same = (cmd == self.lab_cmd) & ((cmd != JUMP) | (cue == self.lab_cue))
        jumped = same & (cmd == JUMP)
        if self.prm.rejoin == "direct":
            # a jump onto the anchor is the jump back, labelled or not
            start = self.x_item if b.n_show else np.full(b.B, self._start_item(0))
            home = ~same & (cmd == JUMP) & (cue == np.where(self.last >= 0, self.last, start))
            self.kind[home] = ANCHOR
            self.done_q[home & (self.stage == DONE)] = -1       # it had stopped: it arrives on the anchor again
            self.n_home += home
            jumped, same = jumped | home, same | home
            # the jump onto the next landmark was asked for and not executed: it is asked again (no jump back)
            missed = ~same & (self.lab_cmd == JUMP) & (self.kind == ARRIVE) & (self.stage == WALK) & ~self.off
            self.pending[missed] = self.lab_cue[missed]
            self.n_missed += missed & (cmd != STAY)
            same = same | missed
            self.pending[jumped] = -1
        self.stage[jumped] = ON
        self.off[jumped] = False
        self.jump_cue[jumped] = cue[jumped]
        away = ~same & (cmd != STAY)                # the pointer went somewhere the controller did not send it
        self.n_off += away
        self.off[away] = True
        undone = away & (self.stage == DONE)        # it had stopped on the last landmark and was moved off it
        self.stage[undone] = WALK
        self.done_q[undone] = -1


class RouteOraclePFC:
    """The scripted controller in PFC's place: its labels as hard logits, computed from readouts(st) only. Before the
    query phase it idles (real moves drive MEC)."""

    n_neurons = 0

    def __init__(self, model, oracle: RouteOracle):
        self.model, self.oracle = model, oracle
        self.n_ans = n_answers(oracle.batch.n_items)
        self.last: Labels | None = None

    def __call__(self, st, inp) -> PFCOut:
        B, dt, dev = st.x_rec.shape[0], st.x_rec.dtype, st.x_rec.device
        lab = self.oracle.label(inp.t, readouts(st))
        self.last = lab
        if lab is None:
            return pfc_out(B, self.model.cortex.n_vocab, self.n_ans, dt, dev)
        return pfc_out(B, self.model.cortex.n_vocab, self.n_ans, dt, dev, lab.cmd, lab.cue, lab.answer,
                       ctx=lab.ctx, w=lab.w)

    def observe(self, t: int, out) -> None:
        self.oracle.observe(t, out)


class HPCAloneRoute:
    """HPC alone: a fixed driver in PFC's place that ignores the rule (as v1.2's HPCAlonePFC; not a lesion of the
    model). On every query step its answer is what CA1 reads under the pointer: the item nearest to x_rec, or
    "nothing" where a_0 > blank_threshold. Two drivers (v1.2 had one per stage; here both run on every rule):

        here           no command at all ("stay" on every step): the pointer stays where the experience left it
        begin_plus_x   v1.2's stage-A driver: cue BEGIN + jump on the first step, then +x on every step
    """

    n_neurons = 0

    def __init__(self, model, batch: RouteBatch, variant: str = "here", prm: ControllerParams = ControllerParams()):
        if variant not in HPC_ALONE_VARIANTS:
            raise ValueError(f"unknown HPC-alone driver {variant!r}; expected one of {HPC_ALONE_VARIANTS}")
        self.model, self.batch, self.variant, self.prm = model, batch, variant, prm
        self.n_ans = n_answers(batch.n_items)
        sp = special_tokens(batch.n_items)
        self.BEGIN, self.NONE = sp["BEGIN"], sp["FLOOR"]
        self.E = batch.E_tensor(model.cfg.torch_dtype, model.cortex.E.device)

    def __call__(self, st, inp) -> PFCOut:
        B, dt, dev = st.x_rec.shape[0], st.x_rec.dtype, st.x_rec.device
        n_vocab = self.model.cortex.n_vocab
        b = self.batch
        if inp.t < b.t_query:
            return pfc_out(B, n_vocab, self.n_ans, dt, dev)
        item = np.where(st.blank.cpu().numpy() < self.prm.blank_threshold,
                        self.model.cortex.nearest(st.x_rec, self.E).cpu().numpy(), self.NONE)
        cmd = np.full(B, STAY)
        if self.variant == "begin_plus_x" and inp.t >= b.t_act:
            cmd[:] = JUMP if inp.t == b.t_act else PLUS_X
        return pfc_out(B, n_vocab, self.n_ans, dt, dev, cmd, np.full(B, self.BEGIN), item)


class RoutePerturbPFC:
    """Wraps a PFC and replaces its command at step q_star[b] after t_act of episode b by a different one, drawn among
    the four moves and the jump (a "stay" moves nothing, and on the single-answer rules it would be the answer
    itself); a jump then cues a random landmark of the route. Used to check recovery from any state."""

    n_neurons = 0

    def __init__(self, inner, batch: RouteBatch, q_star: np.ndarray, rng: np.random.Generator):
        self.inner, self.batch, self.q_star = inner, batch, np.asarray(q_star)
        B = batch.B
        self.new_cmd = np.full(B, -1)
        self.rand_cue = batch.tokens[np.arange(B), rng.integers(0, batch.L + 2, size=B)]
        self.u = rng.random(B)

    def __call__(self, st, inp) -> PFCOut:
        out = self.inner(st, inp)
        hit = self.q_star == inp.t - self.batch.t_act
        if not hit.any():
            return out
        cmd = out.cmd_logits.argmax(dim=-1).cpu().numpy()
        cue = out.cue_logits.argmax(dim=-1).cpu().numpy()
        for i in np.flatnonzero(hit):
            cands = [c for c in (0, 1, 2, 3, JUMP) if c != cmd[i]]
            cmd[i] = cands[min(int(self.u[i] * len(cands)), len(cands) - 1)]
            if cmd[i] == JUMP:
                cue[i] = self.rand_cue[i]
            self.new_cmd[i] = cmd[i]
        dt, dev = out.cmd_logits.dtype, out.cmd_logits.device
        return PFCOut(onehot_logits(torch.as_tensor(cmd, device=dev), N_COMMANDS, dtype=dt),
                      onehot_logits(torch.as_tensor(cue, device=dev), out.cue_logits.shape[-1], dtype=dt), out.y, out.z)

    def observe(self, t: int, out) -> None:
        if hasattr(self.inner, "observe"):
            self.inner.observe(t, out)
