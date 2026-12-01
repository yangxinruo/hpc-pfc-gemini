"""Running a mixed batch of route episodes through step() with DAgger labels, the v3-M3 loss, and scoring.

rollout() starts every episode on its first site with a cleared memory and z = 0 and executes PFC's own hard choices
at every step. With labels on, the scripted controller of each group (tasks.route_oracle.RouteOracle) labels step t
from the readouts PFC reads at step t (the state after step t - 1), before the step runs, and then observes the
command and cue that were executed: after a mistake the labels say how to get back from where the pointer actually is
(DAgger-style, as v1.2's tasks.rollout).

Loss of one batch (each episode weighs the same, whatever its length):

    L = mean_b CE_ans(b) + lambda_aux [mean_b CE_cmd(b) + mean_b' CE_cue(b')] + lambda_z mean_b |z|^2(b)

    CE_cmd(b)   mean over b's steps from t_act on (RouteMixedBatch.act) of the cross-entropy against the controller's
                command; the step that shows X is held by the task and has no label
    CE_cue(b)   mean over b's steps where the controller's cue is used (its jumps); b' runs over the episodes that
                have such steps (B0 has none)
    CE_ans(b)   mean over the steps on which the controller gives an answer, of the cross-entropy of the answer
                logits over the V + 3 item classes (no class is masked by rule). "By event": the controller answers
                    replay rules (A1, A5)   on the step after each jump it asked for (each landmark it reaches)
                    single answers          on the step it stops, and holds that answer on the steps after
                    B0                      on every query step (what is read where it stands)
                so the answer loss follows the labels at every step (decisions 2026-11-14), and the scored events of
                tasks.route.score are among these steps whenever PFC does what the controller says
    |z|^2(b)    mean over b's steps of the squared norm of z_t

Gradient paths (HPC_GRADS; tasks.route_train.RouteTrainParams.hpc_grad). The executed commands and cues are
straight-through one-hots, so a loss at a later step also depends on the earlier commands and cues through HPC (where
the pointer went, what it read there). Which of those paths the backward pass takes:

    "answer_open"    (v3-M3's training) the imitation terms go back through PFC alone; the answer term also goes back
                     through HPC to every earlier command and cue, open loop: in the derivative an earlier command
                     changes what PFC reads later, not what PFC does later. This is the gradient v3-M2 measured (its
                     open mode) and the one the user's decision of 2026-11-14 rests on
    "answer_closed"  as "answer_open", but the derivative also follows PFC's own reaction: an earlier command changes
                     what PFC reads, hence its later commands, hence what it reads after that, and so on. The loop
                     PFC -> HPC -> PFC is multiplied along the whole query and explodes: in training 10 - 26% of the
                     steps had a gradient norm above 10 and up to 1e14 before clipping (handoff
                     2026-11-15_v3-m3-train.md)
    "all"            every term through HPC, closed loop: the plain PFC, as v1.2's tasks.rollout. The imitation terms'
                     gradient through HPC ("change an earlier command so that a later state suits its label") was
                     10 to 1000 times the direct one and kept the overfit check from converging
    "none"           (a control) no term goes back through HPC: the executed commands and cues are plain one-hots

SplitGradPFC gives the two "answer" paths; rollout(hard=True) gives "none". The forward values are the same in all.
Teacher forcing (rollout(force=...); tasks.route_train.RouteTrainParams.force_start / force_steps). On the rows of
`force` the executed command is the controller's label on every step PFC's command acts on, and the executed cue is
the label's wherever the label uses a cue (its jumps); PFC's own logits are still what the losses are taken on. Such
an episode runs along the controller's own track from beginning to end, so PFC sees every landmark of the route and
every label of the rule in every episode, also the ones its own run does not reach yet (DAgger's mixture of the
expert's and the learner's choices, here per episode). Evaluation never forces.

Padding steps (RouteMixedBatch.valid False) count nowhere.

Scoring is the tasks' own (tasks.route.score), per group on the group's own steps: `strict` is the spec's definition,
`lenient` drops immediate repeats of a replay.

v3-M4: groups of B1, B3, B4 (tasks.route_space.SpaceBatch) in the same batch. Their controller is
tasks.route_space_oracle.SpaceOracle and their score tasks.route_space.score. Their answers are classes after the
V + 3 items, so PFC then has more answer logits (GRUPFC's n_binary) and the answer term is taken per answer head
(answer_heads):
    the six old rules   the cross-entropy over the V + 3 item classes, as before
    B3, B4              the cross-entropy within the rule's class block (NEAR, DIRECTIONS)
    B1                  the sum of the cross-entropies within the dx block and within the dy block (the label's
                        `answer` and `answer2`), right when both heads are
A single answer of B1, B3, B4 is labelled on the step the controller stops and held after, as the single answers of
the old rules. A batch of the six old rules alone goes through the code it went through before (same numbers).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from hpcpfc_lab.model.mec import N_COMMANDS, STAY
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.model.step import step
from hpcpfc_lab.tasks.oracle import Labels
from hpcpfc_lab.tasks.rollout import _episode_mean, _masked_ce
from hpcpfc_lab.tasks.route import n_answers
from hpcpfc_lab.tasks.route import score as route_score
from hpcpfc_lab.tasks.route_episode import decode_cells
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOracle
from hpcpfc_lab.tasks.route_space import SpaceBatch, answer_blocks
from hpcpfc_lab.tasks.route_space import n_answers as space_n_answers
from hpcpfc_lab.tasks.route_space import score as space_score
from hpcpfc_lab.tasks.route_space_oracle import SpaceOracle


def _is_space(g) -> bool:
    return isinstance(g, SpaceBatch) or bool(getattr(g, "is_space", False))


def answer_heads(mb: RouteMixedBatch) -> list[tuple[int, int, np.ndarray, int]]:
    """The answer heads of a mixed batch: (first class, one past the last class, the episodes that answer on it
    (B,) bool, column). Column 0 is the answer every rule has: the V + 3 item classes for the six rules of
    tasks.route, the rule's own class block for B3 and B4, the dx block for B1; column 1 is B1's second head (dy)."""
    B = mb.B
    old = np.zeros(B, dtype=bool)
    blocks = {}
    for g, sl in zip(mb.groups, mb.slices):
        if _is_space(g):
            for col, blk in enumerate(answer_blocks(g.rule, g.n_items, g.prm)):
                blocks.setdefault((blk.start, blk.stop, col), np.zeros(B, dtype=bool))[sl] = True
        else:
            old[sl] = True
    heads = [(0, n_answers(mb.n_items), old, 0)] if old.any() else []
    return heads + [(lo, hi, rows, col) for (lo, hi, col), rows in blocks.items()]


def only_items(heads: list) -> bool:
    """Whether every episode answers on the V + 3 item classes (a batch of the six old rules)."""
    return len(heads) == 1 and bool(heads[0][2].all()) and heads[0][0] == 0 and heads[0][3] == 0


class RouteGroupOracles:
    """One scripted controller per group of a mixed batch; labels and observations on the full batch."""

    def __init__(self, mb: RouteMixedBatch, model, cp: ControllerParams = ControllerParams()):
        self.mb = mb
        self.slices = mb.slices
        # a batch class may name its own controller (tasks.route_grid.GridBatch.oracle_cls); RouteOracle otherwise
        self.oracles = [SpaceOracle(g, model, cp) if _is_space(g)
                        else getattr(g, "oracle_cls", RouteOracle)(g, model, cp) for g in mb.groups]

    @torch.no_grad()
    def label(self, t: int, st) -> Labels:
        """Labels of step t from the state st after step t - 1: stay / no cue / no answer outside a group's query
        phase and on its padding steps. The controllers get the five readouts PFC reads and nothing else."""
        B = self.mb.B
        lab = Labels(cmd=np.full(B, STAY), cue=np.zeros(B, dtype=np.int64), cue_used=np.zeros(B, dtype=bool),
                     answer=np.full(B, -1), answer2=np.full(B, -1), ctx=np.full(B, -1), w=np.full(B, -1))
        has_ctx = False
        has_w = False
        for sl, orc in zip(self.slices, self.oracles):
            g = orc.batch
            if t < g.t_query or t >= g.T:
                continue
            got = orc.label(t, SimpleNamespace(
                x_perc=st.x_perc[sl], x_rec=st.x_rec[sl], blank=st.blank[sl],
                blank_strict=None if st.blank_strict is None else st.blank_strict[sl],
                v_in=st.v_in[sl], v_out=st.v_out[sl],
            ))
            lab.cmd[sl], lab.cue[sl], lab.cue_used[sl], lab.answer[sl] = got.cmd, got.cue, got.cue_used, got.answer
            if got.answer2 is not None:         # B1's second head; -1 everywhere else
                lab.answer2[sl] = got.answer2
            if got.ctx is not None:
                lab.ctx[sl] = got.ctx
                has_ctx = True
            if got.w is not None:
                lab.w[sl] = got.w
                has_w = True
        if not has_ctx:
            lab.ctx = None
        if not has_w:
            lab.w = None
        return lab

    @torch.no_grad()
    def observe(self, t: int, out) -> None:
        for sl, orc in zip(self.slices, self.oracles):
            if orc.batch.t_act <= t < orc.batch.T:
                orc.observe(t, SimpleNamespace(
                    cmd=out.cmd[sl], cue=out.cue[sl],
                    wrote=None if getattr(out, "wrote", None) is None else out.wrote[sl],
                ))


class RouteMixedOraclePFC:
    """The scripted controllers in PFC's place on a mixed batch: their labels as logits scale * one-hot; all-zero
    answer logits where a controller gives no answer. scale 1: tasks.route_oracle.RouteOraclePFC on every group;
    a large scale: a "perfect imitation" PFC whose cross-entropies against the labels are ~0."""

    n_neurons = 0

    def __init__(self, model, mb: RouteMixedBatch, scale: float = 1.0, cp: ControllerParams = ControllerParams()):
        self.model, self.mb, self.scale = model, mb, float(scale)
        self.go = RouteGroupOracles(mb, model, cp)
        self.n_ans = max([n_answers(mb.n_items)] + [space_n_answers(g.n_items, g.prm) for g in mb.groups
                                                    if _is_space(g)])

    def __call__(self, st, inp) -> PFCOut:
        dt, dev = st.g.dtype, st.g.device
        lab = self.go.label(inp.t, st)
        oh = lambda idx, n: self.scale * onehot_logits(torch.as_tensor(idx, device=dev), n, dtype=dt)
        a = torch.as_tensor(lab.answer, device=dev)
        y = torch.where((a >= 0).unsqueeze(-1), oh(a.clamp(min=0), self.n_ans),
                        torch.zeros(len(lab.answer), self.n_ans, dtype=dt, device=dev))
        if (lab.answer2 >= 0).any():            # B1: a second answer class at the same step
            a2 = torch.as_tensor(lab.answer2, device=dev)
            y = y + torch.where((a2 >= 0).unsqueeze(-1), oh(a2.clamp(min=0), self.n_ans), torch.zeros_like(y))
        ctx_l = None
        if lab.ctx is not None:
            c = torch.as_tensor(lab.ctx, device=dev)
            ctx_l = torch.where((c >= 0).unsqueeze(-1), oh(c.clamp(min=0), 2),
                                torch.zeros(len(lab.ctx), 2, dtype=dt, device=dev))
        w_l = None
        if lab.w is not None:
            wt = torch.as_tensor(lab.w, device=dev)
            w_l = torch.where((wt >= 0).unsqueeze(-1), oh(wt.clamp(min=0), 2),
                              torch.zeros(len(lab.w), 2, dtype=dt, device=dev))
        return PFCOut(oh(lab.cmd, N_COMMANDS), oh(lab.cue, self.model.cortex.n_vocab), y,
                      w_logits=w_l, ctx_logits=ctx_l)

    def observe(self, t: int, out) -> None:
        self.go.observe(t, out)


HPC_GRADS = ("answer_open", "answer_closed", "all", "none")


class SplitGradPFC:
    """A GRU PFC with two gradient paths for the same forward values (module docstring, "Gradient paths").

    Two chains of the hidden state run side by side with identical values:
        full   z_t = GRU(z_{t-1}, readouts)             the readouts keep their gradient (through HPC)
        cut    z'_t = GRU(z'_{t-1}, readouts.detach())  the readouts are constants
    The answer comes from the full chain, so the answer loss goes back through HPC; the imitation loss is taken on
    the cut chain's command and cue logits, so it reaches the parameters through PFC alone. answer_path says which
    logits give the executed command and cue (the values are the same):
        "open"    the cut chain's: the answer loss reaches every earlier command and cue through HPC and stops there
                  (PFCOut.cmd_logits and cue_logits are the cut chain's, also for the imitation loss)
        "closed"  the full chain's: the answer loss goes on from each command into the readouts before it, around the
                  loop PFC -> HPC -> PFC (the imitation loss's logits are PFCOut.imit_cmd_logits, imit_cue_logits)
    One noise draw per step serves both chains, so the random numbers and every value are those of the plain GRUPFC.
    The cut chain's state is kept here and starts again whenever a state without z comes in (the first step of a
    rollout)."""

    n_neurons = 0

    def __init__(self, pfc, answer_path: str = "open"):
        if answer_path not in ("open", "closed"):
            raise ValueError(f"unknown answer_path {answer_path!r}; expected 'open' or 'closed'")
        self.pfc = pfc
        self.answer_path = answer_path
        self.n_neurons = pfc.n_neurons
        self._z_cut = None

    def __call__(self, st, inp) -> PFCOut:
        import dataclasses

        pfc, cfg = self.pfc, self.pfc.cfg
        det = lambda a: None if a is None else a.detach()
        st_cut = dataclasses.replace(st, x_perc=det(st.x_perc), x_rec=det(st.x_rec), r=det(st.r), n=det(st.n),
                                     blank=det(st.blank), blank_strict=det(st.blank_strict),
                                     v_in=det(st.v_in), v_out=det(st.v_out))
        x, x_cut = pfc.read(st, inp), pfc.read(st_cut, inp)
        zeros = x.new_zeros(x.shape[0], cfg.n_z)
        z_prev = st.z if st.z is not None else zeros
        z_cut_prev = self._z_cut if (st.z is not None and self._z_cut is not None) else zeros
        z, z_cut = pfc.gru(x, z_prev), pfc.gru(x_cut, z_cut_prev)
        if cfg.noise_sigma > 0:
            eps = cfg.noise_sigma * torch.randn_like(z)
            z, z_cut = z + eps, z_cut + eps
        self._z_cut = z_cut
        E_ep = getattr(inp, "E", None)
        cmd_cut, cue_cut = pfc.W_cmd(z_cut), pfc.item_logits(pfc.U_c, z_cut, E_ep)
        ctx_cut = None if getattr(pfc, "W_ctx", None) is None else pfc.W_ctx(z_cut)
        w_cut = None if getattr(pfc, "W_write", None) is None else pfc.W_write(z_cut)
        y = pfc.answer_logits(z, E_ep)
        if self.answer_path == "open":
            return PFCOut(cmd_cut, cue_cut, y, z, w_logits=w_cut, ctx_logits=ctx_cut)
        ctx_full = None if getattr(pfc, "W_ctx", None) is None else pfc.W_ctx(z)
        w_full = None if getattr(pfc, "W_write", None) is None else pfc.W_write(z)
        return PFCOut(pfc.W_cmd(z), pfc.item_logits(pfc.U_c, z, E_ep), y, z, w_logits=w_full, ctx_logits=ctx_full,
                      imit_cmd_logits=cmd_cut, imit_cue_logits=cue_cut, imit_ctx_logits=ctx_cut, imit_w_logits=w_cut)


def gradient_pfc(pfc, hpc_grad: str):
    """PFC as the rollout of a training step takes it, for a gradient path of HPC_GRADS ("none" also needs
    rollout(hard=True))."""
    if hpc_grad not in HPC_GRADS:
        raise ValueError(f"unknown hpc_grad {hpc_grad!r}; expected one of {HPC_GRADS}")
    if hpc_grad in ("all", "none"):
        return pfc
    return SplitGradPFC(pfc, "open" if hpc_grad == "answer_open" else "closed")


class ForcedPFC:
    """PFC with the executed command and cue of some rows replaced by given labels (module docstring, "Teacher
    forcing"). set(cmd, cue, rows_cmd, rows_cue) before a step gives that step's labels and the rows they replace
    ((B,) arrays); the replaced logits are constant one-hots, and PFC's own logits go out as the imitation loss's."""

    def __init__(self, pfc):
        self.pfc = pfc
        self.n_neurons = getattr(pfc, "n_neurons", 0)
        self._lab = None

    def set(self, cmd: np.ndarray, cue: np.ndarray, rows_cmd: np.ndarray, rows_cue: np.ndarray,
            ctx: np.ndarray | None = None, rows_ctx: np.ndarray | None = None,
            w: np.ndarray | None = None, rows_w: np.ndarray | None = None) -> None:
        self._lab = (cmd, cue, rows_cmd, rows_cue, ctx, rows_ctx, w, rows_w)

    def __call__(self, st, inp) -> PFCOut:
        out = self.pfc(st, inp)
        if self._lab is None:
            return out
        cmd, cue, rows_cmd, rows_cue, ctx, rows_ctx, w, rows_w = self._lab
        self._lab = None
        has_ctx = ctx is not None and rows_ctx is not None and bool(rows_ctx.any()) and out.ctx_logits is not None
        has_w = w is not None and rows_w is not None and bool(rows_w.any()) and out.w_logits is not None
        if not (rows_cmd.any() or rows_cue.any() or has_ctx or has_w):
            return out
        dt, dev = out.cmd_logits.dtype, out.cmd_logits.device
        ten = lambda a, d: torch.as_tensor(a, dtype=d, device=dev)
        own_cmd = out.cmd_logits if out.imit_cmd_logits is None else out.imit_cmd_logits
        own_cue = out.cue_logits if out.imit_cue_logits is None else out.imit_cue_logits
        own_ctx = out.ctx_logits if out.imit_ctx_logits is None else out.imit_ctx_logits
        own_w = out.w_logits if out.imit_w_logits is None else out.imit_w_logits
        f_cmd = onehot_logits(ten(cmd, torch.long), out.cmd_logits.shape[-1], dtype=dt)
        f_cue = onehot_logits(ten(cue, torch.long), out.cue_logits.shape[-1], dtype=dt)
        exec_ctx = out.ctx_logits
        if has_ctx:
            f_ctx = onehot_logits(ten(np.maximum(ctx, 0), torch.long), 2, dtype=dt)
            exec_ctx = torch.where(ten(rows_ctx, torch.bool).unsqueeze(-1), f_ctx, out.ctx_logits)
        exec_w = out.w_logits
        if has_w:
            f_w = onehot_logits(ten(np.maximum(w, 0), torch.long), 2, dtype=dt)
            exec_w = torch.where(ten(rows_w, torch.bool).unsqueeze(-1), f_w, out.w_logits)
        return PFCOut(torch.where(ten(rows_cmd, torch.bool).unsqueeze(-1), f_cmd, out.cmd_logits),
                      torch.where(ten(rows_cue, torch.bool).unsqueeze(-1), f_cue, out.cue_logits), out.y, out.z,
                      w_logits=exec_w, ctx_logits=exec_ctx, imit_cmd_logits=own_cmd, imit_cue_logits=own_cue,
                      imit_ctx_logits=own_ctx, imit_w_logits=own_w)

    def observe(self, t: int, out) -> None:
        inner = getattr(self.pfc, "observe", None)
        if inner is not None:
            inner(t, out)


@dataclass
class RouteRollout:
    """One pass over a mixed batch. Logits are tensors (T, B, ...) in the autograd graph; the rest is numpy (T, B)."""

    cmd_logits: torch.Tensor     # the logits the imitation loss is taken on (module docstring, "Gradient paths")
    cue_logits: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor | None
    cmd: np.ndarray          # executed command
    cue: np.ndarray          # executed cue
    pred: np.ndarray         # answer given (argmax over the V + 3 classes), -1 where the answer logits are all zero
    blank: np.ndarray        # null weight a_0 of the query by position after each step
    lab_cmd: np.ndarray | None = None
    lab_cue: np.ndarray | None = None
    lab_cue_used: np.ndarray | None = None
    lab_answer: np.ndarray | None = None     # the controller's answer, -1 where it gives none
    force: np.ndarray | None = None          # (B,) bool: the episodes that executed the controller's labels
    pos: np.ndarray | None = None            # (T, B, 2) lattice point nearest to MEC's state (record_pos only)
    oracles: RouteGroupOracles | None = None
    # batches with groups of B1, B3, B4 (v3-M4); None for the six old rules alone, whose y is (T, B, V + 3)
    heads: list | None = None                # answer_heads(mb); y then holds every answer logit of PFC
    pred2: np.ndarray | None = None          # (T, B) answer given on B1's second head, -1 elsewhere
    lab_answer2: np.ndarray | None = None    # (T, B) the controller's second answer (B1's dy), -1 elsewhere
    # active PFC -> CA1 context selection (v3.5 context_source = "pfc"); None elsewhere
    ctx_logits: torch.Tensor | None = None
    ctx: np.ndarray | None = None            # (T, B) executed context slot (0=E1, 1=E2), -1 where unused
    lab_ctx: np.ndarray | None = None        # (T, B) target context slot (0=E1, 1=E2), -1 where unlabelled
    # PFC write gate (v3.5 pfc_write = True); None elsewhere
    w_logits: torch.Tensor | None = None
    wrote: np.ndarray | None = None          # (T, B) bool: executed step-2b writes
    lab_w: np.ndarray | None = None          # (T, B) int64 write gate labels (0/1), -1 unlabelled


def rollout(model, pfc, mb: RouteMixedBatch, labels: bool = True, cp: ControllerParams = ControllerParams(),
            record_pos: bool = False, hard: bool = False, force: np.ndarray | None = None) -> RouteRollout:
    """Run every step of mb with PFC's own choices; with labels, the controllers label each step (DAgger).
    record_pos decodes MEC's position after every step (slow; for figures and checks). hard: the executed commands
    and cues are one-hots without the straight-through gradient (StepInput.hard), so nothing goes back through HPC.
    force: (B,) bool, the episodes that execute the controller's labels (module docstring, "Teacher forcing")."""
    import dataclasses

    dt = model.cfg.torch_dtype
    dev = model.cortex.E.device
    env0 = None if mb.env is None else torch.as_tensor(mb.env[0], dtype=torch.long, device=dev)
    st = model.init_state(mb.start, env=env0)
    hard_rows = torch.ones(mb.B, dtype=torch.bool, device=dev) if hard else None
    go = RouteGroupOracles(mb, model, cp) if labels else None
    if force is not None and bool(np.any(force)):
        if go is None:
            raise ValueError("teacher forcing needs the labels")
        force = np.asarray(force, dtype=bool)
        pfc = ForcedPFC(pfc)
    else:
        force = None
    T, B = mb.T, mb.B
    n_cls = n_answers(mb.n_items)
    heads = answer_heads(mb)
    plain = only_items(heads)               # the six old rules alone: the V + 3 item logits, as before v3-M4
    observe = getattr(pfc, "observe", None)
    cmd_l, cue_l, y_l, z_l, ctx_l, w_l = [], [], [], [], [], []
    rec = {k: np.zeros((T, B), dtype=np.int64) for k in ("cmd", "cue", "pred")}
    ctx_rec = np.full((T, B), -1, dtype=np.int64)
    has_ctx_exec = False
    wrote_rec = np.zeros((T, B), dtype=bool)
    has_wrote = False
    pred2 = None if plain else np.full((T, B), -1)
    blank = np.zeros((T, B))
    pos = np.zeros((T, B, 2), dtype=np.int64) if record_pos else None
    lab = {k: [] for k in ("cmd", "cue", "cue_used", "answer", "answer2")}
    lab_ctx_l = []
    has_lab_ctx = False
    lab_w_l = []
    has_lab_w = False
    for t in range(T):
        if go is not None:
            got = go.label(t, st)
            for k in lab:
                lab[k].append(getattr(got, k))
            if got.ctx is not None:
                has_lab_ctx = True
                lab_ctx_l.append(got.ctx)
            else:
                lab_ctx_l.append(np.full(B, -1, dtype=np.int64))
            if got.w is not None:
                has_lab_w = True
                lab_w_l.append(got.w)
            else:
                lab_w_l.append(np.full(B, -1, dtype=np.int64))
            if force is not None:
                rows = force & mb.act[t]
                rows_ctx = (force & mb.query[t] & (got.ctx >= 0)) if got.ctx is not None else None
                rows_w = (rows & (got.w >= 0)) if got.w is not None else None
                pfc.set(got.cmd, got.cue, rows, rows & got.cue_used,
                        ctx=got.ctx, rows_ctx=rows_ctx, w=got.w, rows_w=rows_w)
        inp = mb.step_input(t, dt, dev)
        st, out = step(model, pfc, st, dataclasses.replace(inp, hard=hard_rows) if hard else inp)
        if observe is not None:
            observe(t, out)
        if go is not None:
            go.observe(t, out)
        p = out.pfc             # the imitation loss's logits: the cut chain's if PFC gives them (SplitGradPFC)
        cmd_l.append(p.cmd_logits if p.imit_cmd_logits is None else p.imit_cmd_logits)
        cue_l.append(p.cue_logits if p.imit_cue_logits is None else p.imit_cue_logits)
        if p.ctx_logits is not None or p.imit_ctx_logits is not None:
            ctx_l.append(p.ctx_logits if p.imit_ctx_logits is None else p.imit_ctx_logits)
        if p.w_logits is not None or p.imit_w_logits is not None:
            w_l.append(p.w_logits if p.imit_w_logits is None else p.imit_w_logits)
        y_l.append(p.y[:, :n_cls] if plain else p.y)
        if p.z is not None:
            z_l.append(p.z)
        with torch.no_grad():
            rec["cmd"][t] = out.cmd.argmax(dim=-1).cpu().numpy()
            rec["cue"][t] = out.cue.argmax(dim=-1).cpu().numpy()
            if out.ctx is not None:
                has_ctx_exec = True
                ctx_rec[t] = out.ctx.argmax(dim=-1).cpu().numpy()
            if getattr(out, "wrote", None) is not None:
                has_wrote = True
                wrote_rec[t] = out.wrote.cpu().numpy()
            if plain:
                y = p.y[:, :n_cls]
                rec["pred"][t] = torch.where((y != 0).any(dim=-1), y.argmax(dim=-1), -1).cpu().numpy()
            else:                           # each episode's answer within its own class block(s)
                given = np.full((B, 2), -1)
                for lo, hi, rows, col in heads:
                    part = p.y[:, lo:hi]
                    got = torch.where((part != 0).any(dim=-1), part.argmax(dim=-1) + lo, -1).cpu().numpy()
                    given[rows, col] = got[rows]
                rec["pred"][t], pred2[t] = given[:, 0], given[:, 1]
            blank[t] = st.blank.cpu().numpy()
            if record_pos:
                pos[t] = decode_cells(model, st.g)
    stack = lambda xs: np.stack(xs) if xs else None
    return RouteRollout(cmd_logits=torch.stack(cmd_l), cue_logits=torch.stack(cue_l), y=torch.stack(y_l),
                        z=torch.stack(z_l) if z_l else None, cmd=rec["cmd"], cue=rec["cue"], pred=rec["pred"],
                        blank=blank, lab_cmd=stack(lab["cmd"]), lab_cue=stack(lab["cue"]),
                        lab_cue_used=stack(lab["cue_used"]), lab_answer=stack(lab["answer"]), pos=pos, oracles=go,
                        force=force, heads=None if plain else heads, pred2=pred2,
                        lab_answer2=None if plain else stack(lab["answer2"]),
                        ctx_logits=torch.stack(ctx_l) if len(ctx_l) == T else None,
                        ctx=ctx_rec if has_ctx_exec else None,
                        lab_ctx=stack(lab_ctx_l) if has_lab_ctx else None,
                        w_logits=torch.stack(w_l) if len(w_l) == T else None,
                        wrote=wrote_rec if has_wrote else None,
                        lab_w=stack(lab_w_l) if has_lab_w else None)


def loss_masks(ro: RouteRollout, mb: RouteMixedBatch) -> dict[str, np.ndarray]:
    """The steps (T, B) each labelled term of the loss is taken on (module docstring)."""
    if ro.lab_cmd is None:
        raise ValueError("the rollout has no labels")
    cmd = mb.act & mb.valid
    out = {"cmd": cmd, "cue": cmd & ro.lab_cue_used, "answer": (ro.lab_answer >= 0) & mb.valid}
    if ro.lab_ctx is not None:
        out["ctx"] = (ro.lab_ctx >= 0) & mb.query & mb.valid
    if ro.lab_w is not None:
        out["w"] = (ro.lab_w >= 0) & cmd
    return out


def episode_losses(ro: RouteRollout, mb: RouteMixedBatch) -> dict[str, tuple[torch.Tensor, np.ndarray]]:
    """Per-episode loss terms: name -> ((B,) tensor, (B,) bool "the episode has the term")."""
    m = loss_masks(ro, mb)
    if ro.heads is None:
        answer = _masked_ce(ro.y, ro.lab_answer, m["answer"])
    else:                                   # per answer head, within its class block (module docstring, v3-M4)
        answer = None
        for lo, hi, rows, col in ro.heads:
            lab = ro.lab_answer if col == 0 else ro.lab_answer2
            ce = _masked_ce(ro.y[..., lo:hi], lab - lo, m["answer"] & rows[None, :] & (lab >= 0))
            answer = ce if answer is None else answer + ce
    out = {"answer": _episode_mean(answer, m["answer"]),
           "cmd": _episode_mean(_masked_ce(ro.cmd_logits, ro.lab_cmd, m["cmd"]), m["cmd"]),
           "cue": _episode_mean(_masked_ce(ro.cue_logits, ro.lab_cue, m["cue"]), m["cue"])}
    if ro.ctx_logits is not None and ro.lab_ctx is not None:
        out["ctx"] = _episode_mean(_masked_ce(ro.ctx_logits, ro.lab_ctx, m["ctx"]), m["ctx"])
    if ro.w_logits is not None and ro.lab_w is not None:
        mw = m["w"]
        w_ce = _masked_ce(ro.w_logits, ro.lab_w, mw)
        pos = mw & (ro.lab_w == 1)
        neg = mw & (ro.lab_w == 0)
        if pos.any() and neg.any():
            per_p, has_p = _episode_mean(w_ce, pos)
            per_n, has_n = _episode_mean(w_ce, neg)
            both = torch.as_tensor(has_p & has_n, device=per_p.device)
            only_p = torch.as_tensor(has_p, device=per_p.device)
            per_w = torch.where(both, 0.5 * (per_p + per_n), torch.where(only_p, per_p, per_n))
            out["w"] = (per_w, has_p | has_n)
        else:
            out["w"] = _episode_mean(w_ce, mw)
    if ro.z is not None:
        out["activity"] = _episode_mean((ro.z ** 2).sum(dim=-1), mb.valid)
    return out


def losses(ro: RouteRollout, mb: RouteMixedBatch, lambda_aux: float, lambda_z: float,
           lambda_ctx: float | None = None, lambda_w: float | None = None) -> dict[str, torch.Tensor]:
    """The batch loss terms of the module docstring (tensors; 'total' is the training loss)."""
    zero = ro.y.sum() * 0
    out = {}
    for name, (per_ep, has) in episode_losses(ro, mb).items():
        out[name] = per_ep[torch.as_tensor(has, device=per_ep.device)].mean() if has.any() else zero
    for name in ("answer", "cmd", "cue", "activity"):
        out.setdefault(name, zero)
    total = out["answer"] + lambda_aux * (out["cmd"] + out["cue"]) + lambda_z * out["activity"]
    if "ctx" in out:
        w_ctx = lambda_aux if lambda_ctx is None else float(lambda_ctx)
        total = total + w_ctx * out["ctx"]
    if "w" in out:
        w_wt = lambda_aux if lambda_w is None else float(lambda_w)
        total = total + w_wt * out["w"]
    out["total"] = total
    return out


def score(ro: RouteRollout, mb: RouteMixedBatch) -> dict:
    """Each group scored by tasks.route.score on its own steps, on the full batch:

    episode_correct, lenient_correct (B,) bool; answer_step, n_given (B,); episode_acc, lenient_acc; with labels
    also cmd_agree, cue_agree, answer_agree: the fraction of the labelled steps (loss_masks) on which PFC's executed
    command / cue / given answer equals the controller's (None where there is no such step)."""
    B = mb.B
    correct = np.zeros(B, dtype=bool)
    lenient = np.zeros(B, dtype=bool)
    answer_step = np.full(B, -1)
    n_given = np.zeros(B, dtype=np.int64)
    for g, sl in zip(mb.groups, mb.slices):
        if _is_space(g):
            sc = space_score(g, ro.cmd[:g.T, sl], np.stack([ro.pred[:g.T, sl], ro.pred2[:g.T, sl]], axis=-1))
            correct[sl] = lenient[sl] = sc["episode_correct"]
            answer_step[sl], n_given[sl] = sc["answer_step"], sc["answer_step"] >= 0
            continue
        if hasattr(g, "score_run"):
            sc = g.score_run(ro.cmd[:g.T, sl], ro.cue[:g.T, sl], ro.pred[:g.T, sl],
                             None if ro.wrote is None else ro.wrote[:g.T, sl])
            correct[sl], lenient[sl] = sc["episode_correct"], sc["lenient_correct"]
            answer_step[sl], n_given[sl] = sc["answer_step"], sc["n_given"]
            continue
        sc = route_score(g, ro.cmd[:g.T, sl], ro.pred[:g.T, sl])
        correct[sl], lenient[sl] = sc["episode_correct"], sc["lenient_correct"]
        answer_step[sl], n_given[sl] = sc["answer_step"], sc["n_given"]
    out = {"episode_correct": correct, "lenient_correct": lenient, "answer_step": answer_step, "n_given": n_given,
           "episode_acc": float(correct.mean()), "lenient_acc": float(lenient.mean())}
    if ro.lab_cmd is not None:
        m = loss_masks(ro, mb)
        frac = lambda same, mask: float(same[mask].mean()) if mask.any() else None
        with torch.no_grad():       # PFC's own choice (the argmax of the loss's logits; on forced rows not executed)
            own_cmd = ro.cmd_logits.argmax(dim=-1).cpu().numpy()
            own_cue = ro.cue_logits.argmax(dim=-1).cpu().numpy()
        out["cmd_agree"] = frac(own_cmd == ro.lab_cmd, m["cmd"])
        out["cue_agree"] = frac(own_cue == ro.lab_cue, m["cue"])
        if ro.ctx_logits is not None and ro.lab_ctx is not None:
            with torch.no_grad():
                own_ctx = ro.ctx_logits.argmax(dim=-1).cpu().numpy()
            out["ctx_agree"] = frac(own_ctx == ro.lab_ctx, m["ctx"])
        if ro.w_logits is not None and ro.lab_w is not None:
            with torch.no_grad():
                own_w = ro.w_logits.argmax(dim=-1).cpu().numpy()
            mw = m["w"]
            out["w_agree"] = frac(own_w == ro.lab_w, mw)
            pos = mw & (ro.lab_w == 1)
            neg = mw & (ro.lab_w == 0)
            out["w_recall"] = frac(own_w == 1, pos)
            out["false_write_rate"] = frac(own_w == 1, neg)
        same = ro.pred == ro.lab_answer
        if ro.lab_answer2 is not None:      # B1: both heads
            same = same & ((ro.lab_answer2 < 0) | (ro.pred2 == ro.lab_answer2))
        out["answer_agree"] = frac(same, m["answer"])
        if ro.force is not None:    # the episodes PFC drove itself, apart
            own = ~ro.force
            out["own_episode_acc"] = float(correct[own].mean()) if own.any() else None
    return out
