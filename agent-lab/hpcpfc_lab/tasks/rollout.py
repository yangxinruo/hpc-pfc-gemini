"""Running a mixed batch through step() with DAgger labels, the M2 loss, and scoring (model spec 8).

rollout() starts every episode with cleared fast weights and z = 0 and executes PFC's own hard choices at every
step. With labels on, the oracle of each group (tasks.oracle.SeqOracle) labels step t from the state PFC reads at
step t (the state after step t - 1), before the step runs, and then observes the command and cue that were executed:
after a mistake the labels say how to recover from where the model actually is (DAgger-style).

Loss of one batch (each episode weighs the same, whatever its length):

    L = mean_b CE_ans(b) + lambda_aux [mean_b CE_cmd(b) + mean_b' CE_cue(b')] + lambda_z mean_b |z|^2(b)

    CE_ans(b)   mean over b's scored steps of the cross-entropy of the answer logits, illegal classes masked
    CE_cmd(b)   mean over b's query steps of the cross-entropy against the oracle's command (rules in AUX_RULES)
    CE_cue(b)   mean over b's steps where the oracle's cue is used (Labels.cue_used); b' runs over the episodes
                that have such steps (A5 needs no jump unless PFC errs); over MixedBatch.cue_legal's classes if set
    |z|^2(b)    mean over b's steps of the squared norm of z_t

A4 gets the answer term only. Padding steps (MixedBatch.valid False) count nowhere.

Stage B (M3 training): room groups (tasks.room.RoomBatch) are labelled by tasks.room_oracle.RoomOracle. B1 has two
answer heads (dx, dy; MixedBatch.target2 / legal2): CE_ans(b) then adds the mean CE of the second head, and an
episode is right only when both heads are.

M2e: A4's commands and cues are trained by REINFORCE (tasks.reinforce). On its rows (MixedBatch.rl) the executed
choices carry no straight-through gradient, so its answer term trains the answer head, the GRU and the readers but
not the commands and cues; rollout(sample=True) draws those rows' choices from PFC's softmax on query steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from hpcpfc_lab.model.mec import N_COMMANDS, STAY
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.model.step import step
from hpcpfc_lab.tasks.mixed import MixedBatch
from hpcpfc_lab.tasks.oracle import Labels, SeqOracle, positions
from hpcpfc_lab.tasks.room import RoomBatch
from hpcpfc_lab.tasks.room_oracle import RoomOracle


class GroupOracles:
    """One oracle per group of a mixed batch (SeqOracle, RoomOracle for room groups); labels and observations on the
    full batch."""

    def __init__(self, mb: MixedBatch, model, scan_threshold: float | None = None):
        self.mb = mb
        self.slices = mb.slices
        self.E = None if mb.E is None else torch.as_tensor(mb.E, dtype=model.cfg.torch_dtype,
                                                            device=model.cortex.E.device)
        self.oracles = [RoomOracle(g, model) if isinstance(g, RoomBatch) else SeqOracle(g, model, s or "compare",
                                                                                        scan_threshold)
                        for g, s in zip(mb.groups, mb.strategies)]

    def label(self, t: int, st) -> Labels:
        """Labels of step t from the state st after step t - 1 (stay / no cue / no answer outside the query phase)."""
        B = self.mb.B
        lab = Labels(cmd=np.full(B, STAY), cue=np.zeros(B, dtype=np.int64), cue_used=np.zeros(B, dtype=bool),
                     answer=np.full(B, -1), answer2=None if self.mb.target2 is None else np.full(B, -1))
        for sl, orc in zip(self.slices, self.oracles):
            E = None if self.E is None else self.E[sl]
            if isinstance(orc, RoomOracle):
                got = orc.label(t, SimpleNamespace(g=st.g[sl], x_rec=st.x_rec[sl], x_perc=st.x_perc[sl]), E)
            else:
                got = orc.label(t, SimpleNamespace(g=st.g[sl], x_rec=st.x_rec[sl], n=st.n[sl], E=E))
            if got is None:
                continue
            lab.cmd[sl], lab.cue[sl], lab.cue_used[sl] = got.cmd, got.cue, got.cue_used
            if isinstance(orc, RoomOracle):
                lab.answer[sl], lab.answer2[sl] = got.answer[:, 0], got.answer[:, 1]
            else:
                lab.answer[sl] = got.answer
        return lab

    def observe(self, t: int, out) -> None:
        for sl, orc in zip(self.slices, self.oracles):
            orc.observe(t, SimpleNamespace(cmd=out.cmd[sl], cue=out.cue[sl]))


class MixedOraclePFC:
    """The oracles in PFC's place on a mixed batch: their labels as logits scale * one-hot; answer logits all zero
    where an oracle has no answer. scale 1: the M1 OraclePFC; a large scale: a "perfect imitation" PFC whose
    cross-entropies against the labels are ~0."""

    n_neurons = 0

    def __init__(self, model, mb: MixedBatch, scale: float = 1.0, scan_threshold: float | None = None):
        self.model, self.mb, self.scale = model, mb, float(scale)
        self.go = GroupOracles(mb, model, scan_threshold)
        self.n_ans = mb.legal.shape[1]

    def __call__(self, st, inp) -> PFCOut:
        dt, dev = st.g.dtype, st.g.device
        lab = self.go.label(inp.t, st)
        oh = lambda idx, n: self.scale * onehot_logits(torch.as_tensor(idx, device=dev), n, dtype=dt)
        y = torch.zeros(len(lab.answer), self.n_ans, dtype=dt, device=dev)
        for ans in (lab.answer, lab.answer2):
            if ans is None:
                continue
            a = torch.as_tensor(ans, device=dev)
            y = y + torch.where((a >= 0).unsqueeze(-1), oh(a.clamp(min=0), self.n_ans), torch.zeros_like(y))
        return PFCOut(oh(lab.cmd, N_COMMANDS), oh(lab.cue, self.model.cortex.n_vocab), y)

    def observe(self, t: int, out) -> None:
        self.go.observe(t, out)


@dataclass
class Rollout:
    """One pass over a mixed batch. Logits are tensors (T, B, ...) in the autograd graph; the rest is numpy (T, B)."""

    cmd_logits: torch.Tensor
    cue_logits: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor | None
    cmd: np.ndarray          # executed command
    cue: np.ndarray          # executed cue
    pos: np.ndarray          # (T, B, 2) MEC position after each step
    n: np.ndarray            # CA1 mismatch after each step
    pred: np.ndarray         # answer (argmax over the legal classes), -1 where the answer logits are all zero
    lab_cmd: np.ndarray | None = None
    lab_cue: np.ndarray | None = None
    lab_cue_used: np.ndarray | None = None
    pred2: np.ndarray | None = None   # second answer head (MixedBatch.legal2), -1 where none
    nu: np.ndarray | None = None      # (T, B) address novelty read at each step (model with blank_tau), else None


def rollout(model, pfc, mb: MixedBatch, labels: bool = True, scan_threshold: float | None = None,
            sample: bool = False) -> Rollout:
    """Run every step of mb with PFC's own choices; with labels, the oracles label each step (DAgger).
    sample: mb.rl's rows draw their commands and cues from PFC's softmax on query steps (else the argmax)."""
    dt = model.cfg.torch_dtype
    dev = model.cortex.E.device
    st = model.init_state(mb.start)
    go = GroupOracles(mb, model, scan_threshold) if labels else None
    legal = torch.as_tensor(mb.legal, device=dev)
    legal2 = None if mb.legal2 is None else torch.as_tensor(mb.legal2, device=dev)
    has2 = None if legal2 is None else legal2.any(dim=-1)
    T, B = mb.T, mb.B
    observe = getattr(pfc, "observe", None)
    cmd_l, cue_l, y_l, z_l = [], [], [], []
    rec = {k: np.zeros((T, B), dtype=np.int64) for k in ("cmd", "cue", "pred")}
    pos = np.zeros((T, B, 2), dtype=np.int64)
    n = np.zeros((T, B))
    pred2 = None if legal2 is None else np.full((T, B), -1)
    nu = np.zeros((T, B)) if model.cfg.blank_tau is not None else None
    lab = {k: [] for k in ("cmd", "cue", "cue_used")}
    for t in range(T):
        if go is not None:
            got = go.label(t, st)
            lab["cmd"].append(got.cmd)
            lab["cue"].append(got.cue)
            lab["cue_used"].append(got.cue_used)
        st, out = step(model, pfc, st, mb.step_input(t, dt, dev, sample))
        if observe is not None:
            observe(t, out)
        if go is not None:
            go.observe(t, out)
        p = out.pfc
        cmd_l.append(p.cmd_logits)
        cue_l.append(p.cue_logits)
        y_l.append(p.y)
        if p.z is not None:
            z_l.append(p.z)
        rec["cmd"][t] = out.cmd.argmax(dim=-1).cpu().numpy()
        rec["cue"][t] = out.cue.argmax(dim=-1).cpu().numpy()
        with torch.no_grad():
            given = (p.y != 0).any(dim=-1)
            rec["pred"][t] = torch.where(given, p.y.masked_fill(~legal, -torch.inf).argmax(dim=-1), -1).cpu().numpy()
            if legal2 is not None:
                pred2[t] = torch.where(given & has2, p.y.masked_fill(~legal2, -torch.inf).argmax(dim=-1),
                                       -1).cpu().numpy()
        if nu is not None:
            nu[t] = out.nu.cpu().numpy()
        pos[t] = positions(model, st.g)
        n[t] = st.n.detach().cpu().numpy()
    stack = lambda xs: np.stack(xs) if xs else None
    return Rollout(cmd_logits=torch.stack(cmd_l), cue_logits=torch.stack(cue_l), y=torch.stack(y_l),
                   z=torch.stack(z_l) if z_l else None, cmd=rec["cmd"], cue=rec["cue"], pos=pos, n=n,
                   pred=rec["pred"], lab_cmd=stack(lab["cmd"]), lab_cue=stack(lab["cue"]),
                   lab_cue_used=stack(lab["cue_used"]), pred2=pred2, nu=nu)


def _episode_mean(per_step: torch.Tensor, mask: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """Per-episode mean of per_step (T, B) over mask (T, B); returns (B,) and which episodes have mask steps."""
    m = torch.as_tensor(mask, dtype=per_step.dtype, device=per_step.device)
    cnt = m.sum(dim=0)
    has = cnt.cpu().numpy() > 0
    return (per_step * m).sum(dim=0) / cnt.clamp(min=1), has


def _masked_ce(logits: torch.Tensor, target: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    """Cross-entropy (T, B) of logits (T, B, C) against target (T, B), zero where mask is False."""
    tgt = torch.as_tensor(np.where(mask, target, 0), dtype=torch.long, device=logits.device)
    ce = -torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return torch.where(torch.as_tensor(mask, device=logits.device), ce, torch.zeros_like(ce))


def episode_losses(ro: Rollout, mb: MixedBatch) -> dict[str, tuple[torch.Tensor, np.ndarray]]:
    """Per-episode loss terms of the module docstring: name -> ((B,) tensor, (B,) bool "the episode has the term")."""
    legal = torch.as_tensor(mb.legal, device=ro.y.device)
    scored = (mb.target >= 0) & mb.valid
    y = ro.y.masked_fill(~legal.unsqueeze(0), -torch.inf)
    out = {"answer": _episode_mean(_masked_ce(y, mb.target, scored), scored)}
    if mb.target2 is not None:
        scored2 = (mb.target2 >= 0) & mb.valid
        # rows without a second head keep every class (an all -inf row would give NaN gradients through where())
        legal2 = torch.as_tensor(mb.legal2 | ~mb.legal2.any(axis=1, keepdims=True), device=ro.y.device)
        y2 = ro.y.masked_fill(~legal2.unsqueeze(0), -torch.inf)
        a1, has1 = out["answer"]
        a2, has2 = _episode_mean(_masked_ce(y2, mb.target2, scored2), scored2)
        out["answer"] = (a1 + a2, has1 | has2)
    if ro.lab_cmd is not None:
        q = mb.query & mb.valid & mb.aux[None, :]
        out["cmd"] = _episode_mean(_masked_ce(ro.cmd_logits, ro.lab_cmd, q), q)
        c = q & ro.lab_cue_used
        cue_logits = ro.cue_logits
        if mb.cue_legal is not None:
            cue_legal = torch.as_tensor(mb.cue_legal, device=cue_logits.device)
            cue_logits = cue_logits.masked_fill(~cue_legal.unsqueeze(0), -torch.inf)
        out["cue"] = _episode_mean(_masked_ce(cue_logits, ro.lab_cue, c), c)
    if ro.z is not None:
        out["activity"] = _episode_mean((ro.z ** 2).sum(dim=-1), mb.valid)
    return out


def losses(ro: Rollout, mb: MixedBatch, lambda_aux: float, lambda_z: float) -> dict[str, torch.Tensor]:
    """The batch loss terms of the module docstring (tensors; 'total' is the training loss)."""
    zero = ro.y.sum() * 0
    out = {}
    for name, (per_ep, has) in episode_losses(ro, mb).items():
        out[name] = per_ep[torch.as_tensor(has, device=per_ep.device)].mean() if has.any() else zero
    for name in ("answer", "cmd", "cue", "activity"):
        out.setdefault(name, zero)
    out["total"] = out["answer"] + lambda_aux * (out["cmd"] + out["cue"]) + lambda_z * out["activity"]
    return out


def score(ro: Rollout, mb: MixedBatch) -> dict:
    """Per-episode correctness (all scored answers right) and agreement with the labels.

    episode_correct (B,), answer_right (T, B) on scored steps; cmd_agree / cue_agree: fraction of labelled steps
    (aux rules' query steps; cue only where used) on which PFC's executed choice equals the label."""
    scored = (mb.target >= 0) & mb.valid
    right = (ro.pred == mb.target) & scored
    episode_correct = right.sum(axis=0) == scored.sum(axis=0)
    n_right, n_scored = right.sum(), scored.sum()
    if mb.target2 is not None:          # B1: the second head must be right too
        scored2 = (mb.target2 >= 0) & mb.valid
        right2 = (ro.pred2 == mb.target2) & scored2
        episode_correct &= right2.sum(axis=0) == scored2.sum(axis=0)
        n_right, n_scored = n_right + right2.sum(), n_scored + scored2.sum()
    out = {"episode_correct": episode_correct, "episode_acc": float(episode_correct.mean()),
           "answer_acc": float(n_right / max(n_scored, 1))}
    if ro.lab_cmd is not None:
        q = mb.query & mb.valid & mb.aux[None, :]
        c = q & ro.lab_cue_used
        out["cmd_agree"] = float((ro.cmd == ro.lab_cmd)[q].mean()) if q.any() else None
        out["cue_agree"] = float((ro.cue == ro.lab_cue)[c].mean()) if c.any() else None
    return out


def group_scores(mb: MixedBatch, episode_correct: np.ndarray) -> list[dict]:
    """Episode accuracy of each group, with its rule, L, D and A4 strategy."""
    return [{"rule": g.rule, "strategy": s, "L": g.L, "D": g.D, "n": g.B,
             "episode_acc": float(episode_correct[sl].mean())}
            for g, s, sl in zip(mb.groups, mb.strategies, mb.slices)]
