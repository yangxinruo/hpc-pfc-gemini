"""Running a batch of room episodes (stage B) through model.step.step() and scoring the answers.

run_room() starts MEC on each room's study start with cleared fast weights, feeds the batch's step inputs (with the
episodes' own embedding E if given: variant resample_items), and calls pfc.observe(t, out) after every step if PFC
has one. The answer at a step is, per answer head of the rule (tasks.room.answer_blocks), the argmax of PFC's answer
logits within that head's classes, or -1 where the logits are all zero (no answer given).

Beyond the stage-A record it keeps, for the "unwritten address" question (docs/PLAN.md open items), whether MEC is
inside the room and the address novelty nu(h) = delta h^T P h / |h|^2 of each step's address, P the RLS matrix of
W_sh (model spec 6.3; a diagnostic, PFC does not read it).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.step import step
from hpcpfc_lab.tasks.oracle import positions
from hpcpfc_lab.tasks.room import RoomBatch, answer_blocks


@dataclass
class RoomRecord:
    pos: np.ndarray        # (T, B, 2) MEC position after each step
    cmd: np.ndarray        # (T, B) executed command index (meaningful where no real move)
    cue: np.ndarray        # (T, B) executed cue
    n: np.ndarray          # (T, B) CA1 mismatch
    nu: np.ndarray | None  # (T, B) address novelty of the step's address (RLS only), read before the step's write
    in_room: np.ndarray    # (T, B) bool, MEC inside the room
    pred: np.ndarray       # (T, B, 2) answer given at each step per head, -1 none


def address_novelty(model, st, h: torch.Tensor) -> torch.Tensor | None:
    """nu(h) = delta h^T P h / |h|^2 with the RLS matrix P of st.W_sh (None for the Hebbian rule)."""
    P = st.W_sh.P
    if P is None:
        return None
    hPh = torch.einsum("bi,bij,bj->b", h, P, h)
    return model.cfg.rls_delta * hPh / (h * h).sum(dim=-1).clamp(min=1e-12)


@torch.no_grad()
def run_room(model, pfc, batch: RoomBatch, E: np.ndarray | None = None) -> RoomRecord:
    dt = model.cfg.torch_dtype
    E_t = None if E is None else torch.as_tensor(E, dtype=dt, device=model.cortex.E.device)
    st = model.init_state(batch.to_torus(batch.route[:1].repeat(batch.B, axis=0)))
    blocks = answer_blocks(batch.rule, batch.n_items, batch.disp_max)
    T, B = batch.T, batch.B
    rec = RoomRecord(pos=np.zeros((T, B, 2), dtype=np.int64), cmd=np.full((T, B), -1), cue=np.full((T, B), -1),
                     n=np.zeros((T, B)), nu=None if model.cfg.write_rule != "rls" else np.zeros((T, B)),
                     in_room=np.zeros((T, B), dtype=bool), pred=np.full((T, B, 2), -1))
    observe = getattr(pfc, "observe", None)
    for t in range(T):
        prev = st
        st, out = step(model, pfc, st, batch.step_input(t, E_t))
        if observe is not None:
            observe(t, out)
        rec.pos[t] = positions(model, st.g)
        rec.in_room[t] = batch.in_room(rec.pos[t])
        rec.cmd[t] = out.cmd.argmax(dim=-1).cpu().numpy()
        rec.cue[t] = out.cue.argmax(dim=-1).cpu().numpy()
        rec.n[t] = st.n.cpu().numpy()
        if rec.nu is not None:
            rec.nu[t] = address_novelty(model, prev, st.h).cpu().numpy()
        if out.y is not None:
            given = (out.y != 0).any(dim=-1).cpu().numpy()
            for col, blk in enumerate(blocks):
                p = out.y[:, blk].argmax(dim=-1).cpu().numpy() + blk.start
                rec.pred[t, :, col] = np.where(given, p, -1)
    return rec


def score_room(batch: RoomBatch, rec: RoomRecord) -> dict:
    """Accuracy at the scored (last) query step: right when every head of the rule is right."""
    tgt, pred = batch.target[-1], rec.pred[-1]
    heads = tgt >= 0
    right = ((pred == tgt) | ~heads).all(axis=1)
    return {"episode_acc": float(right.mean()), "episode_correct": right}
