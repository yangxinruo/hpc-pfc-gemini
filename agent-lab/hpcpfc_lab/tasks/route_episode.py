"""Running a batch of route episodes (tasks.route) through model.step.step() and recording what the scoring needs.

run() starts MEC on each episode's first site with a cleared memory, feeds the batch's step inputs and, after every
step, calls pfc.observe(t, out) if PFC has one (the scripted controller follows the commands that were executed).
The answer at a step is the argmax of PFC's answer logits over the V + 3 item classes, or -1 where the logits are all
zero (the controller gave no answer). Scoring is tasks.route.score(batch, rec.cmd, rec.pred).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.step import State, step
from hpcpfc_lab.tasks.route import RouteBatch, n_answers, score


@dataclass
class RouteRecord:
    pos: np.ndarray        # (T, B, 2) lattice point of the square nearest to MEC's state after each step
    cmd: np.ndarray        # (T, B) executed command index (it acts only where the step has no real move)
    cue: np.ndarray        # (T, B) executed cue
    pred: np.ndarray       # (T, B) answer given at each step, -1 none
    blank: np.ndarray      # (T, B) null weight a_0 of the query by position after each step
    final: State           # the state after the last step (its memory holds what the study wrote)


def decode_cells(model, g: torch.Tensor) -> np.ndarray:
    """Lattice point (B, 2) of the square whose code is nearest to g (a pointer outside the square reads as the
    nearest point inside)."""
    return model.mec.lattice.unflatten(model.mec.decode(g))


@torch.no_grad()
def run(model, pfc, batch: RouteBatch) -> RouteRecord:
    dt = model.cfg.torch_dtype
    dev = model.cortex.E.device
    env0 = None if getattr(batch, "env", None) is None else torch.as_tensor(batch.env[0], dtype=torch.long, device=dev)
    st = model.init_state(batch.start, env=env0)
    T, B = batch.T, batch.B
    n_cls = n_answers(batch.n_items)
    rec = RouteRecord(pos=np.zeros((T, B, 2), dtype=np.int64), cmd=np.full((T, B), -1), cue=np.full((T, B), -1),
                      pred=np.full((T, B), -1), blank=np.zeros((T, B)), final=st)
    observe = getattr(pfc, "observe", None)
    for t in range(T):
        st, out = step(model, pfc, st, batch.step_input(t, dt, dev))
        if observe is not None:
            observe(t, out)
        rec.pos[t] = decode_cells(model, st.g)
        rec.cmd[t] = out.cmd.argmax(dim=-1).cpu().numpy()
        rec.cue[t] = out.cue.argmax(dim=-1).cpu().numpy()
        rec.blank[t] = st.blank.cpu().numpy()
        if out.y is not None:
            y = out.y[:, :n_cls]
            given = (y != 0).any(dim=-1)
            rec.pred[t] = torch.where(given, y.argmax(dim=-1), -1).cpu().numpy()
    rec.final = st
    return rec


def run_and_score(model, pfc, batch: RouteBatch) -> tuple[RouteRecord, dict]:
    rec = run(model, pfc, batch)
    return rec, score(batch, rec.cmd, rec.pred)
