"""Running a batch of episodes through model.step.step() and scoring the answers.

run() starts MEC on each episode's slot 0 with cleared fast weights, feeds the batch's step inputs, and after
every step calls pfc.observe(t, out) if PFC has one (the oracle tracks its frame from the executed command).
The answer at a step is the argmax of PFC's answer logits over the rule's legal classes, or -1 where the logits
are all zero (the oracle gave no answer).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.step import step
from hpcpfc_lab.tasks.oracle import positions
from hpcpfc_lab.tasks.seq import REPLAY_RULES, SeqBatch, answer_mask


@dataclass
class Record:
    pos: np.ndarray        # (T, B, 2) MEC position after each step
    cmd: np.ndarray        # (T, B) executed command index (meaningful where no real move)
    cue: np.ndarray        # (T, B) executed cue
    n: np.ndarray          # (T, B) CA1 mismatch
    pred: np.ndarray       # (T, B) answer given at each step, -1 none


@torch.no_grad()
def run(model, pfc, batch: SeqBatch) -> Record:
    st = model.init_state(batch.start)
    legal = torch.as_tensor(answer_mask(batch.rule, batch.n_items))
    T, B = batch.T, batch.B
    rec = Record(pos=np.zeros((T, B, 2), dtype=np.int64), cmd=np.full((T, B), -1), cue=np.full((T, B), -1),
                 n=np.zeros((T, B)), pred=np.full((T, B), -1))
    observe = getattr(pfc, "observe", None)
    for t in range(T):
        st, out = step(model, pfc, st, batch.step_input(t))
        if observe is not None:
            observe(t, out)
        rec.pos[t] = positions(model, st.g)
        rec.cmd[t] = out.cmd.argmax(dim=-1).cpu().numpy()
        rec.cue[t] = out.cue.argmax(dim=-1).cpu().numpy()
        rec.n[t] = st.n.cpu().numpy()
        if out.y is not None:
            y = out.y.masked_fill(~legal, -torch.inf)
            given = (out.y != 0).any(dim=-1)
            rec.pred[t] = torch.where(given, y.argmax(dim=-1), -1).cpu().numpy()
    return rec


def score(batch: SeqBatch, rec: Record) -> dict:
    """Accuracy on the scored steps: per answer, and per episode (all answers of the episode right)."""
    scored = batch.target >= 0
    right = (rec.pred == batch.target) & scored
    per_episode = right.sum(axis=0) == scored.sum(axis=0)
    return {"answer_acc": float(right.sum() / scored.sum()), "episode_acc": float(per_episode.mean()),
            "episode_correct": per_episode}


def answer_sequence(batch: SeqBatch) -> np.ndarray:
    """The correct answers of each episode in order, (B, n): L + 1 for replay rules, else 1."""
    if batch.rule in REPLAY_RULES:
        scored = batch.target[:, 0] >= 0
        return batch.target[scored].T
    return batch.target[-1][:, None]
