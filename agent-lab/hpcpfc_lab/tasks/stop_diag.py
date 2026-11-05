"""When does a controller stop walking? Per-episode measures of one rollout (M2b diagnostic, no training).

A1 and A3 both start the query phase with cue BEGIN + jump and then walk +x; they differ only in when to stop
(A1 when x_rec reads END, A3 after k moves). walk_stats() runs one group with the controller's own choices and
records, per episode:

    moves        +x commands executed in the query phase
    first_stop   +x commands from query step 1 on until the first other command: where the controller first stops
                 (it can walk on later; then moves > first_stop and the replay is out of step from first_stop on)
    margin      logit(stay) - logit(+x) of the command at each query step (the controller walks while it is < 0)
    end_slot     the sequence slot after the second-to-last step, read by the last answer (-1: off the sequence)
    answer_slot  the slot of the item answered at the last step (-1: not in the sequence)

Used by scripts/v11_m2b_stop_diag.py.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.tasks.oracle import wrap
from hpcpfc_lab.tasks.rollout import rollout
from hpcpfc_lab.tasks.seq import PLUS_X


def query_slots(b, ro) -> np.ndarray:
    """(T_q, B) slot of the sequence after each query step; -1 off the sequence's row or outside slots 0 .. L + 1."""
    pos = ro.pos[b.t_query:b.T]
    dx = wrap(pos[..., 0] - b.start[None, :, 0], b.side)
    on = (pos[..., 1] == b.start[None, :, 1]) & (dx >= 0) & (dx <= b.L + 1)
    return np.where(on, dx, -1)


def walk_stats(model, pfc, b, mb, noise_seed: int = 0) -> dict:
    """Per-episode stop measures (module docstring) of the single group b of mixed batch mb; no labels."""
    torch.manual_seed(noise_seed)
    with torch.no_grad():
        ro = rollout(model, pfc, mb, labels=False)
    q0 = b.t_query
    cmd = ro.cmd[q0:]
    slots = query_slots(b, ro)
    scored = mb.target >= 0
    last = ro.pred[b.T - 1]
    walking = cmd[1:] == PLUS_X
    first_stop = np.where(walking.all(axis=0), walking.shape[0], walking.argmin(axis=0))
    return {"moves": (cmd == PLUS_X).sum(axis=0), "first_stop": first_stop,
            "margin": (ro.cmd_logits[q0:, :, STAY] - ro.cmd_logits[q0:, :, PLUS_X]).cpu().numpy(),
            "correct": ((ro.pred == mb.target) | ~scored).all(axis=0),
            "jump_to_begin_first": (cmd[0] == JUMP) & (slots[0] == 0),
            "end_slot": slots[-2],
            "answer_slot": b.slot_of_item(last)}


def trained_length(history: dict, levels, step: int) -> int:
    """Longest L trained up to checkpoint `step`: the curriculum level of training step step - 1 (history.json)."""
    i = int(np.searchsorted(history["step"], max(step - 1, 0)))
    level = int(history["level"][min(i, len(history["level"]) - 1)])
    return max(L for lv in levels[:level + 1] for L in lv)


def run_family(config: dict, seed: int) -> str:
    """Key of runs that train the same way: the config without curriculum.max_steps, and the seed. A rerun stopped
    early with --max-steps follows the same trajectory, so its checkpoints belong to the run it repeats."""
    c = json.loads(json.dumps(config))
    c.get("curriculum", {}).pop("max_steps", None)
    return hashlib.sha1(json.dumps([c, seed], sort_keys=True).encode()).hexdigest()[:12]
