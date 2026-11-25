"""Event-aligned per-step variables of a record (hpcpfc_lab.analysis.record): episodes differ in length, so steps are
aligned to events (a percept in the study, the start of the query, a jump, an answer) rather than to t.

All functions return arrays over the record's steps (N,). Conventions as in the record: index t is the step at which
PFC computes z_t from the state after step t - 1.
"""

from __future__ import annotations

import numpy as np

from hpcpfc_lab.model.mec import JUMP
from hpcpfc_lab.tasks.route import REPLAY_RULES, RULES
from hpcpfc_lab.tasks.route_space import SPACE_RULES

ALL_RULES = RULES + SPACE_RULES        # rule indices of a record (record.ALL_RULES)


def _per_episode(rec, fn) -> np.ndarray:
    out = np.empty(rec.N, dtype=np.int64)
    for e in range(rec.n_ep):
        s = rec.steps_of(e)
        out[s] = fn(e, s)
    return out


def last_event(rec, mask: np.ndarray) -> np.ndarray:
    """The step of the last True of mask at or before each step of the same episode, -1 if none yet."""
    t = rec.st["t"].astype(np.int64)
    marked = np.where(mask, t, -1)
    return _per_episode(rec, lambda e, s: np.maximum.accumulate(marked[s]))


def steps_since(rec, mask: np.ndarray) -> np.ndarray:
    """Steps since the last True of mask (0 on the event step itself), -1 before the first event."""
    last = last_event(rec, mask)
    return np.where(last >= 0, rec.st["t"].astype(np.int64) - last, -1)


def carry(rec, values: np.ndarray, mask: np.ndarray, fill: int = -1) -> np.ndarray:
    """values at the last True of mask, carried forward within the episode; fill before the first."""
    last = last_event(rec, mask)
    idx = np.where(last >= 0, last - rec.st["t"].astype(np.int64) + np.arange(rec.N), 0)
    return np.where(last >= 0, np.asarray(values)[idx], fill)


def query_step(rec) -> np.ndarray:
    """t - t_act (negative before PFC drives)."""
    return rec.st["t"].astype(np.int64) - rec.per_step("t_act")


def study_percept(rec) -> np.ndarray:
    """Steps whose input carries a study percept (a landmark seen at t - 1)."""
    return (rec.st["phase"] == 0) & (rec.st["perc_slot"] >= 0)


def study_hop(rec) -> np.ndarray:
    """Steps since the last study percept was read (0 on the step it is read), -1 before; counted on through the
    delay and the query."""
    return steps_since(rec, study_percept(rec))


def arrived(rec) -> np.ndarray:
    """Main: steps right after an executed jump of the query (the pointer is on the landmark it jumped to)."""
    t = rec.st["t"].astype(np.int64)
    prev_jump = np.zeros(rec.N, dtype=bool)
    prev_jump[1:] = (rec.st["cmd"][:-1] == JUMP) & (t[1:] > 0)
    prev_jump &= (t - 1) >= rec.per_step("t_act")
    return prev_jump


def answers_before(rec) -> np.ndarray:
    """Number of scored answers of the episode before step t (on a scored step: the index of its answer)."""
    sc = rec.st["scored"].astype(np.int64)
    return _per_episode(rec, lambda e, s: np.concatenate([[0], np.cumsum(sc[s])[:-1]]))


def replay_position(rec) -> np.ndarray:
    """Replay rules: the route slot of the answer due next at step t, i.e. of answer number answers_before(t) (A1:
    slot i, A5: slot L + 1 - i), -1 once the list is done and for the other rules. For the main network this is
    where the replay stands (its answers follow its jumps); for PFC alone it is the item it has to say at t."""
    i = answers_before(rec)
    L = rec.per_step("L").astype(np.int64)
    rule = np.asarray(ALL_RULES)[rec.per_step("rule")]
    pos = np.where(rule == "A1", i, np.where(rule == "A5", L + 1 - i, -1))
    replay = np.isin(rule, REPLAY_RULES)
    done = i > L + 1
    return np.where(replay & ~done & (rec.st["phase"] == 2), pos, -1)


def study_position(rec) -> np.ndarray:
    """The route slot of the last landmark seen in the study as of step t (n_seen - 1), -1 before the first."""
    return rec.st["n_seen"].astype(np.int64) - 1
