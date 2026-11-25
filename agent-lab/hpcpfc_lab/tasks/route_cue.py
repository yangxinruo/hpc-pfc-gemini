"""Stage C, working-memory variant (user 2026-11-18; docs/PLAN.md "v3.x 探索线", next steps item 2): the question's
cue is given only at the start of the query, so PFC has to hold it in its own activity.

Default of the route tasks (tasks.route, tasks.route_space): the token carries the rule (and A3's k, B2's d) on every
query step. Variant RouteParams.cue_steps = n (an int >= 1): the token carries them only on the first n query steps
(t_query .. t_query + n - 1); from step t_query + n on every number of the token except the phase one-hot
(study, delay, query) is zero. The phase one-hot is kept (user 2026-11-18: one variable at a time; it says nothing
about the rule). cue_steps = None (default) leaves the token as it was.

What it changes and what it does not:
    * only the token; the episodes (route, objects, X, k, d, answers, observations, moves, write flags, embeddings)
      are the same, and no random number is drawn, so with the same generator a batch with and without the variant
      differs in the masked token numbers alone, and the random stream after it is the same;
    * the scripted controllers read the rule, k and d from the batch's fields, not from the token, so their ceiling
      does not change (tests/test_route_cue.py runs them through the full step());
    * the first query step is the step that shows X in A2 and B2 (and X, Y in B1, B3, B4): with cue_steps = 1 those
      rules see the rule while the task holds the pointer, and PFC's first own command (t_act) is taken without it.
      For A1, A3, A5, B0 the first query step is PFC's first command;
    * B0 answers on its first query step, so it needs no memory of the rule under any cue_steps (a within-set
      control); the replay rules hold it for the whole replay.

Usage for another task module (e.g. the composition grid): build the token as usual (phase one-hot in the first
len(PHASES) numbers), then call mask_cue(token, t_query, prm.cue_steps) on it. The switch lives on RouteParams so
that a config's "route" block sets it for training and evaluation alike ({"cue_steps": 1}).
"""

from __future__ import annotations

import numpy as np

N_KEEP = 3      # the leading token numbers mask_cue keeps: tasks.route's phase one-hot (study, delay, query); this
#                 module imports nothing from tasks.route, which imports it (tasks.route asserts the length)


def check_cue_steps(cue_steps) -> None:
    """Raise unless cue_steps is None or an int >= 1."""
    if cue_steps is None:
        return
    if isinstance(cue_steps, bool) or not isinstance(cue_steps, (int, np.integer)) or cue_steps < 1:
        raise ValueError(f"cue_steps must be None or an int >= 1, got {cue_steps!r}")


def mask_cue(token: np.ndarray, t_query, cue_steps: int | None, keep: int = N_KEEP) -> np.ndarray:
    """Zero the token numbers after the cue window, in place; return token.

    token:     (T, B, dim) step-major token of a batch
    t_query:   the first query step, an int for the whole batch or (B,) per episode
    cue_steps: None: nothing changes. n >= 1: from step t_query + n on, numbers keep .. dim - 1 become 0
    keep:      leading numbers left as they are (default: the phase one-hot of tasks.route)
    """
    check_cue_steps(cue_steps)
    if cue_steps is None:
        return token
    if token.ndim != 3:
        raise ValueError(f"token must be (T, B, dim), got shape {token.shape}")
    tq = np.asarray(t_query)
    if tq.ndim == 0:
        token[int(tq) + int(cue_steps):, :, keep:] = 0.0
    else:
        if tq.shape != (token.shape[1],):
            raise ValueError(f"t_query must be an int or (B,) = ({token.shape[1]},), got shape {tq.shape}")
        for b, t in enumerate(tq):
            token[int(t) + int(cue_steps):, b, keep:] = 0.0
    return token


def cue_window(t_query: int, cue_steps: int | None, T: int) -> np.ndarray:
    """(T,) bool, the steps on which the token carries the cue (t_query .. t_query + cue_steps - 1; with None every
    query step)."""
    check_cue_steps(cue_steps)
    t = np.arange(T)
    end = T if cue_steps is None else t_query + int(cue_steps)
    return (t >= t_query) & (t < end)
