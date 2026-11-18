"""Stage C, working-memory variant: where a PFC first leaves the scripted controller's track, counted in steps since
the cue (the first query step), and how.

A trained PFC runs its own choices (tasks.route_rollout.rollout with labels: the controller of each episode labels
every step from where the pointer actually is, DAgger-style). An episode's first deviation is the first step t from
t_act on, among the steps PFC's command acts on, where the executed command differs from the label, or the label is a
jump and the executed cue differs from the label's cue. Its kind, from the label and what was executed:

    stopped_early   label move or jump, executed "stay"           (the single-answer rules answer on their first stay)
    went_on         label "stay" (the controller has stopped), executed a move or a jump
    wrong_move      label a move, executed another move
    wrong_jump      label a jump, executed a jump with another cue
    jump_for_move   label a move, executed a jump
    move_for_jump   label a jump, executed a move

`since_cue` = t - t_query (0 = the step the cue is shown; with RouteParams.cue_steps = 1 every later step is without
it). Single-answer rules are only looked at up to the step they are scored on (their first executed "stay": what
PFC does after its answer counts for nothing); the replay rules up to the end (an extra jump after END is an error).
`progress` = the jumps executed as labelled before t (the first one lands on the start landmark), i.e. how far
along its plan PFC was. Episodes without a deviation have since_cue = -1 and kind "none".

The question this answers: under the variant, are the errors made right after the cue (the cue was not taken in) or
late (it was held and then lost), and do they look like another rule's script (e.g. "stopped_early" after one
landmark is A2's plan)? Pure bookkeeping on a rollout; running the models is scripts/v3_wm_diag.py.
"""

from __future__ import annotations

import numpy as np

from hpcpfc_lab.model.mec import JUMP, STAY

KINDS = ("none", "stopped_early", "went_on", "wrong_move", "wrong_jump", "jump_for_move", "move_for_jump")


def deviation_kind(lab_cmd: int, cmd: int) -> str:
    """Kind of a deviation from the label's command lab_cmd and the executed command cmd (they differ, or both are
    jumps with different cues)."""
    if lab_cmd == STAY:
        return "went_on"
    if cmd == STAY:
        return "stopped_early"
    if lab_cmd == JUMP:
        return "wrong_jump" if cmd == JUMP else "move_for_jump"
    return "jump_for_move" if cmd == JUMP else "wrong_move"


def first_deviations(cmd: np.ndarray, cue: np.ndarray, lab_cmd: np.ndarray, lab_cue: np.ndarray,
                     lab_cue_used: np.ndarray, act: np.ndarray, t_query: np.ndarray,
                     until: np.ndarray | None = None) -> dict:
    """Per episode (arrays (T, B); t_query (B,)): since_cue, progress, kind (see the module docstring).
    until (B,): the last step looked at (-1 or None: to the end)."""
    T, B = cmd.shape
    wrong = act & ((cmd != lab_cmd) | (lab_cue_used & (lab_cmd == JUMP) & (cue != lab_cue)))
    if until is not None:
        u = np.asarray(until)
        wrong = wrong & ((np.arange(T)[:, None] <= u[None, :]) | (u[None, :] < 0))
    on_track_jump = act & (cmd == JUMP) & (lab_cmd == JUMP) & ~wrong
    since = np.full(B, -1)
    progress = np.zeros(B, dtype=np.int64)
    kind = np.array(["none"] * B, dtype=object)
    for b in range(B):
        hit = np.flatnonzero(wrong[:, b])
        if len(hit):
            t = int(hit[0])
            since[b] = t - int(t_query[b])
            progress[b] = int(on_track_jump[:t, b].sum())
            kind[b] = deviation_kind(int(lab_cmd[t, b]), int(cmd[t, b]))
        else:
            progress[b] = int(on_track_jump[:, b].sum())
    return {"since_cue": since, "progress": progress, "kind": kind}


def survival(since_cue: np.ndarray, horizon: int) -> np.ndarray:
    """(horizon + 1,) fraction of episodes still on track after s = 0 .. horizon steps since the cue (an episode that
    first deviates at s is off track from s on)."""
    s = np.asarray(since_cue)
    if s.size == 0:
        return np.full(horizon + 1, np.nan)
    off = np.where(s >= 0, s, horizon + 1)
    return np.array([(off > k).mean() for k in range(horizon + 1)])
