"""A3 stops from executed commands alone (V3.5 A3 diagnosis, 2026-12-06; no training).

A3: jump to BEGIN, follow the queried route's landmarks, stop (STAY) on the k-th object after BEGIN and report it;
scored on the first STAY from t_act on (tasks.route.score). These functions read one episode record of
scripts.v35_a3_trace (arrays from t_act on: cmd, cue, pred, p_cmd, pos, z) and the queried route's tokens
[BEGIN, o_1 .. o_L, END]; landmark index 0 = BEGIN, 1..L = objects, L + 1 = END. They do not use the controller, so
single-environment episodes (no recorded controller) are handled the same way.

Executed jumps are classed against the landmark index `cur` of the previous jump target:
    start     the first jump (to BEGIN when correct)
    advance   onto cur + 1
    skip      onto an index > cur + 1 (one or more landmarks passed without a jump)
    double    onto cur again on the step right after the jump onto cur
    home      onto cur again after one or more other commands
    back      onto an index < cur
    foreign   onto a token that is not on the queried route (the other environment's object, or a wrong cue)
"""
from __future__ import annotations

import numpy as np

from hpcpfc_lab.model.mec import JUMP, STAY


def route_index(ep: dict, item: int) -> int:
    """Landmark index of item on the queried route, -1 if it is not on it."""
    toks = ep["tokens"][ep["own"]]
    return toks.index(int(item)) if int(item) in toks else -1


def jumps(ep: dict) -> list[dict]:
    """Every executed jump from t_act on: step q (relative to t_act), target index, class, cur after it, and the
    number of non-start jumps so far (n_jumps)."""
    a = ep["arr"]
    out, cur, prev_q, n = [], None, None, 0
    for q in np.flatnonzero(a["cmd"] == JUMP):
        q = int(q)
        idx = route_index(ep, a["cue"][q])
        if cur is None:
            cls = "start"
        elif idx < 0:
            cls = "foreign"
        elif idx == cur:
            cls = "double" if prev_q == q - 1 else "home"
        elif idx == cur + 1:
            cls = "advance"
        elif idx > cur + 1:
            cls = "skip"
        else:
            cls = "back"
        if cls != "start":
            n += 1
        if idx >= 0 or cur is None:
            cur = max(idx, 0)
        out.append(dict(q=q, idx=idx, cls=cls, cur=cur, n_jumps=n))
        prev_q = q
    return out


def stop(ep: dict) -> dict:
    """The scored stop: first STAY from t_act on. kind:
    correct, no_stop, right_place_wrong_report, over (stop on index k + d, d >= 1, an object), end (stop on END),
    under (stop on index k - d, d >= 1), mid_walk (stop not on the step after a jump), other."""
    a, k, L = ep["arr"], int(ep["k"]), int(ep["L"])
    js = jumps(ep)
    stays = np.flatnonzero(a["cmd"] == STAY)
    res = dict(k=k, L=L, n_extra=sum(j["cls"] not in ("start", "advance") for j in js))
    if not len(stays):
        res.update(kind="no_stop", q=None, idx=None, offset=None,
                   last_idx=js[-1]["cur"] if js else None, n_jumps=js[-1]["n_jumps"] if js else 0)
        return res
    qs = int(stays[0])
    before = [j for j in js if j["q"] < qs]
    last = before[-1] if before else None
    idx = last["cur"] if last else None
    ans = int(a["pred"][qs])
    res.update(q=qs, idx=idx, answer=ans, answer_idx=route_index(ep, ans), steps_after_jump=None if last is None
               else qs - last["q"], n_jumps=last["n_jumps"] if last else 0,
               extra_before=[j["cls"] for j in before if j["cls"] not in ("start", "advance")])
    res["offset"] = None if idx is None else idx - k
    if ep["correct"]:
        res["kind"] = "correct"
    elif last is None or qs - last["q"] != 1:
        res["kind"] = "mid_walk"
    elif idx == k:
        res["kind"] = "right_place_wrong_report"
    elif idx == L + 1:
        res["kind"] = "end"
    elif idx > k:
        res["kind"] = "over"
    elif idx < k:
        res["kind"] = "under"
    else:
        res["kind"] = "other"
    return res


def decisions(ep: dict) -> list[dict]:
    """One row per non-start jump before the scored stop: the step after it (the controller's stop-or-walk step),
    PFC's probability of STAY there and whether it stopped. idx = landmark index reached; d = idx - k."""
    a, k = ep["arr"], int(ep["k"])
    st = stop(ep)
    q_end = st["q"] if st["q"] is not None else len(a["cmd"]) - 1
    rows = []
    for j in jumps(ep):
        qd = j["q"] + 1
        if j["cls"] == "start" or qd > q_end or qd >= len(a["cmd"]):
            continue
        rows.append(dict(q=qd, idx=j["cur"], d=j["cur"] - k, cls=j["cls"], n_jumps=j["n_jumps"],
                         p_stay=float(a["p_cmd"][qd, STAY]), stayed=bool(a["cmd"][qd] == STAY)))
    return rows


def step_targets(ep: dict) -> dict:
    """Per step t from t_act until the scored stop (inclusive; the whole episode without a stop): landmark index
    reached so far (cur of the latest jump at or before t - 1, so that step t reads it), non-start jumps so far,
    steps since t_act, and whether t is a decision step. Steps before the start jump's read are dropped."""
    a = ep["arr"]
    st = stop(ep)
    n = len(a["cmd"]) if st["q"] is None else st["q"] + 1
    js = jumps(ep)
    cur = np.full(n, -1)
    nj = np.zeros(n, dtype=np.int64)
    dec = np.zeros(n, dtype=bool)
    for j in js:
        if j["q"] + 1 < n:
            cur[j["q"] + 1:] = j["cur"]
            nj[j["q"] + 1:] = j["n_jumps"]
            dec[j["q"] + 1] = j["cls"] != "start"
    keep = cur >= 0
    t = np.arange(n)
    return dict(t=t[keep], idx=cur[keep], n_jumps=nj[keep], decision=dec[keep])
