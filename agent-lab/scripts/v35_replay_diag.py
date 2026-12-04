"""Where dual-env replay fails, and what the teacher labels at early / late arrival jumps (no training).

Two parts, both on a dual 9-task checkpoint (default: the common development pack's ref-nine reference):

trace  Replays A1 / A3 / A5 questions of the common development pack exactly as `scripts.v35_common_dev evaluate`
       does (same per-episode GRU noise tape, same batches), with the dual controller attached (DAgger labels; PFC
       drives, so the run is unchanged; checked against the stored predictions). Per step it records PFC's command,
       cue and answer, the controller's labels and state, the item nearest to x_rec, blank, blank_strict and MEC's
       position. Each failed replay is classed by its first deviation from the target sequence, each A3 error by its
       cause, and every arrival jump by its timing relative to the controller and the label (and training mask) it
       gets.
audit  The same per-step classification on fresh batches from the checkpoint's own training distribution
       (train envs / region / items, its lengths), restricted to A1 / A3 / A5, with the training masks of its config
       (max_off_jump_run, mask_early_jump, min_jump_blank as in tasks.route_dual_train.dual_train_step).

Writes a new run directory with traces (npz), per-question rows (jsonl) and a summary (json); prints tables.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import groupby, islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

import hpcpfc_lab
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks import route_context_oracle as rco
from hpcpfc_lab.tasks import route_dual_train as dual
from hpcpfc_lab.tasks import route_rollout as rr
from hpcpfc_lab.tasks import v35_dev_questions as bank
from hpcpfc_lab.tasks.route_context_space import to_dual_token
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import ANCHOR, ARRIVE, DONE, ON, START, WALK
from hpcpfc_lab.tasks.seq import make_rng
from scripts.v35_common_dev import episode_noise, read_key, read_prediction, reference

DEFAULT_PACK = Path.home() / "Dev/runs/hpc_pfc/lab/20261204-011759_v35_common_dev_v1"
STAGES = {START: "start", ON: "on", WALK: "walk", DONE: "done"}
REC_INT = ("stage_pre", "off_pre", "pending_pre", "kind_pre", "last_pre", "walk_pre", "count_pre",
           "off_lab", "near", "away", "home", "early", "missed", "stage_post", "pending_post", "kind_post")
REC_FLOAT = ("blank", "blank_strict")


# ---- recording controller -------------------------------------------------------------------------------------------

class RecContextOracle(rco.ContextOracle):
    """ContextOracle that records its state around every label() and observe() call (labels unchanged)."""

    def __init__(self, batch, model, prm=rco.ControllerParams()):
        super().__init__(batch, model, prm)
        T, B = batch.T, batch.B
        self.rec = {k: np.full((T, B), -9, dtype=np.int64) for k in REC_INT}
        self.rec.update({k: np.full((T, B), np.nan) for k in REC_FLOAT})

    def label(self, t, rd):
        b = self.batch
        act = b.t_act <= t < b.T
        if act:
            r = self.rec
            r["stage_pre"][t], r["off_pre"][t], r["pending_pre"][t] = self.stage, self.off, self.pending
            r["kind_pre"][t], r["last_pre"][t], r["walk_pre"][t] = self.kind, self.last, self.walk_steps
            r["count_pre"][t] = self.count
        lab = super().label(t, rd)
        if act:
            r = self.rec
            r["off_lab"][t] = self.off
            r["near"][t] = self._last_nearest
            r["blank"][t], r["blank_strict"][t] = self._last_blank, self._last_blank_strict
        return lab

    def observe(self, t, out):
        n_off, n_home, pend = self.n_off.copy(), self.n_home.copy(), self.pending.copy()
        super().observe(t, out)
        b = self.batch
        if not (b.t_act <= t < b.T) or b.rule == "B0":
            return
        r = self.rec
        r["away"][t] = self.n_off > n_off
        r["home"][t] = self.n_home > n_home
        r["early"][t] = self.early_trace[t]
        r["missed"][t] = (self.pending >= 0) & (self.lab_cmd == JUMP) & ~(self.stage == ON)
        r["stage_post"][t], r["pending_post"][t], r["kind_post"][t] = self.stage, self.pending, self.kind


def train_masks(ro, mb, tp):
    """(T, B) bool: the steps whose command label enters the imitation loss under tp's masks, and the masks apart.
    Copied from tasks.route_dual_train.dual_train_step (commit 6bbe6d1) so that it can be audited step by step."""
    m = rr.loss_masks(ro, mb)
    T, B = ro.lab_cmd.shape
    spam = np.zeros((T, B), dtype=bool)
    early = np.zeros((T, B), dtype=bool)
    pend = np.zeros((T, B), dtype=bool)
    blk_in = np.vstack([np.ones((1, B)), ro.blank[:-1]])
    for sl, orc in zip(ro.oracles.slices, ro.oracles.oracles):
        if not hasattr(orc, "off_trace"):
            continue
        if tp.max_off_jump_run is not None:
            spam[:orc.batch.T, sl] |= orc.off_trace > tp.max_off_jump_run
        if tp.mask_early_jump:
            early[:orc.batch.T, sl] |= orc.early_trace
        if tp.min_jump_blank is not None:
            t_lo, t_hi = orc.batch.t_act + 1, orc.batch.T
            if t_lo < t_hi:
                low = (ro.lab_cmd[t_lo:t_hi, sl] == JUMP) & (blk_in[t_lo:t_hi, sl] < tp.min_jump_blank)
                if tp.min_jump_blank_pending_only:
                    low &= orc.pending_trace[t_lo:t_hi]
                pend[t_lo:t_hi, sl] |= low
    used = m["cmd"] & ~spam & ~early & ~pend
    return {"cmd_used": used, "spam": spam & m["cmd"], "early": early & m["cmd"], "pend": pend & m["cmd"],
            "answer_used": m["answer"]}


def run_traced(model, pfc, c, mb, noise_seeds=None, record_pos=True):
    """Rollout with recording controllers. noise_seeds: per-episode GRU noise tape (dev pack); None: global RNG."""
    orig = rco.ContextOracle
    rco.ContextOracle = RecContextOracle
    try:
        with torch.no_grad():
            if noise_seeds is None:
                ro = rr.rollout(model, pfc, mb, labels=True, cp=c.controller, record_pos=record_pos)
            else:
                with episode_noise(pfc, noise_seeds, mb.T):
                    ro = rr.rollout(model, pfc, mb, labels=True, cp=c.controller, record_pos=record_pos)
    finally:
        rco.ContextOracle = orig
    return ro


# ---- per-episode extraction -----------------------------------------------------------------------------------------

def episode_record(ro, mb, masks, sc, gi, j, sl, q=None):
    """Plain dict of one episode's steps from t_act to its own T, plus route data."""
    g, orc = mb.groups[gi], ro.oracles.oracles[gi]
    col = sl.start + j
    t0, T = g.t_act, g.T
    own = int(g.query_is_e2[j]) if hasattr(g, "query_is_e2") else 0
    routes = [g.route1[j], g.route2[j]] if hasattr(g, "route1") else [g.route[j]]
    tokens = [g.tokens1[j], g.tokens2[j]] if hasattr(g, "tokens1") else [g.tokens[j]]
    ep = dict(rule=g.rule, L=int(g.L), D=int(g.D), t_act=int(t0), T=int(T), own=own,
              target=g.answers[j, :g.n_ans[j]].astype(int).tolist(),
              k=int(g.k[j]) if getattr(g, "k", None) is not None else None,
              routes=[np.asarray(r).tolist() for r in routes], tokens=[np.asarray(x).astype(int).tolist() for x in tokens],
              correct=bool(sc["episode_correct"][col]), answer_step=int(sc["answer_step"][col]),
              cells=[g.prm.cells(np.asarray(r)).tolist() for r in routes], read_radius=int(g.prm.read_radius))
    if q is not None:
        ep.update(id=q["id"], scene=q["scene"], suite=q["suite"], delay=q["delay"])
    s = slice(t0, T)
    arr = dict(cmd=ro.cmd[s, col], cue=ro.cue[s, col], pred=ro.pred[s, col], lab_cmd=ro.lab_cmd[s, col],
               lab_cue=ro.lab_cue[s, col], lab_ans=ro.lab_answer[s, col], blank_out=ro.blank[s, col],
               cmd_used=masks["cmd_used"][s, col], m_spam=masks["spam"][s, col], m_early=masks["early"][s, col],
               m_pend=masks["pend"][s, col])
    if ro.pos is not None:
        arr["pos"] = ro.pos[s, col]
    if hasattr(orc, "rec"):
        for k, v in orc.rec.items():
            arr[k] = v[s, j]
    ep["arr"] = arr
    return ep


def jump_events(ep):
    """Every executed jump and every labelled jump not executed, from t_act on, classed by timing (see module
    docstring). Returns a list of dicts with step q (relative to t_act)."""
    a = ep["arr"]
    out = []
    if "stage_pre" not in a:                        # single-env RouteOracle: not recorded
        return out
    n = len(a["cmd"])
    for q in range(n):
        lab_j, pfc_j = a["lab_cmd"][q] == JUMP, a["cmd"][q] == JUMP
        if not (lab_j or pfc_j):
            continue
        same = pfc_j and lab_j and a["cue"][q] == a["lab_cue"][q]
        stage, kind = int(a["stage_pre"][q]), int(a["kind_pre"][q])
        if same:
            if stage == START:
                cls = "start"
            elif a["off_pre"][q] or a["off_lab"][q]:
                cls = "back_labelled"
            elif a["pending_pre"][q] >= 0:
                cls = "late_done"                   # re-asked arrival jump, executed
            else:
                cls = "on_time"
        elif pfc_j and a["early"][q]:
            cls = "early"
        elif pfc_j and a["home"][q]:
            cls = "home"
        elif pfc_j:
            cls = "away_jump"                       # unlabelled jump the controller does not accept
        elif lab_j and a["missed"][q] and a["stage_post"][q] == WALK:
            cls = "late_missed" if a["pending_pre"][q] < 0 else "late_missed_again"
        else:
            cls = "label_jump_not_done"
        out.append(dict(q=q, cls=cls, cmd=int(a["cmd"][q]), cue=int(a["cue"][q]), lab_cmd=int(a["lab_cmd"][q]),
                        lab_cue=int(a["lab_cue"][q]), used=bool(a["cmd_used"][q]), near=int(a["near"][q]),
                        blank=float(a["blank"][q]), stage=STAGES.get(stage, "?"), off_lab=bool(a["off_lab"][q]),
                        m_spam=bool(a["m_spam"][q]), m_early=bool(a["m_early"][q]), m_pend=bool(a["m_pend"][q])))
    return out


def walk_steps_before_jump(ep, q):
    """Cells between MEC's position before the jump at q and the landmark the jump cued (Chebyshev, on the grid)."""
    a = ep["arr"]
    if q == 0 or "pos" not in a:
        return None
    here = np.asarray(a["pos"][q - 1])
    cue = int(a["cue"][q])
    best = None
    for cells, toks in zip(ep["cells"], ep["tokens"]):
        for cell, tok in zip(cells, toks):
            if tok == cue:
                d = int(np.max(np.abs(np.asarray(cell) - here)))
                best = d if best is None else min(best, d)
    return best


def item_env(ep, item):
    """'own', 'other', 'both' (markers), or 'none' for an item ID in this episode."""
    if item < 0:
        return "none"
    own = item in ep["tokens"][ep["own"]]
    other = len(ep["tokens"]) > 1 and item in ep["tokens"][1 - ep["own"]]
    return "both" if own and other else "own" if own else "other" if other else "none"


def classify_replay(ep):
    """First deviation of the reported sequence from the target (A1 / A5) and the jump that produced it."""
    a = ep["arr"]
    jumps = np.flatnonzero(a["cmd"][:-1] == JUMP)
    given = [int(a["pred"][q + 1]) for q in jumps]
    target = ep["target"]
    if given == target:
        return dict(kind="correct")
    k = next((i for i, (x, y) in enumerate(zip(given, target)) if x != y), min(len(given), len(target)))
    res = dict(k=int(k), n_given=len(given), n_target=len(target), given=given)
    if k == len(given):
        res["kind"] = "early_end"
        last = int(jumps[-1]) if len(jumps) else None
        res["q"] = last
        # what PFC did after its last jump, against the labels
        after = slice((last + 1) if last is not None else 0, len(a["cmd"]))
        cm, lc = a["cmd"][after], a["lab_cmd"][after]
        res["n_stay_after"] = int((cm == STAY).sum())
        res["n_lab_jump_after"] = int((lc == JUMP).sum())
        res["last_report"] = given[-1] if given else None
        dis = np.flatnonzero(cm != lc)
        res["first_disagree_after"] = int(after.start + dis[0]) if len(dis) else None
        if len(dis):
            qd = after.start + int(dis[0])
            res["disagree_cmd"], res["disagree_lab"] = int(a["cmd"][qd]), int(a["lab_cmd"][qd])
        return res
    q = int(jumps[k])
    res["q"] = q
    wrong, want = given[k], (target[k] if k < len(target) else None)
    if k == len(target):
        res["kind"] = "overrun"
    elif wrong < 0:
        res["kind"] = "no_report"
    elif k > 0 and wrong == given[k - 1]:
        res["kind"] = "repeat"
    elif wrong in target[k + 1:]:
        res["kind"] = "skip" if wrong == target[k + 1] else "skip_many"
    elif wrong in target[:k]:
        res["kind"] = "backtrack"
    elif item_env(ep, wrong) == "other":
        res["kind"] = "other_env"
    else:
        res["kind"] = "other_item"
    res.update(wrong=wrong, want=want, wrong_env=item_env(ep, wrong))
    ev = {e["q"]: e for e in jump_events(ep)}.get(q)
    res["jump"] = ev
    res["jump_cue_env"] = item_env(ep, int(a["cue"][q]))
    res["cue_is_want"] = int(a["cue"][q]) == want
    res["report_is_cue"] = int(a["cue"][q]) == wrong
    res["cells_to_cue"] = walk_steps_before_jump(ep, q)
    # earlier non-standard events in this episode (before the first wrong jump)
    res["events_before"] = Counter(e["cls"] for e in jump_events(ep) if e["q"] < q)
    return res


def mechanism(ep):
    """Mechanism of a failed A1 / A5 replay, from the jump that produced the first wrong report:
    double_after_<class>  an unlabelled jump back onto the landmark just reached, on the step right after the
                          arrival jump of that class (early / on_time / late_done / start)
    back_while_walking    a jump back onto the landmark just left, two or more steps after reaching it
    late_walkthrough->*   the arrival jump was missed (walked through the landmark, re-asked) or the wrong jump
                          followed it; * is the report-level class (skip, repeat, ...)
    early_end             the replay stopped jumping before its end; correct; other:<class>->*"""
    f = classify_replay(ep)
    if f["kind"] in ("correct", "early_end"):
        return f["kind"]
    q = f["q"]
    ev = jump_events(ep)
    jumps = [x for x in ev if x["cmd"] == JUMP]
    cur = next(x for x in jumps if x["q"] == q)
    i = jumps.index(cur)
    prev = jumps[i - 1] if i > 0 else None
    late = any(x["cls"] == "late_missed" for x in ev if x["q"] < q and (prev is None or x["q"] >= prev["q"]))
    if cur["cls"] == "home" and prev is not None and q - prev["q"] == 1:
        return f"double_after_{prev['cls']}"
    if cur["cls"] == "home":
        return "back_while_walking"
    if late or cur["cls"] in ("late_done", "away_jump"):
        return f"late_walkthrough->{f['kind']}"
    return f"other:{cur['cls']}->{f['kind']}"


def next_after_arrival(ep):
    """(arrival class, whether PFC jumped back onto the same landmark on the next step) for every executed arrival."""
    a, out = ep["arr"], []
    for x in jump_events(ep):
        if x["cls"] in ("on_time", "early", "late_done") and x["cmd"] == JUMP:
            q = x["q"] + 1
            out.append((x["cls"], bool(q < len(a["cmd"]) and a["cmd"][q] == JUMP and a["home"][q] == 1)))
    return out


def early_on_route(ep):
    """For each accepted early jump: does its cue equal the queried route's next landmark after the last one
    reached (A5: the previous one)?"""
    a, toks, out = ep["arr"], ep["tokens"][ep["own"]], []
    step = -1 if ep["rule"] == "A5" else 1
    for x in jump_events(ep):
        if x["cls"] != "early":
            continue
        last = int(a["last_pre"][x["q"]])
        if last in toks:
            j = toks.index(last) + step
            out.append(0 <= j < len(toks) and toks[j] == x["cue"])
    return out


def classify_a3(ep):
    """A3 error: wrong place (the stop is not at the k-th landmark), wrong item read at the right place, or timing
    (no stop / a stop before reaching it)."""
    a = ep["arr"]
    stops = np.flatnonzero(a["cmd"] == STAY)
    target, k = ep["target"][0], ep["k"]
    if ep["correct"]:
        return dict(kind="correct")
    res = dict(k=k, target=target)
    if not len(stops):
        res["kind"] = "no_stop"
        return res
    q = int(stops[0])
    ans = int(a["pred"][q])
    res.update(q=q, answer=ans, answer_env=item_env(ep, ans))
    # landmarks reached: executed jumps that were labelled or accepted, before the stop
    ev = [e for e in jump_events(ep) if e["q"] < q and e["cmd"] == JUMP]
    res["n_jumps_before_stop"] = len(ev)
    res["jump_classes"] = Counter(e["cls"] for e in ev)
    toks = ep["tokens"][ep["own"]]
    here = a["pos"][q - 1] if "pos" in a and q > 0 else None
    at = None
    if here is not None:
        for cell, tok in zip(ep["cells"][ep["own"]], toks):
            if np.max(np.abs(np.asarray(cell) - here)) <= ep["read_radius"]:
                at = int(tok)
    res["stop_at_item"] = at
    res["near_at_stop"] = int(a["near"][q]) if "near" in a else None
    res["lab_at_stop"] = int(a["lab_cmd"][q])
    if at is None:
        res["kind"] = "stop_off_landmark"
    elif at == target:
        res["kind"] = "right_place_wrong_report"
    else:
        pos_t, pos_a = toks.index(target), toks.index(at) if at in toks else None
        res["slot_offset"] = None if pos_a is None else int(pos_a - pos_t)
        res["kind"] = "wrong_place"
    return res


# ---- dev-pack trace -------------------------------------------------------------------------------------------------

def trace_pack(args, model, pfc, c):
    manifest, questions = read_key(args.pack)
    sel = [q for q in questions if q["suite"] in args.suites and q["rule"] in args.rules and q["L"] in args.lengths]
    ref = {}
    for line in (args.pack / "ref-nine/predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        ref[r["id"]] = r
    eps = []
    with ZipFile(args.pack / "scenes.zip") as z:
        blocks = (blk for _, stream in groupby(sel, key=lambda q: (q["suite"], q["rule"], q["L"], q["pairing"]))
                  for blk in iter(lambda: list(islice(stream, args.batch)), []))
        for blk in blocks:
            groups = [replace(g, token=to_dual_token(g.token)) for g in (bank.load_question(z, q) for q in blk)]
            mb = merge_routes(groups, token_dim=pfc.token_dim)
            ro = run_traced(model, pfc, c, mb, [q["noise_seed"] for q in blk])
            sc = rr.score(ro, mb)
            masks = train_masks(ro, mb, c.train)
            for gi, (q, g, sl) in enumerate(zip(blk, groups, mb.slices)):
                pred = read_prediction(g, ro, sl.start, int(sc["answer_step"][sl.start]))
                if args.check and (pred != ref[q["id"]]["prediction"] or
                                   bool(sc["episode_correct"][sl.start]) != ref[q["id"]]["correct"]):
                    raise RuntimeError(f"traced run differs from ref-nine for {q['id']}")
                eps.append(episode_record(ro, mb, masks, sc, gi, 0, sl, q))
            print(f"  {blk[0]['suite']} {blk[0]['rule']} L{blk[0]['L']}: {len(eps)} episodes", flush=True)
    return manifest, eps


# ---- training-distribution audit ------------------------------------------------------------------------------------

def audit(args, model, pfc, c):
    tp = replace(c.train, rules=tuple(args.rules), rule_weights=None)
    if args.audit_lengths:
        tp = replace(tp, lengths=tuple(args.audit_lengths))
    ca = replace(c, train=tp)
    rng = make_rng(args.audit_seed, 9, 35, 77)
    torch.manual_seed(args.audit_seed)
    eps = []
    for b in range(args.audit_batches):
        mb = dual.draw_batch(model, ca, rng)
        ro = run_traced(model, pfc, ca, mb, None, record_pos=args.audit_pos)
        sc = rr.score(ro, mb)
        masks = train_masks(ro, mb, c.train)
        for gi, (g, sl) in enumerate(zip(mb.groups, mb.slices)):
            for j in range(g.B):
                eps.append(episode_record(ro, mb, masks, sc, gi, j, sl))
        print(f"  audit batch {b + 1}/{args.audit_batches}: {len(eps)} episodes", flush=True)
    return eps


# ---- summaries ------------------------------------------------------------------------------------------------------

def event_table(eps):
    """(rule, class) -> counts of events, of label JUMP / walk / stay, and of masked labels."""
    tab = defaultdict(Counter)
    for ep in eps:
        if ep["rule"] not in ("A1", "A3", "A5"):
            continue
        for e in jump_events(ep):
            key = (ep["rule"], e["cls"])
            t = tab[key]
            t["n"] += 1
            t["ep_ok" if ep["correct"] else "ep_fail"] += 1
            t["lab_jump" if e["lab_cmd"] == JUMP else "lab_stay" if e["lab_cmd"] == STAY else "lab_walk"] += 1
            t["used" if e["used"] else "masked"] += 1
            t["m_spam"] += e["m_spam"]
            t["m_early"] += e["m_early"]
            t["m_pend"] += e["m_pend"]
            if e["lab_cmd"] == JUMP and e["cmd"] == JUMP and e["cue"] != e["lab_cue"]:
                t["cue_conflict"] += 1
    return tab


def late_followups(eps):
    """For each late_missed arrival label: what PFC did on the next steps (jumped onto it 1, 2, ... steps late, or
    the controller gave up: off track), and the labels of those steps."""
    out = defaultdict(Counter)
    for ep in eps:
        if ep["rule"] not in ("A1", "A3", "A5"):
            continue
        a = ep["arr"]
        for e in jump_events(ep):
            if e["cls"] != "late_missed":
                continue
            q, d = e["q"], 0
            res = "end"
            while q + d + 1 < len(a["cmd"]):
                d += 1
                qq = q + d
                if a["cmd"][qq] == JUMP:
                    res = f"jumped+{d}" + ("" if a["cue"][qq] == e["lab_cue"] else "_othercue")
                    break
                if a["off_lab"][qq]:
                    res = f"off+{d}"
                    break
            o = out[ep["rule"]]
            o[res] += 1
            o["ep_ok" if ep["correct"] else "ep_fail"] += 1
            o["first_used"] += bool(e["used"])
    return out


def early_steps(eps):
    """For each accepted early jump: how many cells before the landmark's read radius it was taken, and the label."""
    out = defaultdict(Counter)
    for ep in eps:
        a = ep["arr"]
        for e in jump_events(ep):
            if e["cls"] != "early":
                continue
            d = walk_steps_before_jump(ep, e["q"])
            o = out[ep["rule"]]
            o[f"cells_{d}"] += 1
            o["blank<0.5"] += e["blank"] < 0.5
            o["used"] += e["used"]
    return out


def label_audit(eps):
    """Per rule: the training labels of A1 / A3 / A5 by kind, used (in the loss under the run's masks) or masked."""
    out = {}
    for rule in ("A1", "A3", "A5"):
        es = [e for e in eps if e["rule"] == rule and "stage_pre" in e["arr"]]
        if not es:
            continue
        c = Counter()
        bl = defaultdict(Counter)
        for e in es:
            a = e["arr"]
            c["episodes"] += 1
            c["correct"] += e["correct"]
            cmd_lab = a["lab_cmd"] >= 0
            live = (a["stage_pre"] != DONE) | (a["lab_cmd"] != STAY)
            c["cmd_labels_used"] += int((a["cmd_used"] & live).sum())
            c["cmd_labels_masked"] += int((~a["cmd_used"] & live & cmd_lab).sum())
            reask = (a["lab_cmd"] == JUMP) & (a["pending_pre"] >= 0) & (a["stage_pre"] == WALK) & (a["off_lab"] == 0)
            c["reask_used"] += int((reask & a["cmd_used"]).sum())
            c["reask_masked"] += int((reask & ~a["cmd_used"]).sum())
            for b in a["blank"][reask & a["cmd_used"]]:
                bl["reask_used"][f"{min(int(b * 10), 9) / 10:.1f}"] += 1
            first = ((a["lab_cmd"] == JUMP) & (a["pending_pre"] < 0) & (a["stage_pre"] == WALK)
                     & (a["off_lab"] == 0) & (a["kind_pre"] >= 0))
            c["arrival_label"] += int(first.sum())
            c["arrival_label_pfc_walked"] += int((first & (a["cmd"] != JUMP)).sum())
            c["off_labels"] += int(((a["off_lab"] == 1) & live).sum())
            c["off_labels_used"] += int(((a["off_lab"] == 1) & live & a["cmd_used"]).sum())
            rerep = (a["stage_pre"] == ON) & (a["kind_pre"] == ANCHOR) & (a["last_pre"] >= 0) & (a["off_pre"] == 0)
            c["rereport_steps"] += int(rerep.sum())
            c["rereport_answer_labels"] += int((rerep & (a["lab_ans"] >= 0)).sum())
            c["answer_labels"] += int((a["lab_ans"] >= 0).sum())
            c["early_jumps"] += int((a["early"] == 1).sum())
            c["home_jumps"] += int((a["home"] == 1).sum())
            c["away_jumps"] += int(((a["away"] == 1) & (a["cmd"] == JUMP)).sum())
            on_jump = (a["stage_pre"] == ON) & (a["cmd"] == JUMP) & (a["off_pre"] == 0)
            c["jump_on_arrival_step"] += int(on_jump.sum())
            c["walk_steps_labelled"] += int(((a["stage_pre"] == WALK) & (a["lab_cmd"] < 4) & (a["off_lab"] == 0)).sum())
        out[rule] = {"counts": dict(c), "reask_used_blank": {k: dict(v) for k, v in bl.items()}}
    return out


def save(eps, path):
    rows, arrays = [], {}
    for i, ep in enumerate(eps):
        row = {k: v for k, v in ep.items() if k != "arr"}
        if ep["rule"] in ("A1", "A5"):
            row["first_deviation"] = classify_replay(ep)
        elif ep["rule"] == "A3":
            row["a3"] = classify_a3(ep)
        row["jumps"] = jump_events(ep)
        rows.append(row)
        for k, v in ep["arr"].items():
            arrays[f"{i}/{k}"] = np.asarray(v)
    (path.with_suffix(".jsonl")).write_text("".join(json.dumps(r, default=_js) + "\n" for r in rows))
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    return rows


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Counter):
        return dict(o)
    raise TypeError(type(o))


def print_summary(rows, eps, title):
    print(f"\n==== {title} ====")
    fd = defaultdict(Counter)
    for r in rows:
        key = (r.get("suite", "train"), r["rule"], r["L"])
        if r["rule"] in ("A1", "A5"):
            fd[key][r["first_deviation"]["kind"]] += 1
        elif r["rule"] == "A3":
            fd[key][r["a3"]["kind"]] += 1
    for key in sorted(fd):
        print(f"  {key}: {dict(fd[key])}")
    print("  jump events (rule, class): n | ok/fail eps | labels | used/masked | masks")
    for (rule, cls), t in sorted(event_table(eps).items()):
        print(f"    {rule} {cls:>20s}: n {t['n']:5d} | ok {t['ep_ok']:5d} fail {t['ep_fail']:4d} | "
              f"jump {t['lab_jump']:5d} walk {t['lab_walk']:5d} stay {t['lab_stay']:4d} | used {t['used']:5d} "
              f"masked {t['masked']:5d} | spam {t['m_spam']} early {t['m_early']} pend {t['m_pend']}")
    print("  late_missed follow-ups:", {k: dict(v) for k, v in late_followups(eps).items()})
    la = label_audit(eps)
    for rule, v in la.items():
        print(f"  label audit {rule}: {v['counts']}")
        print(f"    used re-ask JUMP labels by blank: {v['reask_used_blank']}")
    print("  early jumps:", {k: dict(v) for k, v in early_steps(eps).items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--run", type=Path, default=None, help="checkpoint run (default: the pack's ref-nine)")
    ap.add_argument("--suites", nargs="*", default=["dual", "single"])
    ap.add_argument("--rules", nargs="+", default=["A1", "A3", "A5"])
    ap.add_argument("--lengths", nargs="+", type=int, default=[4, 8, 12])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-check", dest="check", action="store_false")
    ap.add_argument("--audit-batches", type=int, default=0)
    ap.add_argument("--audit-lengths", nargs="+", type=int, default=None)
    ap.add_argument("--audit-seed", type=int, default=0)
    ap.add_argument("--audit-pos", action="store_true")
    ap.add_argument("--init-checkpoint", type=Path, default=None,
                    help="audit a different checkpoint file under the same config (e.g. the widened start)")
    ap.add_argument("--tag", default="v35_replay_diag")
    ap.add_argument("--reclassify", type=Path, default=None,
                    help="re-run the classification on a run directory's saved raw traces (no rollout)")
    args = ap.parse_args()
    torch.set_num_threads(2)
    if args.reclassify is not None:
        for name in ("pack_trace", "audit_trace"):
            raw = args.reclassify / f"{name}_raw.pkl"
            if raw.exists():
                eps = pickle.loads(raw.read_bytes())
                print_summary(save(eps, args.reclassify / name), eps, f"{name} (reclassified)")
        return
    if args.run is None:
        args.run = Path(json.loads((args.pack / "ref-nine/reference.json").read_text())["checkpoint"]).parents[1]
    model, pfc, c, ref = reference("nine", args.run)
    if args.init_checkpoint is not None:
        # the training start: the widened init checkpoint, with the frozen pretrained exit 1 the run loaded on top
        # (frozen during training, so final.pt holds the same exit 1 weight)
        w_exit1 = model.exit1.weight.detach().clone()
        info = dual.init_from_checkpoint(args.init_checkpoint, model, pfc)
        with torch.no_grad():
            model.exit1.weight.copy_(w_exit1)
        ref["audited_checkpoint"] = str(args.init_checkpoint)
        ref["init_info"] = str(info)
        args.check = False
    out = new_run_dir(args.tag)
    write_run_meta(out, {**vars(args), "pack": str(args.pack), "run": str(args.run),
                         "init_checkpoint": str(args.init_checkpoint)}, 0,
                   extra={"sys_executable": sys.executable, "hpcpfc_lab_file": hpcpfc_lab.__file__,
                          "torch": torch.__version__, "reference": ref, "argv": sys.argv})
    print(out, flush=True)
    if args.suites and args.init_checkpoint is None:
        _, eps = trace_pack(args, model, pfc, c)
        (out / "pack_trace_raw.pkl").write_bytes(pickle.dumps(eps))
        rows = save(eps, out / "pack_trace")
        print_summary(rows, eps, f"dev pack, checkpoint {ref['checkpoint']}")
    if args.audit_batches:
        eps = audit(args, model, pfc, c)
        (out / "audit_trace_raw.pkl").write_bytes(pickle.dumps(eps))
        rows = save(eps, out / "audit_trace")
        print_summary(rows, eps, f"training-distribution audit ({args.audit_batches} batches)")


if __name__ == "__main__":
    main()
