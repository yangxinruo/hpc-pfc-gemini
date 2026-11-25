"""v3-M1 checks without training (docs/PLAN.md "v3.x 探索线", milestone v3-M1; task spec v2.0): the route tasks with
their scripted controllers through the complete step(), and the two controls.

    routes     statistics of the generated routes and questions (no model): x segments, turning landmarks, routes that
               come back next to themselves; B0: how often the stop site holds a landmark; B2: how many questions have
               an answer that is not X's neighbour on the route, and how far the walk is
    ceiling    the scripted controller in PFC's place on every (rule, L, delay, region, item set). Expected: every
               episode right (the model has no noise and a jump lands exactly). Criteria: episode accuracy >= pass_acc
               in every condition; the controller never needs more steps than oracle_steps (which sets the query
               length), never leaves its track and never loses a walk; the study leaves the route's headings on the
               landmark cells (none leaving END) and L + 2 cells in use
    hpc_alone  the two fixed drivers that ignore the rule (tasks.route_oracle.HPCAloneRoute): "here" (no command) and
               "begin_plus_x" (cue BEGIN + jump, then +x). By construction "here" does B0 and no driver does a replay
               rule; the other numbers are chance levels (reported). For "begin_plus_x" on A1 also how many landmarks
               it reads in order before it walks off the route
    pfc_alone  the scripted controller on the model with the pfc_alone lesion (in the query phase PFC reads nothing
               from HPC and its commands do not move MEC). The controller keeps nothing of the study itself, so this
               is near 0 by construction; what a PFC that remembers the study itself can do needs training (v3-M3).
               Criterion: the pointer does not move in the query
    recovery   one random wrong command (a move, or a jump to a random landmark of the route) at a random step before
               the controller's last answer; the controller goes on from what it reads. Criteria: the single-answer
               rules end right; the replay rules end right once the repeated reports of a jump back are dropped
               (under the spec's scoring a replay episode with an extra jump is wrong by definition; both reported)
    examples   one recorded episode per rule, for the figures

Each condition draws its episodes from make_rng(seed, check, rule, L, delay, region, item set), so the results do not
depend on the order of the loops.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import PRESETS, ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.mec import JUMP
from hpcpfc_lab.tasks.route import (REPLAY_RULES, RULES, RouteBatch, RouteParams, b2_questions, carried_walk,
                                    make_route_batch, near_not_adjacent, none_index, oracle_steps, random_route,
                                    route_headings)
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_oracle import (HPC_ALONE_VARIANTS, ControllerParams, HPCAloneRoute, RouteOracle,
                                           RouteOraclePFC, RoutePerturbPFC)
from hpcpfc_lab.tasks.seq import make_rng

CHECKS = ("routes", "ceiling", "hpc_alone", "pfc_alone", "recovery", "examples")
KEY = {"ceiling": 0, "hpc_alone": 10, "pfc_alone": 20, "recovery": 30, "routes": 40, "examples": 50}
RECOVERY_RULES = tuple(r for r in RULES if r != "B0")      # B0 has no command to get wrong before its answer


@dataclass(frozen=True)
class V3M1Params:
    """n_per_condition: episodes per (rule, L, delay, region, item set), run as one batch.
    control_delays / control_segments / control_items: the delays (B0: carried segments) and item sets of the control
    conditions (hpc_alone, pfc_alone); every L and both regions are run.
    recovery_lengths, n_recovery: L values and episodes per (rule, L) of the recovery check (delay 0, training region
    and items); recovery_extra: query steps added so that every recovery can finish.
    n_route_stats: routes per (L, region) of the route statistics. example_L: L of the recorded examples.
    pass_acc: the ceiling's pass line on the episode accuracy of every condition."""

    n_per_condition: int = 64
    control_delays: tuple = (0, 20)
    control_segments: tuple = (1, 3)
    control_items: tuple = ("train",)
    recovery_lengths: tuple = (4, 8, 12)
    n_recovery: int = 128
    recovery_extra: int = 30
    n_route_stats: int = 2000
    example_L: int = 6
    pass_acc: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> V3M1Params:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("control_delays", "control_segments", "recovery_lengths"):
            if k in kw:
                kw[k] = tuple(int(c) for c in kw[k])
        if "control_items" in kw:
            kw["control_items"] = tuple(kw["control_items"])
        return cls(**kw)


def load_v3_m1_config(path) -> tuple[ModelConfig, RouteParams, ControllerParams, V3M1Params, list[int], dict]:
    """The model is a preset of model.config.PRESETS ("preset") plus changes ("model")."""
    raw = load_json(path)
    preset = raw.get("preset", "v3.3")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r} in {path}")
    changes = {k: v for k, v in raw.get("model", {}).items() if not k.startswith("_")}
    cfg = model_config_from_dict({**PRESETS[preset], **changes}, str(path))
    return (cfg, RouteParams.from_dict(raw.get("route", {})), ControllerParams.from_dict(raw.get("controller", {})),
            V3M1Params.from_dict(raw.get("v3_m1", {})), [int(s) for s in raw["seeds"]], raw)


# ---- helpers --------------------------------------------------------------------------------------------------------

def batch_for(model, rp: RouteParams, rule: str, L: int, delay: int, B: int, rng, region: str, items: str,
              extra_slack: int = 0) -> RouteBatch:
    E = model.cortex.E.cpu().numpy() if items in rp.resample_sets else None
    return make_route_batch(rule, L, delay, B, rng, model.cfg.n_items, rp, region, items, E, extra_slack=extra_slack)


def conditions(rp: RouteParams, rule: str, delays=None, segments=None, items=None):
    """(L, delay, region index, region, item set index, item set) of a rule; B0's delay is its carried segments."""
    for L in rp.lengths:
        for delay in (segments or rp.b0_segments) if rule == "B0" else (delays or rp.delays):
            for ri, region in enumerate(rp.regions):
                for ii, name in enumerate(rp.item_sets):
                    if items is None or name in items:
                        yield L, int(delay), ri, region, ii, name


def study_checks(b: RouteBatch, rec) -> dict:
    """What the study left in the memory: the route's headings on the landmark cells (allocated in route order), no
    departure heading on END, and L + 2 cells in use (nothing was written after the study)."""
    mem = rec.final.mem
    n = b.L + 2
    v_in, v_out = route_headings(b.route)
    dt = mem.V_in.dtype
    headings = (torch.equal(mem.V_in[:, :n], torch.as_tensor(v_in, dtype=dt))
                and torch.equal(mem.V_out[:, :n], torch.as_tensor(v_out, dtype=dt)))
    return {"headings_ok": bool(headings), "end_has_no_departure": bool((mem.V_out[:, n - 1] == 0).all()),
            "n_cells_ok": mem.n_used.tolist() == [n] * b.B}


def controller_stats(orc: RouteOracle) -> dict:
    steps = orc.done_q + 1
    hops = [q2 - q1 for r in orc.reports for (q1, _), (q2, _) in zip(r[:-1], r[1:])]
    return {"steps_mean": float(steps.mean()), "steps_max": int(steps.max()), "unfinished": int((orc.done_q < 0).sum()),
            "hop_mean": float(np.mean(hops)) if hops else None, "hop_max": int(max(hops)) if hops else None,
            "n_off": int(orc.n_off.sum()), "n_lost": int(orc.n_lost.sum()), "n_stuck": int(orc.stuck.sum())}


def read_order(b: RouteBatch, pred: np.ndarray) -> list[np.ndarray]:
    """Per episode, the items a driver read in order once its first command has acted: its answers from t_act + 1 on
    with "nothing", the steps without an answer and immediate repeats dropped. (The answer at t_act itself is what was
    read where the delay left the pointer, before any command.)"""
    none = none_index(b.n_items)
    out = []
    for i in range(b.B):
        s = pred[b.t_act + 1:, i]
        s = s[(s >= 0) & (s != none)]
        keep = np.ones(len(s), dtype=bool)
        keep[1:] = s[1:] != s[:-1]
        out.append(s[keep])
    return out


def prefix_read(b: RouteBatch, pred: np.ndarray) -> np.ndarray:
    """(B,) leading entries of the episode's answer sequence that read_order reproduces."""
    out = np.zeros(b.B, dtype=np.int64)
    for i, seq in enumerate(read_order(b, pred)):
        target = b.answers[i, :b.n_ans[i]]
        n = min(len(seq), len(target))
        same = seq[:n] == target[:n]
        out[i] = n if same.all() else int(np.argmin(same))
    return out


# ---- checks ---------------------------------------------------------------------------------------------------------

def check_routes(rp: RouteParams, prm: V3M1Params, seed: int) -> dict:
    rows = []
    for L in rp.lengths:
        for ri, (region, cols) in enumerate(rp.regions.items()):
            rng = make_rng(seed, KEY["routes"], L, ri)
            n = prm.n_route_stats
            routes = np.stack([random_route(rng, L + 2, cols, rp.n_sites) for _ in range(n)])
            d = np.diff(routes, axis=1)
            turns = np.any(d[:, 1:] != d[:, :-1], axis=-1)
            occupied = {}
            for seg in rp.b0_segments:
                end = carried_walk(rng, routes[:, -1], seg, cols, rp.n_sites)[:, -1]
                occupied[str(seg)] = float((routes == end[:, None, :]).all(axis=-1).any(axis=1).mean())
            far_frac, has_far, sites = [], [], []
            for r in routes:
                qs = b2_questions(r, cols, rp.n_sites)
                far = [abs(q[2] - q[0]) > 1 for q in qs]
                far_frac.append(np.mean(far))
                has_far.append(any(far))
                sites += [q[3] for q in qs]
            rows.append({"L": L, "region": region, "n": n, "x_segment_frac": float(np.mean(d[..., 0] != 0)),
                         "turn_frac": float(turns.mean()),
                         "near_not_adjacent_frac": float(np.mean([near_not_adjacent(r) for r in routes])),
                         "b0_occupied": occupied, "b2_far_frac_uniform": float(np.mean(far_frac)),
                         "b2_routes_with_far": float(np.mean(has_far)), "b2_sites_mean": float(np.mean(sites)),
                         "b2_sites_max": int(max(sites))})
    return {"rows": rows}


def check_ceiling(model, rp: RouteParams, cp: ControllerParams, prm: V3M1Params, seed: int) -> dict:
    rows = []
    for ki, rule in enumerate(RULES):
        for L, delay, ri, region, ii, items in conditions(rp, rule):
            b = batch_for(model, rp, rule, L, delay, prm.n_per_condition, make_rng(seed, KEY["ceiling"], ki, L, delay,
                                                                                    ri, ii), region, items)
            orc = RouteOracle(b, model, cp)
            rec, sc = run_and_score(model, RouteOraclePFC(model, orc), b)
            row = {"rule": rule, "L": L, "delay": delay, "D": b.D, "region": region, "items": items, "n": b.B,
                   "n_from_set": b.n_from_set, "episode_acc": sc["episode_acc"], "lenient_acc": sc["lenient_acc"],
                   "n_wrong": int((~sc["episode_correct"]).sum()), "oracle_steps": oracle_steps(rule, L, rp, b.cols),
                   "T_q": b.T_q, "T": b.T, **controller_stats(orc), **study_checks(b, rec)}
            if rule == "B2":
                row["far_frac"] = float(b.far.mean())
            if rule == "B0":
                row["occupied_frac"] = float((b.answer_slot >= 0).mean())
            rows.append(row)
    return {"rows": rows}


def _control_conditions(rp: RouteParams, prm: V3M1Params, rule: str):
    return conditions(rp, rule, prm.control_delays, prm.control_segments, prm.control_items)


def check_hpc_alone(model, rp: RouteParams, cp: ControllerParams, prm: V3M1Params, seed: int) -> dict:
    rows = []
    for vi, variant in enumerate(HPC_ALONE_VARIANTS):
        for ki, rule in enumerate(RULES):
            for L, delay, ri, region, ii, items in _control_conditions(rp, prm, rule):
                rng = make_rng(seed, KEY["hpc_alone"] + vi, ki, L, delay, ri, ii)
                b = batch_for(model, rp, rule, L, delay, prm.n_per_condition, rng, region, items)
                rec, sc = run_and_score(model, HPCAloneRoute(model, b, variant, cp), b)
                row = {"variant": variant, "rule": rule, "L": L, "delay": delay, "region": region, "items": items,
                       "n": b.B, "episode_acc": sc["episode_acc"]}
                if rule in REPLAY_RULES:
                    row["prefix_read_mean"] = float(prefix_read(b, rec.pred).mean())
                    row["all_read_in_order"] = float((prefix_read(b, rec.pred) == b.n_ans).mean())
                rows.append(row)
    return {"rows": rows}


def check_pfc_alone(model, rp: RouteParams, cp: ControllerParams, prm: V3M1Params, seed: int) -> dict:
    lesioned = build_model(model.cfg.replace(lesion="pfc_alone"), seed)
    rows = []
    for ki, rule in enumerate(RULES):
        for L, delay, ri, region, ii, items in _control_conditions(rp, prm, rule):
            rng = make_rng(seed, KEY["pfc_alone"], ki, L, delay, ri, ii)
            b = batch_for(lesioned, rp, rule, L, delay, prm.n_per_condition, rng, region, items)
            orc = RouteOracle(b, lesioned, cp)
            rec, sc = run_and_score(lesioned, RouteOraclePFC(lesioned, orc), b)
            rows.append({"rule": rule, "L": L, "delay": delay, "region": region, "items": items, "n": b.B,
                         "episode_acc": sc["episode_acc"],
                         "moved": bool((rec.pos[b.t_query:] != rec.pos[b.t_query - 1]).any())})
    return {"rows": rows}


def check_recovery(model, rp: RouteParams, cp: ControllerParams, prm: V3M1Params, seed: int) -> dict:
    region, items = list(rp.regions)[0], list(rp.item_sets)[0]
    rows = []
    for rule in RECOVERY_RULES:
        ki = RULES.index(rule)
        for L in prm.recovery_lengths:
            rng = make_rng(seed, KEY["recovery"], ki, L)
            b = batch_for(model, rp, rule, L, 0, prm.n_recovery, rng, region, items, prm.recovery_extra)
            # the unperturbed run gives each episode's last answer step; the wrong command comes before it
            ref = RouteOracle(b, model, cp)
            _, ref_sc = run_and_score(model, RouteOraclePFC(model, ref), b)
            q_star = rng.integers(0, np.maximum(ref.done_q, 1))
            orc = RouteOracle(b, model, cp)
            pert = RoutePerturbPFC(RouteOraclePFC(model, orc), b, q_star, rng)
            _, sc = run_and_score(model, pert, b)
            right = sc["lenient_correct"]
            extra = orc.done_q - ref.done_q
            fits = right & (orc.done_q >= 0) & (orc.done_q < oracle_steps(rule, L, rp, b.cols) + rp.query_slack)
            jump = pert.new_cmd == JUMP
            rows.append({"rule": rule, "L": L, "n": b.B, "ref_acc": ref_sc["episode_acc"],
                         "strict_acc": sc["episode_acc"], "lenient_acc": sc["lenient_acc"],
                         "n_wrong": int((~right).sum()), "unfinished": int((orc.done_q < 0).sum()),
                         "within_T_q": float(fits.mean()),
                         "extra_mean": float(extra[right].mean()) if right.any() else None,
                         "extra_max": int(extra[right].max()) if right.any() else None,
                         "frac_jump": float(jump.mean()),
                         "acc_wrong_jump": float(right[jump].mean()) if jump.any() else None,
                         "acc_wrong_move": float(right[~jump].mean()) if (~jump).any() else None,
                         "n_lost": int(orc.n_lost.sum()), "n_stuck": int(orc.stuck.sum())})
    return {"rows": rows}


def record_examples(model, rp: RouteParams, cp: ControllerParams, prm: V3M1Params, seed: int) -> dict:
    """One episode per rule in the first region with the fixed embedding (so item indices are those of E): the route,
    the question and what the pointer did, as plain lists. B2: an episode with a far answer if there is one."""
    region = list(rp.regions)[0]
    items = next((n for n in rp.item_sets if n not in rp.resample_sets), list(rp.item_sets)[0])
    L = prm.example_L
    out = {}
    for ki, rule in enumerate(RULES):
        delay = rp.b0_segments[-1] if rule == "B0" else rp.delays[0]
        b = batch_for(model, rp, rule, L, delay, 8, make_rng(seed, KEY["examples"], ki), region, items)
        orc = RouteOracle(b, model, cp)
        rec, sc = run_and_score(model, RouteOraclePFC(model, orc), b)
        i = int(np.argmax(b.far)) if rule == "B2" else (int(np.argmax(b.answer_slot >= 0)) if rule == "B0" else 0)
        out[rule] = {"L": L, "region": region, "cols": list(b.cols), "route": rp.cells(b.route[i]).tolist(),
                     "tokens": b.tokens[i].tolist(), "walk": rp.cells(b.walk[i]).tolist(), "x_slot": int(b.x_slot[i]),
                     "k": int(b.k[i]), "d": int(b.d[i]), "answer_slot": int(b.answer_slot[i]),
                     "answers": b.answers[i, :b.n_ans[i]].tolist(), "n_study": b.n_study, "t_query": b.t_query,
                     "t_act": b.t_act, "T": b.T, "pos": rec.pos[:, i].tolist(), "cmd": rec.cmd[:, i].tolist(),
                     "cue": rec.cue[:, i].tolist(), "pred": rec.pred[:, i].tolist(),
                     "real_move": (b.move[:, i] >= 0).tolist(), "obs": b.obs[:, i].tolist(),
                     "blank": rec.blank[:, i].tolist(), "answer_step": int(sc["answer_step"][i]),
                     "done_q": int(orc.done_q[i]), "correct": bool(sc["episode_correct"][i])}
    return out


def run_v3_m1(cfg: ModelConfig, rp: RouteParams, cp: ControllerParams, prm: V3M1Params, seed: int,
              checks=None) -> dict:
    model = build_model(cfg, seed)
    out = {}
    with torch.no_grad():
        for name in (checks or CHECKS):
            if name == "routes":
                out[name] = check_routes(rp, prm, seed)
            elif name == "examples":
                out[name] = record_examples(model, rp, cp, prm, seed)
            else:
                fn = {"ceiling": check_ceiling, "hpc_alone": check_hpc_alone, "pfc_alone": check_pfc_alone,
                      "recovery": check_recovery}[name]
                out[name] = fn(model, rp, cp, prm, seed)
    return out


def evaluate(res: dict, prm: V3M1Params) -> dict[str, bool]:
    v = {}
    if "ceiling" in res:
        rows = res["ceiling"]["rows"]
        v["ceiling: episode acc >= pass_acc in every condition"] = all(r["episode_acc"] >= prm.pass_acc for r in rows)
        v["ceiling: steps <= oracle_steps (which sets the query length)"] = all(
            r["steps_max"] <= r["oracle_steps"] and r["unfinished"] == 0 for r in rows)
        v["ceiling: the controller never left its track or lost a walk"] = all(
            r["n_off"] == 0 and r["n_lost"] == 0 and r["n_stuck"] == 0 for r in rows)
        v["study: the route's headings on the landmark cells, none leaving END, L + 2 cells"] = all(
            r["headings_ok"] and r["end_has_no_departure"] and r["n_cells_ok"] for r in rows)
    if "hpc_alone" in res:
        rows = res["hpc_alone"]["rows"]
        v["HPC alone (here): B0 right in every condition"] = all(
            r["episode_acc"] == 1.0 for r in rows if r["variant"] == "here" and r["rule"] == "B0")
        v["HPC alone: no replay episode right (both drivers)"] = all(
            r["episode_acc"] == 0.0 for r in rows if r["rule"] in REPLAY_RULES)
    if "pfc_alone" in res:
        v["PFC alone: the pointer does not move in the query"] = all(not r["moved"] for r in res["pfc_alone"]["rows"])
    if "recovery" in res:
        rows = res["recovery"]["rows"]
        v["recovery: single-answer rules right after one wrong command"] = all(
            r["lenient_acc"] == 1.0 for r in rows if r["rule"] not in REPLAY_RULES)
        v["recovery: replay rules right once repeated reports are dropped"] = all(
            r["lenient_acc"] == 1.0 for r in rows if r["rule"] in REPLAY_RULES)
    return v
