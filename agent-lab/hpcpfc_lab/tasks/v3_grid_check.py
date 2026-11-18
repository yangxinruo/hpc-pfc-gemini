"""Checks without training of the field grid (tasks.route_grid; docs/decisions.md 2026-11-18): the scripted controller
of every cell through the complete step().

    ceiling    GridOracle in PFC's place on every (cell, L, delay, region), objects of the training set with fresh
               embeddings per episode (as in training), k uniform on 1 .. L (the k column, also beyond training's 6).
               Expected: every episode right, by construction (the model has no noise and a jump lands exactly).
               Criteria per condition: episode accuracy >= pass_acc; the controller never needs more steps than
               grid_oracle_steps (which sets the query length), never leaves its track, never loses a walk, never gets
               stuck; a replay cell reports exactly its n_ans landmarks; the study leaves the route's headings on the
               landmark cells and L + 2 cells in use
    recovery   one random wrong command (a move, or a jump to a random landmark of the route) at a random step before
               the controller's last answer; the controller goes on from what it reads. Criterion: every episode right
               once the repeated reports of a jump back are dropped (`lenient`; under the spec's scoring a replay
               episode with an extra jump is wrong by definition; both reported)

Each condition draws its episodes from make_rng(seed, KEY[check], cell index, L, delay, region index), so the results
do not depend on the order of the loops.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import PRESETS, ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.mec import JUMP
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_grid import (CELL_NAMES, GridOracle, GridParams, grid_oracle_steps, make_grid_batch)
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOraclePFC, RoutePerturbPFC
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.v3_m1_check import controller_stats, study_checks

CHECKS = ("ceiling", "recovery")
KEY = {"ceiling": 0, "recovery": 30}


@dataclass(frozen=True)
class GridCheckParams:
    """n_per_condition: episodes per (cell, L, delay, region), one batch. regions, items: the regions run and the
    item set. recovery_lengths, n_recovery: L values and episodes per (cell, L) of the recovery check (delay 0,
    training region); recovery_extra: query steps added so that every recovery can finish. pass_acc: the ceiling's
    criterion (expected: every episode right)."""

    n_per_condition: int = 64
    regions: tuple = ("train", "test")
    items: str = "train"
    recovery_lengths: tuple = (2, 5, 8)
    n_recovery: int = 128
    recovery_extra: int = 30
    pass_acc: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> GridCheckParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("regions", "recovery_lengths"):
            if k in kw:
                kw[k] = tuple(kw[k])
        return cls(**kw)


def load_grid_check_config(path):
    """(model config, RouteParams, ControllerParams, GridParams, GridCheckParams, seeds, raw)."""
    raw = load_json(path)
    preset = raw.get("preset", "v3.3")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    cfg: ModelConfig = model_config_from_dict({**PRESETS[preset], **strip(raw.get("model", {}))}, "grid_check")
    return (cfg, RouteParams.from_dict(raw.get("route", {})), ControllerParams.from_dict(raw.get("controller", {})),
            GridParams.from_dict(raw.get("grid", {})), GridCheckParams.from_dict(raw.get("check", {})),
            [int(s) for s in raw.get("seeds", [0])], raw)


def _batch(model, rp, gp, cell, L, delay, B, rng, region, items, extra_slack=0):
    E = model.cortex.E.cpu().numpy()
    return make_grid_batch(cell, L, delay, B, rng, model.cfg.n_items, rp, gp, region, items, E,
                           extra_slack=extra_slack)


def check_ceiling(model, rp: RouteParams, cp: ControllerParams, gp: GridParams, prm: GridCheckParams,
                  seed: int) -> dict:
    rows = []
    for ci, cell in enumerate(CELL_NAMES):
        for L in rp.lengths:
            for delay in rp.delays:
                for ri, region in enumerate(prm.regions):
                    b = _batch(model, rp, gp, cell, L, delay, prm.n_per_condition,
                               make_rng(seed, KEY["ceiling"], ci, L, delay, ri), region, prm.items)
                    orc = GridOracle(b, model, cp)
                    rec, sc = run_and_score(model, RouteOraclePFC(model, orc), b)
                    reports_ok = (not b.replay) or [len(r) for r in orc.reports] == list(b.n_ans)
                    rows.append({"cell": cell, "L": int(L), "delay": int(delay), "region": region, "n": b.B,
                                 "acc": sc["episode_acc"], "lenient_acc": sc["lenient_acc"],
                                 "n_wrong": int((~sc["episode_correct"]).sum()),
                                 "oracle_steps": grid_oracle_steps(cell, L, rp), "T_q": b.T_q, "T": b.T,
                                 "reports_ok": bool(reports_ok), "k_max_drawn": int(b.k.max()),
                                 **controller_stats(orc), **study_checks(b, rec)})
    return {"rows": rows}


def check_recovery(model, rp: RouteParams, cp: ControllerParams, gp: GridParams, prm: GridCheckParams,
                   seed: int) -> dict:
    rows = []
    for ci, cell in enumerate(CELL_NAMES):
        for L in prm.recovery_lengths:
            rng = make_rng(seed, KEY["recovery"], ci, L)
            b = _batch(model, rp, gp, cell, L, 0, prm.n_recovery, rng, prm.regions[0], prm.items, prm.recovery_extra)
            ref = GridOracle(b, model, cp)       # the unperturbed run gives each episode's last answer step
            _, ref_sc = run_and_score(model, RouteOraclePFC(model, ref), b)
            q_star = rng.integers(0, np.maximum(ref.done_q, 1))
            orc = GridOracle(b, model, cp)
            pert = RoutePerturbPFC(RouteOraclePFC(model, orc), b, q_star, rng)
            _, sc = run_and_score(model, pert, b)
            right = sc["lenient_correct"]
            jump = pert.new_cmd == JUMP
            extra = orc.done_q - ref.done_q
            rows.append({"cell": cell, "L": int(L), "n": b.B, "ref_acc": ref_sc["episode_acc"],
                         "strict_acc": sc["episode_acc"], "lenient_acc": sc["lenient_acc"],
                         "n_wrong": int((~right).sum()), "unfinished": int((orc.done_q < 0).sum()),
                         "extra_max": int(extra[right].max()) if right.any() else None,
                         "frac_jump": float(jump.mean()),
                         "acc_wrong_jump": float(right[jump].mean()) if jump.any() else None,
                         "acc_wrong_move": float(right[~jump].mean()) if (~jump).any() else None,
                         "n_lost": int(orc.n_lost.sum()), "n_stuck": int(orc.stuck.sum())})
    return {"rows": rows}


def run_grid_checks(cfg, rp, cp, gp, prm, seed: int, checks=CHECKS, log=print) -> dict:
    model = build_model(cfg, seed)
    out = {}
    for name, fn in (("ceiling", check_ceiling), ("recovery", check_recovery)):
        if name in checks:
            out[name] = fn(model, rp, cp, gp, prm, seed)
            log(f"seed {seed}: {name} done ({len(out[name]['rows'])} conditions)")
    return out


def evaluate(res: dict, prm: GridCheckParams) -> dict[str, bool]:
    """Pass / fail of each criterion of one seed's results (module docstring)."""
    v = {}
    if "ceiling" in res:
        R = res["ceiling"]["rows"]
        v["ceiling: accuracy"] = all(r["acc"] >= prm.pass_acc for r in R)
        v["ceiling: within the query"] = all(r["unfinished"] == 0 and r["steps_max"] <= r["oracle_steps"] for r in R)
        v["ceiling: on track"] = all(r["n_off"] == 0 and r["n_lost"] == 0 and r["n_stuck"] == 0 for r in R)
        v["ceiling: replay reports"] = all(r["reports_ok"] for r in R)
        v["ceiling: study"] = all(r["headings_ok"] and r["end_has_no_departure"] and r["n_cells_ok"] for r in R)
    if "recovery" in res:
        v["recovery: lenient"] = all(r["n_wrong"] == 0 for r in res["recovery"]["rows"])
    return v
