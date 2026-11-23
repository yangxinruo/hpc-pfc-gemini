"""v3.4-M0 check E: do the checkpoints trained on the slot layer carry over to the fields layer without training?
(model spec v3.4 section 10.)

A finished training run's final checkpoint (PFC's parameters; exit 1's P_r as the run's config sets it up) is put on
a model that differs from the run's own in the given fields of ModelConfig only (an "arm": e.g. memory "fields" with
jump_decode "stored"), and the run's final evaluation is run again. PFC reads the same inputs from either CA1 layer,
so the parameters fit as they are. The episodes come from the final evaluation's own random stream and PFC's noise
from its forked generator, so every arm sees the same episodes and the same noise, and the arm that changes nothing
("slots") gives the run's own numbers again.

Kinds of source runs:
    route   scripts/v3_m3_train.py (six route tasks; tasks.route_train); "resample_sets" as scripts/v3_m3_reeval.py
    space   scripts/v3_m4_train.py (nine tasks; tasks.route_space_train)
    grid    scripts/v3_grid_train.py (the composition grid; tasks.route_grid_train, on lab/v3-compose only)
The stage-C runs are of kind "route" with RouteParams.cue_steps, which lab/v3-stage-c adds. Those two groups are
therefore evaluated from a checkout of their own branch with this milestone's commits on top (handoff
2026-11-22_v34-m0-ca1-fields.md).
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import numpy as np

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.tasks.m2_train import load_params

KINDS = ("route", "space", "grid")
ROW_KEY = ("split", "L", "rule", "delay_index")


def source_config(run_dir: Path, changes: dict, resample_sets=None, final_n: int | None = None) -> tuple[dict, int]:
    """The run's config with the arm's model changes (and the evaluation's own settings), and the run's seed."""
    meta = json.loads((Path(run_dir) / "run_meta.json").read_text())
    raw = copy.deepcopy(meta["config"])
    raw.setdefault("model", {}).update(changes)
    if resample_sets is not None:
        raw.setdefault("route", {})["resample_sets"] = list(resample_sets)
    if final_n is not None:
        raw.setdefault("eval", {})["final_n"] = int(final_n)
    return raw, int(meta["seed"])


def evaluate_checkpoint(run_dir: Path, kind: str, changes: dict, resample_sets=None, final_n: int | None = None,
                        checkpoint: str = "final.pt") -> dict:
    """The final evaluation of a run's checkpoint on the run's model with `changes` to its ModelConfig.
    Returns {"rows" (one per (split, L, rule, delay), with the per-episode outcomes "ok"), "seconds", "step", "seed",
    "learned" (the run's own "learned" verdict on these rows), "model" (the evaluated ModelConfig)}."""
    run_dir = Path(run_dir)
    raw, seed = source_config(run_dir, changes, resample_sets, final_n)
    if kind == "route":
        from hpcpfc_lab.tasks import route_train as rt

        c = rt.load_route_train_config(raw)
        model = build_model(c.model, seed)
        rt.setup_exit1(model, c.exit1, seed)
        pfc = rt.make_route_pfc(model, seed)
        ck = load_params(run_dir / "checkpoints" / checkpoint, model, pfc)
        fe = rt.final_eval(model, pfc, c, seed)
        verdict, _ = rt.final_report(fe, c, raw, seed, {"step": int(ck["step"]), "stop": ck.get("stop")})
    elif kind == "space":
        from hpcpfc_lab.tasks import route_space_train as st
        from hpcpfc_lab.tasks.route_train import setup_exit1

        c = st.load_space_train_config(raw)
        model = build_model(c.model, seed)
        pfc = st.make_space_pfc(model, c.route, seed)
        setup_exit1(model, c.exit1, seed)
        ck = load_params(run_dir / "checkpoints" / checkpoint, model, pfc)
        fe = st.final_eval(model, pfc, c, seed)
        verdict, _ = st.final_report(fe, c, raw, seed, {"step": int(ck["step"]), "stop": ck.get("stop")})
    elif kind == "grid":
        try:
            from hpcpfc_lab.tasks import route_grid_train as gt
        except ImportError as err:
            raise RuntimeError("kind 'grid' needs tasks.route_grid_train, which is on lab/v3-compose") from err
        from hpcpfc_lab.tasks.route_train import setup_exit1

        c = gt.load_grid_train_config(raw)
        model = build_model(c.model, seed)
        pfc = gt.make_grid_pfc(model, c.grid, seed)
        setup_exit1(model, c.exit1, seed)
        ck = load_params(run_dir / "checkpoints" / checkpoint, model, pfc)
        fe = gt.final_eval(model, pfc, c, seed)
        verdict, _ = gt.final_report(fe, c, raw, seed, {"step": int(ck["step"]), "stop": ck.get("stop"),
                                                        "anneal_from": ck.get("anneal_from")})
    else:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    return {"rows": fe["rows"], "seconds": fe["seconds"], "step": int(ck["step"]), "seed": seed, "learned": verdict,
            "model": dataclasses.asdict(c.model)}


def same_as_stored(rows: list[dict], stored_path: Path) -> tuple[int, int] | None:
    """How many of `rows` have exactly the per-episode outcomes of the row with the same (split, L, rule, delay) in
    a stored final_eval.json; None if there is no such file."""
    if not Path(stored_path).exists():
        return None
    ref = {tuple(r[k] for k in ROW_KEY): r for r in json.loads(Path(stored_path).read_text())["rows"]}
    same = sum(int(ref.get(tuple(r[k] for k in ROW_KEY), {}).get("ok") == r["ok"]) for r in rows)
    return same, len(rows)


def _by(rows: list[dict], base: list[dict] | None, keys: tuple) -> list[dict]:
    """Accuracy per group of `keys`; with `base` (rows of the same episodes) also its accuracy and the episodes that
    changed (lost: right on the base, wrong here; gained: the other way)."""
    by_key = {tuple(r[k] for k in ROW_KEY): r for r in base} if base is not None else None
    acc = {}
    for r in rows:
        t = acc.setdefault(tuple(r[k] for k in keys), {"n": 0, "correct": 0, "base": 0, "lost": 0, "gained": 0})
        ok = np.asarray(r["ok"], dtype=bool)
        t["n"] += len(ok)
        t["correct"] += int(ok.sum())
        if by_key is not None:
            b = by_key.get(tuple(r[k] for k in ROW_KEY))
            if b is None or len(b["ok"]) != len(ok):
                raise ValueError(f"no base row of the same episodes for {tuple(r[k] for k in ROW_KEY)}")
            ok0 = np.asarray(b["ok"], dtype=bool)
            t["base"] += int(ok0.sum())
            t["lost"] += int((ok0 & ~ok).sum())
            t["gained"] += int((~ok0 & ok).sum())
    out = []
    for key, t in sorted(acc.items()):
        row = {**dict(zip(keys, key)), "n": t["n"], "acc": t["correct"] / t["n"]}
        if by_key is not None:
            row.update(base_acc=t["base"] / t["n"], lost=t["lost"], gained=t["gained"])
        out.append(row)
    return out


def summarize(rows: list[dict], base: list[dict] | None = None) -> dict:
    """Accuracy over everything, per rule, per (rule, L), per split and per (split, rule), against the base rows; for
    the grid (rows with "held_out") also per trained / held-out cell."""
    out = {"all": _by(rows, base, ())[0], "rule": _by(rows, base, ("rule",)), "rule_L": _by(rows, base, ("rule", "L")),
           "split": _by(rows, base, ("split",)), "split_rule": _by(rows, base, ("split", "rule"))}
    if rows and "held_out" in rows[0]:
        out["held_out"] = _by(rows, base, ("held_out",))
    return out


def outcomes(rows: list[dict]) -> np.ndarray:
    """Every episode's outcome in the order of the rows, as uint8."""
    return np.concatenate([np.asarray(r["ok"], dtype=np.uint8) for r in rows])


def light(rows: list[dict]) -> list[dict]:
    """The rows without their per-episode lists."""
    drop = ("ok", "lenient_ok", "k", "far", "has_item")
    return [{k: v for k, v in r.items() if k not in drop and not isinstance(v, (list, dict))} for r in rows]
