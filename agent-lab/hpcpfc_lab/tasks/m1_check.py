"""M1 checks without training (docs/PLAN.md, milestone M1): stage A's oracle ceiling, HPC alone, and recovery from
any state.

    ceiling    the oracle in PFC's place on every (rule, L, D, region, item set); A4 with both strategies.
               Criteria: episode accuracy >= pass_acc in every condition; every wrong episode has a slot on one of
               the scaffold's non-fixed points (a jump there lands elsewhere, as in M0 check 4); the oracle never
               needs more query steps than oracle_steps(rule, L) (which sets T_q)
    hpc_alone  the fixed driver (cue BEGIN + jump, then +x; answer = item nearest to x_rec) on A1, A2, A3, A5
               (it has no binary answer, so A4 is not scored). Criterion: A1 >= pass_acc at every L
    recovery   one random wrong command (a jump cues a random item of the sequence) at a random query step before
               the oracle's last answer; the oracle continues from the state it finds. Criterion: given enough
               steps the final answers are right, except in episodes with a slot on a non-fixed point; reported:
               the fraction that also fits the normal T_q and the extra steps

Each condition draws its episodes from make_rng(seed, driver, L, D, region, item set), so results do not depend on
the order of the loops.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.m0_check import scaffold_fixed_points
from hpcpfc_lab.tasks.episode import answer_sequence, run, score
from hpcpfc_lab.tasks.oracle import HPCAlonePFC, OraclePFC, PerturbPFC, SeqOracle
from hpcpfc_lab.tasks.seq import RULES, SeqParams, make_batch, make_rng, oracle_steps

# (rule, A4 strategy) of each oracle driver; the index is part of the random-number key.
DRIVERS = (("A1", None), ("A2", None), ("A3", None), ("A4", "compare"), ("A4", "scan"), ("A5", None))
HPC_ALONE_RULES = ("A1", "A2", "A3", "A5")
HPC_ALONE_KEY = 10      # driver key of HPC alone (its rule index is added)
RECOVERY_KEY = 20
CHECKS = ("ceiling", "hpc_alone", "recovery")


def driver_name(rule: str, strategy: str | None) -> str:
    return rule if strategy is None else f"{rule}-{strategy}"


@dataclass(frozen=True)
class M1Params:
    """n_per_condition: episodes per (rule, L, D, region, item set), run as one batch. recovery_lengths /
    n_recovery: L values and episodes per (driver, L) of the recovery check (D = 0, training region and items);
    recovery_extra: query steps added to T_q so that every recovery can finish."""

    n_per_condition: int = 128
    recovery_lengths: tuple = (4, 12, 24)
    n_recovery: int = 256
    recovery_extra_per_L: int = 2
    recovery_extra: int = 8
    pass_acc: float = 0.95
    scan_threshold: float | None = None

    @classmethod
    def from_dict(cls, d: dict) -> M1Params:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "recovery_lengths" in kw:
            kw["recovery_lengths"] = tuple(int(c) for c in kw["recovery_lengths"])
        return cls(**kw)


def load_m1_config(path) -> tuple[ModelConfig, SeqParams, M1Params, list[int], dict]:
    raw = load_json(path)
    return (model_config_from_dict(raw["model"], str(path)), SeqParams.from_dict(raw.get("seq", {})),
            M1Params.from_dict(raw.get("m1", {})), [int(s) for s in raw["seeds"]], raw)


def _batch(model, sp: SeqParams, rule, L, D, B, rng, region, items, extra_slack=0):
    return make_batch(rule, L, D, B, rng, model.cfg.n_items, model.mec.grid.side, sp.regions[region],
                      sp.item_sets[items], sp.query_slack + extra_slack)


def on_nonfixed(model, b, fixed: np.ndarray) -> np.ndarray:
    """(B,) whether any slot of the episode's sequence lies on a non-fixed scaffold point."""
    slots = np.arange(b.L + 2)
    pos = np.stack([np.mod(b.start[:, :1] + slots, b.side), np.broadcast_to(b.start[:, 1:], (b.B, b.L + 2))], axis=-1)
    return ~fixed[model.mec.grid.flatten(pos.reshape(-1, 2)).reshape(b.B, -1)].all(axis=1)


def _conditions(sp: SeqParams):
    for L in sp.lengths:
        for D in sp.delays:
            for ri, region in enumerate(sp.regions):
                for ii, items in enumerate(sp.item_sets):
                    yield L, D, ri, region, ii, items


def check_ceiling(model, sp: SeqParams, prm: M1Params, seed: int) -> dict:
    fixed = scaffold_fixed_points(model)
    rows = []
    for di, (rule, strat) in enumerate(DRIVERS):
        for L, D, ri, region, ii, items in _conditions(sp):
            b = _batch(model, sp, rule, L, D, prm.n_per_condition, make_rng(seed, di, L, D, ri, ii), region, items)
            orc = SeqOracle(b, model, strat or "compare", prm.scan_threshold)
            sc = score(b, run(model, OraclePFC(model, orc), b))
            steps = orc.done_q + 1
            rows.append({"driver": driver_name(rule, strat), "rule": rule, "L": L, "D": D, "region": region,
                         "items": items, "n_from_set": b.n_from_set, "episode_acc": sc["episode_acc"],
                         "answer_acc": sc["answer_acc"], "steps_mean": float(steps.mean()),
                         "steps_max": int(steps.max()), "oracle_steps": oracle_steps(rule, L), "T_q": b.T_q,
                         "n_wrong": int((~sc["episode_correct"]).sum()),
                         "n_wrong_nonfixed": int((~sc["episode_correct"] & on_nonfixed(model, b, fixed)).sum()),
                         "unfinished": int(((orc.done_q < 0) & ~on_nonfixed(model, b, fixed)).sum())})
    return {"rows": rows, "n_nonfixed": int((~fixed).sum())}


def check_hpc_alone(model, sp: SeqParams, prm: M1Params, seed: int) -> dict:
    rows = []
    for rule in HPC_ALONE_RULES:
        key = HPC_ALONE_KEY + RULES.index(rule)
        for L, D, ri, region, ii, items in _conditions(sp):
            b = _batch(model, sp, rule, L, D, prm.n_per_condition, make_rng(seed, key, L, D, ri, ii), region, items)
            sc = score(b, run(model, HPCAlonePFC(model, b), b))
            rows.append({"rule": rule, "L": L, "D": D, "region": region, "items": items,
                         "episode_acc": sc["episode_acc"], "answer_acc": sc["answer_acc"]})
    return {"rows": rows}


def check_recovery(model, sp: SeqParams, prm: M1Params, seed: int) -> dict:
    fixed = scaffold_fixed_points(model)
    rows = []
    region, items = list(sp.regions)[0], list(sp.item_sets)[0]
    for di, (rule, strat) in enumerate(DRIVERS):
        for L in prm.recovery_lengths:
            rng = make_rng(seed, RECOVERY_KEY + di, L)
            extra = prm.recovery_extra + prm.recovery_extra_per_L * L
            b = _batch(model, sp, rule, L, 0, prm.n_recovery, rng, region, items, extra)
            # the canonical run gives each episode's last answer step; the perturbation comes before it
            ref = SeqOracle(b, model, strat or "compare", prm.scan_threshold)
            run(model, OraclePFC(model, ref), b)
            q_star = rng.integers(0, np.maximum(ref.done_q, 1))
            orc = SeqOracle(b, model, strat or "compare", prm.scan_threshold)
            pert = PerturbPFC(OraclePFC(model, orc), b, q_star, rng)
            run(model, pert, b)
            truth = answer_sequence(b)
            answers = orc.read if rule in ("A1", "A5") else orc.held[:, None]
            right = (answers[:, :truth.shape[1]] == truth).all(axis=1) & (orc.done_q >= 0)
            extra_steps = np.where(orc.done_q >= 0, orc.done_q - ref.done_q, -1)
            fits = right & (orc.done_q < oracle_steps(rule, L) + sp.query_slack)
            cmd = pert.new_cmd
            nonfixed = on_nonfixed(model, b, fixed)
            rows.append({"driver": driver_name(rule, strat), "rule": rule, "L": L, "n": int(b.B),
                         "n_wrong": int((~right).sum()), "n_wrong_nonfixed": int((~right & nonfixed).sum()),
                         "ref_acc": float(((ref.read if rule in ("A1", "A5") else ref.held[:, None])[:, :truth.shape[1]]
                                           == truth).all(axis=1).mean()),
                         "acc": float(right.mean()), "acc_within_Tq": float(fits.mean()),
                         "extra_mean": float(extra_steps[right].mean()) if right.any() else None,
                         "extra_max": int(extra_steps[right].max()) if right.any() else None,
                         "frac_jump_perturb": float((cmd == 5).mean()),
                         "acc_jump_perturb": float(right[cmd == 5].mean()) if (cmd == 5).any() else None,
                         "acc_move_perturb": float(right[cmd != 5].mean()) if (cmd != 5).any() else None})
    return {"rows": rows}


def run_m1(cfg: ModelConfig, sp: SeqParams, prm: M1Params, seed: int, checks=None) -> dict:
    model = build_model(cfg, seed)
    fns = {"ceiling": check_ceiling, "hpc_alone": check_hpc_alone, "recovery": check_recovery}
    return {name: fns[name](model, sp, prm, seed) for name in (checks or CHECKS)}


def evaluate(res: dict, prm: M1Params) -> dict[str, bool]:
    v = {}
    if "ceiling" in res:
        rows = res["ceiling"]["rows"]
        v["ceiling: episode acc >= pass_acc in every condition"] = all(r["episode_acc"] >= prm.pass_acc for r in rows)
        v["ceiling: every wrong episode has a slot on a non-fixed point"] = all(
            r["n_wrong"] == r["n_wrong_nonfixed"] for r in rows)
        v["ceiling: steps <= oracle_steps (T_q) everywhere"] = all(
            r["steps_max"] <= r["oracle_steps"] and r["unfinished"] == 0 for r in rows)
    if "hpc_alone" in res:
        rows = [r for r in res["hpc_alone"]["rows"] if r["rule"] == "A1"]
        v["HPC alone: A1 >= pass_acc in every condition"] = all(r["episode_acc"] >= prm.pass_acc for r in rows)
    if "recovery" in res:
        v["recovery: every wrong episode has a slot on a non-fixed point"] = all(
            r["n_wrong"] == r["n_wrong_nonfixed"] for r in res["recovery"]["rows"])
    return v
