"""M3 checks without training (docs/PLAN.md, milestone M3): stage B's oracle ceiling, HPC alone, and recovery from
any state.

    ceiling    the oracle in PFC's place on every (rule, n, K, D_walk, region, item set). Criteria: episode accuracy
               >= pass_acc in every condition; every wrong episode has a room cell on one of the scaffold's
               non-fixed points (a jump there lands elsewhere, as in M0 check 4 and M1); the oracle never needs more
               query steps than oracle_steps(rule, n); it leaves the room only in such episodes
    hpc_alone  the fixed driver (stay; answer = item nearest to x_rec) on B0 and B2 (it has no address answers, so
               B1, B3, B4 are not scored). Criterion: B0 >= pass_acc in every condition
    recovery   one random wrong command (a jump cues the item of a random cell) at a random query step before the
               oracle's answer; the oracle continues from the state it finds. Criterion: given enough steps the
               answers are right, except in episodes with a room cell on a non-fixed point. Reported: the fraction
               that also fits the normal T_q, the extra steps, how often MEC left the room, and the address novelty
               nu of the query steps inside and outside the room (model spec 6.3; a diagnostic only)

Item sets listed in RoomParams.resample_sets get per-episode object embeddings (variant resample_items, M2b), drawn
from their own stream. Each condition draws its episodes from make_rng(seed, driver, n, K, D_walk, region, item set),
so results do not depend on the order of the loops.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.m0_check import scaffold_fixed_points
from hpcpfc_lab.tasks.mixed import episode_embeddings
from hpcpfc_lab.tasks.room import ROOM_RULES, RoomBatch, RoomParams, make_room_batch, oracle_steps
from hpcpfc_lab.tasks.room_episode import run_room, score_room
from hpcpfc_lab.tasks.room_oracle import RoomHPCAlonePFC, RoomOracle, RoomOraclePFC, RoomPerturbPFC
from hpcpfc_lab.tasks.seq import make_rng

HPC_ALONE_RULES = ("B0", "B2")
DRIVER_KEY = 30           # + rule index: the oracle
HPC_ALONE_KEY = 40        # + rule index
RECOVERY_KEY = 50         # + rule index
EMBED_KEY = 1000          # added to the driver key: the stream of resampled embeddings
CHECKS = ("ceiling", "hpc_alone", "recovery")


@dataclass(frozen=True)
class M3Params:
    """n_per_condition: episodes per (rule, n, K, D_walk, region, item set), run as one batch. recovery_*: the
    recovery check's room sides, K, D_walk and episodes per (rule, n) (training region and objects); recovery_extra
    (+ recovery_extra_per_n * n): query steps added to T_q so that every recovery can finish. nu_threshold: the
    BLANK threshold tau of model spec 6.3, for the diagnostic only."""

    n_per_condition: int = 128
    recovery_sides: tuple = (5, 7, 9)
    recovery_K: int = 8
    recovery_walk: int = 5
    n_recovery: int = 256
    recovery_extra: int = 8
    recovery_extra_per_n: int = 2
    pass_acc: float = 0.95
    nu_threshold: float = 0.05

    @classmethod
    def from_dict(cls, d: dict) -> M3Params:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "recovery_sides" in kw:
            kw["recovery_sides"] = tuple(int(c) for c in kw["recovery_sides"])
        return cls(**kw)


def load_m3_config(path) -> tuple[ModelConfig, RoomParams, M3Params, list[int], dict]:
    raw = load_json(path)
    return (model_config_from_dict(raw["model"], str(path)), RoomParams.from_dict(raw.get("room", {})),
            M3Params.from_dict(raw.get("m3", {})), [int(s) for s in raw["seeds"]], raw)


def _batch(model, rp: RoomParams, rule, n, K, D, B, rng, region, items, extra_slack=0) -> RoomBatch:
    return make_room_batch(rule, n, K, D, B, rng, model.cfg.n_items, model.mec.grid.side, rp.regions[region],
                           rp.item_sets[items], rp.query_slack + extra_slack, rp.disp_max)


def _embeddings(model, rp: RoomParams, items: str, B: int, rng) -> np.ndarray | None:
    if items not in rp.resample_sets:
        return None
    return episode_embeddings(model.cortex.E.cpu().numpy(), model.cfg.n_items, B, rng)


def on_nonfixed(model, b: RoomBatch, fixed: np.ndarray) -> np.ndarray:
    """(B,) whether any cell of the episode's room lies on a non-fixed scaffold point."""
    loc = np.stack(np.meshgrid(np.arange(b.n), np.arange(b.n), indexing="ij"), axis=-1).reshape(-1, 2)
    pos = np.mod(b.lower[:, None, :] + loc[None], b.side)
    return ~fixed[model.mec.grid.flatten(pos.reshape(-1, 2)).reshape(b.B, -1)].all(axis=1)


def _conditions(rp: RoomParams):
    for n in rp.sides:
        for K in rp.n_objects:
            if K > n * n:
                continue
            for D in rp.walks:
                for ri, region in enumerate(rp.regions):
                    for ii, items in enumerate(rp.item_sets):
                        yield n, K, D, ri, region, ii, items


def _left_room(b: RoomBatch, rec) -> np.ndarray:
    """(B,) MEC left the room on some query step."""
    return (~rec.in_room[b.t_query:]).any(axis=0)


def check_ceiling(model, rp: RoomParams, prm: M3Params, seed: int) -> dict:
    fixed = scaffold_fixed_points(model)
    rows = []
    for rule in ROOM_RULES:
        key = DRIVER_KEY + ROOM_RULES.index(rule)
        for n, K, D, ri, region, ii, items in _conditions(rp):
            b = _batch(model, rp, rule, n, K, D, prm.n_per_condition, make_rng(seed, key, n, K, D, ri, ii), region,
                       items)
            E = _embeddings(model, rp, items, b.B, make_rng(seed, EMBED_KEY + key, n, K, D, ri, ii))
            orc = RoomOracle(b, model)
            rec = run_room(model, RoomOraclePFC(model, orc), b, E)
            sc = score_room(b, rec)
            nonfixed = on_nonfixed(model, b, fixed)
            left = _left_room(b, rec)
            steps = orc.done_q + 1
            q = slice(b.t_query, None)
            nu_in = rec.nu[q][rec.in_room[q]] if rec.nu is not None else np.zeros(0)
            rows.append({"rule": rule, "n": n, "K": K, "D_walk": D, "region": region, "items": items,
                         "n_from_set": b.n_from_set, "episode_acc": sc["episode_acc"],
                         "steps_mean": float(steps.mean()), "steps_max": int(steps.max()),
                         "oracle_steps": oracle_steps(rule, n), "T_q": b.T_q,
                         "n_wrong": int((~sc["episode_correct"]).sum()),
                         "n_wrong_nonfixed": int((~sc["episode_correct"] & nonfixed).sum()),
                         "unfinished": int(((orc.done_q < 0) & ~nonfixed).sum()),
                         "n_left_room": int(left.sum()), "n_left_room_nonfixed": int((left & nonfixed).sum()),
                         "nu_in_room_max": float(nu_in.max()) if nu_in.size else None})
    return {"rows": rows, "n_nonfixed": int((~fixed).sum())}


def check_hpc_alone(model, rp: RoomParams, prm: M3Params, seed: int) -> dict:
    rows = []
    for rule in HPC_ALONE_RULES:
        key = HPC_ALONE_KEY + ROOM_RULES.index(rule)
        for n, K, D, ri, region, ii, items in _conditions(rp):
            b = _batch(model, rp, rule, n, K, D, prm.n_per_condition, make_rng(seed, key, n, K, D, ri, ii), region,
                       items)
            E = _embeddings(model, rp, items, b.B, make_rng(seed, EMBED_KEY + key, n, K, D, ri, ii))
            sc = score_room(b, run_room(model, RoomHPCAlonePFC(model, b), b, E))
            rows.append({"rule": rule, "n": n, "K": K, "D_walk": D, "region": region, "items": items,
                         "episode_acc": sc["episode_acc"]})
    return {"rows": rows}


def _quantiles(x: np.ndarray) -> dict | None:
    if x.size == 0:
        return None
    qs = (0.0, 0.01, 0.5, 0.99, 1.0)
    return {str(q): float(np.quantile(x, q)) for q in qs}


def check_recovery(model, rp: RoomParams, prm: M3Params, seed: int) -> dict:
    fixed = scaffold_fixed_points(model)
    rows = []
    region, items = list(rp.regions)[0], list(rp.item_sets)[0]
    for rule in ROOM_RULES:
        for n in prm.recovery_sides:
            K, D = min(prm.recovery_K, n * n), prm.recovery_walk
            rng = make_rng(seed, RECOVERY_KEY + ROOM_RULES.index(rule), n)
            extra = prm.recovery_extra + prm.recovery_extra_per_n * n
            b = _batch(model, rp, rule, n, K, D, prm.n_recovery, rng, region, items, extra)
            # the plain run gives each episode's answer step; the perturbation comes before it (B0 reads its answer
            # at query step 0, so its perturbation at step 0 comes too late to matter)
            ref = RoomOracle(b, model)
            run_room(model, RoomOraclePFC(model, ref), b)
            q_star = rng.integers(0, np.maximum(ref.done_q, 1))
            orc = RoomOracle(b, model)
            pert = RoomPerturbPFC(RoomOraclePFC(model, orc), b, q_star, rng)
            rec = run_room(model, pert, b)
            truth = b.target[-1]
            right = (orc.held == truth).all(axis=1) & (orc.done_q >= 0)
            ref_right = (ref.held == truth).all(axis=1)
            extra_steps = np.where(orc.done_q >= 0, orc.done_q - ref.done_q, -1)
            fits = right & (orc.done_q < oracle_steps(rule, n) + rp.query_slack)
            nonfixed = on_nonfixed(model, b, fixed)
            cmd = pert.new_cmd
            left = _left_room(b, rec)
            q = slice(b.t_query, None)
            in_q = rec.in_room[q]
            nu_q = rec.nu[q] if rec.nu is not None else np.full(in_q.shape, np.nan)
            rows.append({"rule": rule, "n": n, "K": K, "D_walk": D, "n_ep": int(b.B),
                         "n_wrong": int((~right).sum()), "n_wrong_nonfixed": int((~right & nonfixed).sum()),
                         "ref_acc": float(ref_right.mean()), "acc": float(right.mean()),
                         "acc_within_Tq": float(fits.mean()),
                         "extra_mean": float(extra_steps[right].mean()) if right.any() else None,
                         "extra_max": int(extra_steps[right].max()) if right.any() else None,
                         "frac_jump_perturb": float((cmd == 5).mean()),
                         "acc_jump_perturb": float(right[cmd == 5].mean()) if (cmd == 5).any() else None,
                         "acc_move_perturb": float(right[cmd != 5].mean()) if (cmd != 5).any() else None,
                         "frac_left_room": float(left.mean()), "acc_left_room": float(right[left].mean())
                         if left.any() else None,
                         "nu_in_room": _quantiles(nu_q[in_q]), "nu_out_room": _quantiles(nu_q[~in_q]),
                         "n_steps_out_room": int((~in_q).sum()),
                         "frac_out_above_tau": float((nu_q[~in_q] > prm.nu_threshold).mean()) if (~in_q).any() else None,
                         "frac_in_above_tau": float((nu_q[in_q] > prm.nu_threshold).mean()) if in_q.any() else None})
    return {"rows": rows}


def run_m3(cfg: ModelConfig, rp: RoomParams, prm: M3Params, seed: int, checks=None) -> dict:
    model = build_model(cfg, seed)
    fns = {"ceiling": check_ceiling, "hpc_alone": check_hpc_alone, "recovery": check_recovery}
    return {name: fns[name](model, rp, prm, seed) for name in (checks or CHECKS)}


def evaluate(res: dict, prm: M3Params) -> dict[str, bool]:
    v = {}
    if "ceiling" in res:
        rows = res["ceiling"]["rows"]
        v["ceiling: episode acc >= pass_acc in every condition"] = all(r["episode_acc"] >= prm.pass_acc for r in rows)
        v["ceiling: every wrong episode has a room cell on a non-fixed point"] = all(
            r["n_wrong"] == r["n_wrong_nonfixed"] for r in rows)
        v["ceiling: steps <= oracle_steps (T_q) everywhere"] = all(
            r["steps_max"] <= r["oracle_steps"] and r["unfinished"] == 0 for r in rows)
        v["ceiling: the oracle leaves the room only with a non-fixed room cell"] = all(
            r["n_left_room"] == r["n_left_room_nonfixed"] for r in rows)
    if "hpc_alone" in res:
        rows = [r for r in res["hpc_alone"]["rows"] if r["rule"] == "B0"]
        v["HPC alone: B0 >= pass_acc in every condition"] = all(r["episode_acc"] >= prm.pass_acc for r in rows)
    if "recovery" in res:
        v["recovery: every wrong episode has a room cell on a non-fixed point"] = all(
            r["n_wrong"] == r["n_wrong_nonfixed"] for r in res["recovery"]["rows"])
    return v
