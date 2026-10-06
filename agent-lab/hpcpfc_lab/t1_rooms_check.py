"""No-training checks of the multi-room setting (hpcpfc_lab.rooms; docs/decisions.md, 2026-10-06), before training:

    R1 regions     the positions the training region's rooms cover and those the test region's rooms cover are
                   disjoint; every position of the range has its own grid code, so no test room's grid code occurs in
                   training; the config's own room lies in the training region. Also how much of the code the training
                   region shows: for every subset of modules, the fraction of the subset's phase combinations seen at
                   training-region positions, and the fraction of test-region positions whose combination was seen
                   (the full combination: never, by R1); the same for the config's own room alone (what a
                   single-room run sees)
    R2 draws       the room schedule over n_draws batches (a new room per batch) and pools of rooms: every drawn room
                   inside the training region, none touching the test region; how much of the region they cover, and
                   (pools) the phase-combination coverage as in R1
    R3 scripted    in every evaluation room (validation and test, both regions) and the first drawn training rooms: the
                   memory holds the bridge's episode (t1_query_check Q1), the scripted I-query policy is right in
                   teacher / closed / closed_hard, the scripted I-command policy with the address readback is right in
                   closed (and with the address cut)
The world must come from a T1QueryConfig with the rooms section on (configs/t1_rooms/query_*.json): R3 runs both
interfaces' scripted policies on it.
"""

from __future__ import annotations

import dataclasses
from itertools import combinations

import numpy as np

from hpcpfc_lab.hpc.routes import Box
from hpcpfc_lab.rooms import EVAL_SETS, Region, RoomSchedule, eval_lowers, room_positions, with_room
from hpcpfc_lab.t1_query import ScriptedQuery, memory, rollout, trial_metrics
from hpcpfc_lab.t1_query_check import icommand_check, memory_check
from hpcpfc_lab.t1_rnn import World, eval_batch
from hpcpfc_lab.t1_task import sample_placements


def _box(world: World, lower) -> Box:
    b = world.room.box
    return Box(b.dim, b.size, tuple(int(c) for c in np.atleast_1d(lower)))


def combination_coverage(grid, pos_seen: np.ndarray, pos_test: np.ndarray) -> list[dict]:
    """For every subset of modules: the fraction of its phase combinations occurring at the flat positions pos_seen,
    and the fraction of the positions pos_test whose combination occurs there."""
    ph_s, ph_t = grid.phases(grid.unflatten(pos_seen)), grid.phases(grid.unflatten(pos_test))
    out = []
    for size in range(1, len(grid.periods) + 1):
        for S in combinations(range(len(grid.periods)), size):
            seen = {tuple(c) for c in ph_s[list(S)].T}
            n_all = int(np.prod([grid.module_sizes[m] for m in S]))
            t_seen = np.array([tuple(c) in seen for c in ph_t[list(S)].T])
            out.append({"modules": [int(grid.periods[m]) for m in S], "n_combinations": n_all,
                        "frac_seen_in_training": len(seen) / n_all, "frac_test_positions_seen": float(t_seen.mean())})
    return out


def region_check(world: World) -> dict:
    """R1."""
    p, grid = world.conf.rooms, world.room.grid
    tr, te = Region.of(p.train_region, world), Region.of(p.test_region, world)
    pos_tr, pos_te = tr.covered(grid), te.covered(grid)
    codes = grid.codebook()
    n_unique_codes = len(np.unique(codes.T, axis=0))
    subsets = combination_coverage(grid, pos_tr, pos_te)
    home = world.room.box.lower
    return {"train_region": [list(a) if a else None for a in p.train_region],
            "test_region": [list(a) if a else None for a in p.test_region],
            "n_train_lowers": tr.n_lowers, "n_test_lowers": te.n_lowers,
            "n_positions": grid.n_pos, "n_train_positions": len(pos_tr), "n_test_positions": len(pos_te),
            "n_overlap": len(np.intersect1d(pos_tr, pos_te)), "codes_unique": n_unique_codes == grid.n_pos,
            "home_room": list(home), "home_in_train_region": tr.contains_room(home), "subsets": subsets,
            "home_subsets": combination_coverage(grid, room_positions(world.room.box, grid), pos_te)}


def schedule_check(world: World, n_draws: int, pool_sizes) -> dict:
    """R2. visits: how many drawn rooms (of the n_draws) cover each flat position."""
    p, grid = world.conf.rooms, world.room.grid
    pos_tr = Region.of(p.train_region, world).covered(grid)
    pos_te = Region.of(p.test_region, world).covered(grid)
    w = dataclasses.replace(world, conf=dataclasses.replace(world.conf,
                                                            rooms=dataclasses.replace(p, n_train_rooms=None)))
    sched = RoomSchedule(w)
    lowers = np.array([sched.next_lower() for _ in range(n_draws)])
    visits = np.zeros(grid.n_pos, dtype=np.int64)
    inside = touch = 0
    uniq, counts = np.unique(lowers, axis=0, return_counts=True)
    for lo, mult in zip(uniq, counts):
        pos = room_positions(_box(world, lo), grid)
        visits[pos] += mult
        inside += mult * bool(np.all(np.isin(pos, pos_tr)))
        touch += mult * bool(np.any(np.isin(pos, pos_te)))
    out = {"n_draws": n_draws, "n_distinct_rooms": len(uniq),
           "frac_drawn_inside_train_region": inside / n_draws, "frac_drawn_touching_test_region": touch / n_draws,
           "frac_train_positions_visited": float(np.mean(visits[pos_tr] > 0)),
           "visits_per_train_position": [float(np.min(visits[pos_tr])), float(np.median(visits[pos_tr])),
                                         float(np.max(visits[pos_tr]))],
           "visits": visits.tolist(), "first_lowers": lowers[:8].tolist(), "pools": []}
    for n in pool_sizes:
        wp = dataclasses.replace(world, conf=dataclasses.replace(world.conf,
                                                                 rooms=dataclasses.replace(p, n_train_rooms=int(n))))
        pool = RoomSchedule(wp).pool
        cov = np.unique(np.concatenate([room_positions(_box(world, lo), grid) for lo in pool]))
        out["pools"].append({"n_rooms": int(n), "lowers": pool.tolist(),
                             "inside_train_region": bool(np.all(np.isin(cov, pos_tr))),
                             "touches_test_region": bool(np.any(np.isin(cov, pos_te))),
                             "frac_train_positions_covered": float(np.mean(np.isin(pos_tr, cov))),
                             "subsets": combination_coverage(grid, cov, pos_te)})
    return out


def room_scripted(world: World) -> dict:
    """R3 in one room (world moved there)."""
    cc = world.conf.check
    env_items = sample_placements(min(cc.n_envs, 4), world.room.n_positions, world.conf.task.n_items,
                                  world.rng("check"))
    mem_out = memory_check(world, env_items)
    batch = eval_batch(world, "check", cc.n_envs, world.conf.test_k, cc.n_per_k)
    pol = ScriptedQuery(world, cc.scripted_beta)
    mem = memory(world, batch.env_items)
    q = {}
    for name, kw in (("teacher", {"mode": "teacher"}), ("closed", {"mode": "closed"}),
                     ("closed_hard", {"mode": "closed", "retrieval": "hard"})):
        m = trial_metrics(world, batch, rollout(pol, world, batch, mem=mem, **kw))
        q[name] = float(m["correct"].mean())
    return {"lower": list(world.room.box.lower), "n_trials": len(batch), "memory": mem_out, "query": q,
            "icommand": icommand_check(world, batch)}


def scripted_check(world: World, n_train_draws: int = 8, log=print) -> dict:
    """R3 over every evaluation room and the first n_train_draws rooms of the training schedule."""
    p = world.conf.rooms
    sets = {name: eval_lowers(world, name, p.n_val_rooms if name.startswith("val") else p.n_test_rooms)
            for name in EVAL_SETS if name != "train_rooms"}
    w = dataclasses.replace(world, conf=dataclasses.replace(world.conf,
                                                            rooms=dataclasses.replace(p, n_train_rooms=None)))
    sched = RoomSchedule(w)
    sets["train_draws"] = np.array([sched.next_lower() for _ in range(n_train_draws)])
    out = {}
    for name, lowers in sets.items():
        out[name] = []
        for lo in lowers:
            r = room_scripted(with_room(world, lo))
            out[name].append(r)
            log(f"R3 {name} {r['lower']}: query {r['query']}, I-command {r['icommand']}, memory err "
                f"{r['memory']['max_err_g']:.1e} / {r['memory']['max_err_s_vs_bridge']:.1e}")
    return out


def run_checks(world: World, n_draws: int, pool_sizes, log=print) -> dict:
    if not world.conf.rooms.on:
        raise ValueError("the rooms section is off")
    out = {"seed": world.seed, "dim": world.dim, "room_size": world.room.box.size, "region": region_check(world)}
    r = out["region"]
    log(f"R1 regions: train {r['n_train_positions']} positions ({r['n_train_lowers']} rooms), test "
        f"{r['n_test_positions']} ({r['n_test_lowers']} rooms) of {r['n_positions']}; overlap {r['n_overlap']}; "
        f"codes unique {r['codes_unique']}; home room in train region {r['home_in_train_region']}")
    log("R1 phase combinations seen in training (fraction of the subset's combinations; fraction of test positions): "
        + "; ".join(f"{s['modules']}: {s['frac_seen_in_training']:.3f} / {s['frac_test_positions_seen']:.3f}"
                    for s in r["subsets"]))
    out["schedule"] = schedule_check(world, n_draws, pool_sizes)
    s = out["schedule"]
    log(f"R2 draws: {s['n_draws']} batches, {s['n_distinct_rooms']} distinct rooms, inside the train region "
        f"{s['frac_drawn_inside_train_region']:.3f}, touching the test region {s['frac_drawn_touching_test_region']:.3f},"
        f" train positions visited {s['frac_train_positions_visited']:.3f} (visits min / median / max "
        f"{s['visits_per_train_position']})")
    log("R2 pools: " + "; ".join(f"{q['n_rooms']} rooms: inside {q['inside_train_region']}, touches test "
                                 f"{q['touches_test_region']}, covers {q['frac_train_positions_covered']:.3f}"
                                 for q in s["pools"]))
    out["scripted"] = scripted_check(world, log=log)
    return out


def evaluate_checks(out: dict, tol32: float) -> dict[str, bool]:
    r, s, sc = out["region"], out["schedule"], out["scripted"]
    rooms = [x for v in sc.values() for x in v]
    test_full = r["subsets"][-1]                                          # all modules
    return {
        "R1 regions disjoint": r["n_overlap"] == 0,
        "R1 grid codes unique over the range": r["codes_unique"],
        "R1 home room in the training region": r["home_in_train_region"],
        "R1 no test position's full code seen in training": test_full["frac_test_positions_seen"] == 0.0,
        "R2 every drawn room inside the training region": s["frac_drawn_inside_train_region"] == 1.0
                                                          and s["frac_drawn_touching_test_region"] == 0.0,
        "R2 every pool inside the training region": all(q["inside_train_region"] and not q["touches_test_region"]
                                                        for q in s["pools"]),
        "R3 memory = bridge in every room": all(x["memory"]["codes_ok"] and x["memory"]["max_err_g"] == 0.0
                                                and x["memory"]["max_err_s_vs_bridge"] < tol32 for x in rooms),
        "R3 scripted I-query = 1 in every room": all(v == 1.0 for x in rooms for v in x["query"].values()),
        "R3 scripted I-command (+ address) = 1 in every room": all(x["icommand"]["closed"]["acc"] == 1.0
                                                                   and x["icommand"]["cut_address"]["acc"] == 1.0
                                                                   for x in rooms),
    }
