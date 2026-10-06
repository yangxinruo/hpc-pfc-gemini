"""Closed-loop accuracy in the test region split by what the training rooms showed of the code (reads
scripts/t1_rooms_eval.py outputs and rebuilds each run's world; no PFC simulation).

For every trial of the test region, the positions PFC must name on its move steps are start + j d, j = 1..k. A trial is
"covered" for a pair of modules when the pair's phase combination at every one of those positions occurs somewhere in the
run's training rooms: the config's room (single-room runs), the pool (rooms.n_train_rooms), or the whole training region
(a new room per batch). Every single-module phase is shown by every training set here (t1_rooms_check), and the full
combination never is, so pairs are the level at which training sets differ.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_rooms_coverage --eval-dirs <t1_rooms_eval dirs> ...
Prints, per group (dim, interface, training rooms): the share of test trials covered for every pair and for all pairs,
and the closed-loop accuracy of covered and uncovered trials (mean over seeds; trials pooled within a seed).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from hpcpfc_lab.report import table
from hpcpfc_lab.rooms import Region, RoomSchedule, room_positions
from hpcpfc_lab.t1_ood import load_trained
from scripts.plot_t1_rooms import _room_order, load_evals


def training_positions(world) -> np.ndarray:
    """Flat positions the run's training rooms cover."""
    grid, own = world.room.grid, world.conf.rooms
    if not own.on:
        return room_positions(world.room.box, grid)
    if own.n_train_rooms is None:
        return Region.of(own.train_region, world).covered(grid)
    box = world.room.box
    return np.unique(np.concatenate([room_positions(type(box)(box.dim, box.size, tuple(int(c) for c in lo)), grid)
                                     for lo in RoomSchedule(world).pool]))


def coverage(rec: dict) -> dict:
    _, world, _ = load_trained(Path(rec["run_dir"]))
    grid = world.room.grid
    M = len(grid.periods)
    pairs = list(combinations(range(M), 2))
    seen_ph = grid.phases(grid.unflatten(training_positions(world)))
    seen = {p: {tuple(c) for c in seen_ph[list(p)].T} for p in pairs}
    arr = np.load(Path(rec["path"]).with_suffix(".npz"))
    start, d, k = arr["test_region/test/start"], arr["test_region/test/direction"], arr["test_region/test/k"]
    correct = arr["test_region/closed/correct"]
    n = len(k)
    kmax = int(k.max())
    j = np.arange(1, kmax + 1)
    pos = start[:, None, :] + j[None, :, None] * d[:, None, :]                       # (n, kmax, dim)
    on_path = j[None, :] <= k[:, None]
    flat = pos.reshape(-1, world.dim)
    ph = grid.phases(flat if world.dim == 2 else flat[:, 0]).reshape(M, n, kmax)
    out = {"n": n, "acc": float(correct.mean()), "pairs": {}}
    all_cov = np.ones(n, dtype=bool)
    for p in pairs:
        hit = np.array([(a, b) in seen[p] for a, b in zip(ph[p[0]].ravel(), ph[p[1]].ravel())]).reshape(n, kmax)
        cov = np.all(hit | ~on_path, axis=1)
        all_cov &= cov
        out["pairs"][p] = {"frac": float(cov.mean()), "acc_cov": float(correct[cov].mean()) if cov.any() else None,
                           "acc_unc": float(correct[~cov].mean()) if (~cov).any() else None}
    out["all"] = {"frac": float(all_cov.mean()), "acc_cov": float(correct[all_cov].mean()) if all_cov.any() else None,
                  "acc_unc": float(correct[~all_cov].mean()) if (~all_cov).any() else None}
    out["periods"] = grid.periods
    return out


def _m(vals) -> str:
    v = [x for x in vals if x is not None]
    return "-" if not v else f"{np.mean(v):.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dirs", nargs="+", type=Path, required=True)
    args = ap.parse_args()
    recs = load_evals(args.eval_dirs)
    groups = defaultdict(list)
    for r in recs:
        groups[(r["dim"], r["interface"], r["n_rooms"])].append(coverage(r))
    print("test region: per pair of modules, the share of trials whose path's phase combinations all occur in the "
          "training rooms, then the closed-loop accuracy of those trials / of the others (mean over seeds)")
    for dim in sorted({g[0] for g in groups}):
        keys = [g for g in groups if g[0] == dim]
        order = _room_order({g[2] for g in keys})
        keys.sort(key=lambda g: (g[1] != "query", order.index(g[2])))
        P = groups[keys[0]][0]["periods"]
        pairs = list(groups[keys[0]][0]["pairs"])
        rows = []
        for g in keys:
            cs = groups[g]
            row = [g[1], str(g[2]), str(len(cs)), _m([c["acc"] for c in cs])]
            for p in pairs + ["all"]:
                v = [c["pairs"][p] if p != "all" else c["all"] for c in cs]
                row.append(f"{_m([x['frac'] for x in v])}: {_m([x['acc_cov'] for x in v])} / "
                           f"{_m([x['acc_unc'] for x in v])}")
            rows.append(row)
        print(f"\n== {dim}D")
        print(table(["interface", "training rooms", "seeds", "acc"] + [f"pair {P[a]}, {P[b]}" for a, b in pairs]
                    + ["all pairs"], rows))


if __name__ == "__main__":
    main()
