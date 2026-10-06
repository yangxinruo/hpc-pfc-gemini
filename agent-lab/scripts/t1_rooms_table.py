"""Tables for multi-room T1 first form (reads scripts/t1_rooms_eval.py outputs and the runs' train_log.jsonl; no
simulation): closed-loop accuracy per room set and teacher-forced step accuracy in the test region, mean +- sd over
seeds, grouped by (dim, interface, training rooms); and the first validation step at which the closed-loop accuracy
reaches each threshold (training region "val", test region "val_test"; single-room runs: their own room).

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_rooms_table --eval-dirs <t1_rooms_eval dirs> ...
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from hpcpfc_lab.report import stats, table
from scripts.plot_t1_rooms import _room_order, load_evals

SETS = ("train_rooms", "train_region", "test_region")


def first_step(log: list[dict], key: str, thr: float):
    for e in log:
        if key in e and e[key]["closed"]["acc"] >= thr:
            return e["step"]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dirs", nargs="+", type=Path, required=True)
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.95, 0.99])
    args = ap.parse_args()

    recs = load_evals(args.eval_dirs)
    groups = defaultdict(list)
    for r in recs:
        groups[(r["dim"], r["interface"], r["n_rooms"])].append(r)
    keys = sorted(groups, key=lambda k: (k[0], k[1] != "query", _room_order([k[2]] + ["new / batch"]).index(k[2])
                                         if k[2] != "new / batch" else 10**6))
    rows = []
    for dim, kind, n in keys:
        rs = groups[(dim, kind, n)]
        row = [f"{dim}D", kind, str(n), str(len(rs)), str(rs[0]["n_steps"])]
        for name in SETS:
            row.append(stats([r["sets"][name]["pooled"]["closed"]["acc"] for r in rs if name in r["sets"]]))
        st = [r["sets"]["test_region"]["steps"] for r in rs]
        row += [stats([s["move_acc"] for s in st]), stats([s["stay_acc"] for s in st])]
        rows.append(row)
    print("== closed-loop answer accuracy by room set (mean +- sd over seeds); test region, teacher forcing: right "
          "choices on move / stay steps")
    print(table(["dim", "interface", "training rooms", "seeds", "steps"] + [f"{s} closed" for s in SETS]
                + ["test move steps", "test stay steps"], rows))

    rows = []
    for dim, kind, n in keys:
        rs = groups[(dim, kind, n)]
        logs = [[json.loads(l) for l in (Path(r["run_dir"]) / "train_log.jsonl").read_text().splitlines()]
                for r in rs]
        row = [f"{dim}D", kind, str(n)]
        for thr in args.thresholds:
            for key in ("val", "val_test"):
                v = [first_step(l, key, thr) for l in logs]
                row.append("-" if all(x is None for x in v) else "/".join("never" if x is None else str(x) for x in v))
        rows.append(row)
    print("\n== first validation step with closed-loop accuracy >= threshold, per seed (val: the training region, or "
          "the run's own room for single-room runs; val_test: the test region)")
    print(table(["dim", "interface", "training rooms"] + [f"{k} >= {t:g}" for t in args.thresholds
                                                          for k in ("val", "val_test")], rows))


if __name__ == "__main__":
    main()
