"""Evaluate trained T1 first-form PFCs (I-command: scripts.t1_rnn_train; I-query: scripts.t1_query_train) over rooms
(hpcpfc_lab.t1_rooms): the rooms they were trained in, new rooms of the training region and rooms of the test region
(grid codes never seen in training). No retraining.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_rooms_eval --run-dirs <sweep dir>/run_s* --tag t1_rooms_eval_query_ring1d
    # single-room runs (no rooms section): take the regions from a config
    .venv/bin/python -m scripts.t1_rooms_eval --run-dirs <old runs> --rooms-config configs/t1_rooms/query_ring1d.json

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>/ (default tag t1_rooms_eval) with run_meta.json, report.txt and one
<n>_<parent dir>__<run dir>.json per run: {"run_dir", "interface", "seed", "rooms" (the rooms section used),
"own": the run's own summary, "sets": t1_rooms.evaluate_sets' summary}, and <n>_<parent dir>__<run dir>.npz with the
pooled per-trial arrays. Figures: scripts/plot_t1_rooms.py --eval-dirs <this dir> ...
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, table
from hpcpfc_lab.t1_ood import load_trained
from hpcpfc_lab.t1_rooms import SETS, evaluate_sets, rooms_from_config


def _f(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    ap.add_argument("--rooms-config", default=None,
                    help="config whose rooms section gives the regions (required for single-room runs; overrides a "
                         "run's own regions otherwise, its training rooms stay its own)")
    ap.add_argument("--tag", default="t1_rooms_eval")
    args = ap.parse_args()

    override = rooms_from_config(args.rooms_config) if args.rooms_config else None
    out_dir = new_run_dir(args.tag)
    write_run_meta(out_dir, config={"run_dirs": [str(d) for d in args.run_dirs], "rooms_config": args.rooms_config,
                                    "rooms": dataclasses.asdict(override) if override else None}, seed=None)
    print(f"run directory: {out_dir}", flush=True)
    rows = []
    for i, rd in enumerate(args.run_dirs):
        t0 = time.time()
        kind, world, model = load_trained(rd)
        rooms = override or world.conf.rooms
        print(f"{rd.parent.name}/{rd.name}: {kind}", flush=True)
        summary, arrays = evaluate_sets(kind, model, world, rooms, log=lambda s: print(s, flush=True))
        own = json.loads((rd / "summary.json").read_text())
        rec = {"run_dir": str(rd), "interface": kind, "seed": world.seed, "rooms": dataclasses.asdict(rooms),
               "own_rooms": dataclasses.asdict(world.conf.rooms), "n_steps": world.conf.train.n_steps,
               "own": own, "sets": summary}
        stem = f"{i:03d}_{rd.parent.name}__{rd.name}"
        (out_dir / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=jsonable))
        np.savez_compressed(out_dir / f"{stem}.npz", **arrays)
        row = [f"{rd.parent.name}/{rd.name}", kind]
        for name in SETS:
            s = summary.get(name)
            row += [_f(s["pooled"]["closed"]["acc"]) if s else "-", _f(s["steps"]["move_acc"]) if s else "-"]
        rows.append(row)
        print(f"  done ({time.time() - t0:.0f} s): " + " ".join(row[2:]), flush=True)
    header = ["run", "interface"]
    for name in SETS:
        header += [f"{name} closed", f"{name} teacher move-step"]
    report = table(header, rows)
    (out_dir / "report.txt").write_text(report + "\n")
    print("\n" + report)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
