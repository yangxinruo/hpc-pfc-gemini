"""Evaluate trained T1 first-form PFCs (I-command: scripts.t1_rnn_train; I-query: scripts.t1_query_train) in a new
room (hpcpfc_lab.t1_ood): the same scaffold, vocabulary and test trials, translated to a room elsewhere on the grid
range; no retraining.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_ood_eval --run-dirs <sweep dir>/q8_s* <run dir> ... --room-lower 1000
    .venv/bin/python -m scripts.t1_ood_eval --run-dirs <2D runs> --room-lower 30 30 --tag t1_ood_newroom_torus2d

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>/ (default tag t1_ood_newroom) with run_meta.json, report.txt and one
<n>_<parent dir>__<run dir>.json per run: {"run_dir", "interface", "seed", "room_lower", "train_room": the run's own summary,
"new_room": the summary in the new room}, and <n>_<parent dir>__<run dir>.npz with the new room's per-trial arrays.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, table
from hpcpfc_lab.t1_ood import evaluate_new_room


def _cond(summary: dict, name: str) -> dict | None:
    return next((c["overall"] for c in summary["conditions"] if c["name"] == name), None)


def _f(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    ap.add_argument("--room-lower", nargs="+", type=int, required=True, help="lower corner of the new room")
    ap.add_argument("--tag", default="t1_ood_newroom")
    args = ap.parse_args()

    out_dir = new_run_dir(args.tag)
    write_run_meta(out_dir, config={"run_dirs": [str(d) for d in args.run_dirs], "room_lower": args.room_lower},
                   seed=None)
    print(f"run directory: {out_dir}", flush=True)
    rows = []
    for i, rd in enumerate(args.run_dirs):
        t0 = time.time()
        kind, summary, arrays = evaluate_new_room(rd, args.room_lower)
        own = json.loads((rd / "summary.json").read_text())
        rec = {"run_dir": str(rd), "interface": kind, "seed": own.get("seed"), "room_lower": summary["room_lower"],
               "train_room": own, "new_room": summary}
        stem = f"{i:03d}_{rd.parent.name}__{rd.name}"
        (out_dir / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=jsonable))
        np.savez_compressed(out_dir / f"{stem}.npz", **arrays)
        a, b = _cond(own, "closed"), _cond(summary, "closed")
        rows.append([f"{rd.parent.name}/{rd.name}", kind, _f(a["acc"]), _f(b["acc"]), _f(a["addr_ok"]), _f(b["addr_ok"]),
                     _f(b["acc_given_addr_ok"]), _f((_cond(summary, "closed_hard") or {}).get("acc"))])
        print(f"{rows[-1][0]}: {kind}, closed acc {rows[-1][2]} -> {rows[-1][3]} ({time.time() - t0:.0f} s)", flush=True)
    report = table(["run", "interface", "acc (train room)", "acc (new room)", "addr ok (train)", "addr ok (new)",
                    "acc | addr ok (new)", "hard acc (new)"], rows)
    report = f"new room: lower corner {args.room_lower}; closed loop (I-query: soft attention)\n\n" + report
    (out_dir / "report.txt").write_text(report + "\n")
    print("\n" + report)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
