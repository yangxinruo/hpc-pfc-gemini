"""Table of T1 variant 2 sweeps (reads the summary.json of every <name>_s<seed>/ run; no simulation): mean +- sd over
seeds of each run name, test set.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_seek_table <sweep dir> [<sweep dir> ...]

Columns: closed-loop accuracy for present / absent goals; present-goal accuracy with the content cut (x = 0) and
with the readback cut; share of present goals never stopping with the velocity cut; velocity noise q = 0.05:
accuracy, the hand-set first-passage prediction (mean over k) and false stops; teacher-forced ||e||^2 / Ns at the
target (median) and before it (minimum); training time.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from hpcpfc_lab.report import table


def cond(s: dict, name: str) -> dict:
    return next(c for c in s["conditions"] if c["name"] == name)


def part(s: dict, name: str, which: str, key: str = "acc") -> float:
    c = cond(s, name)[which]
    return np.nan if c is None else c[key]


COLUMNS = [
    ("present", lambda s: part(s, "closed", "present")),
    ("absent", lambda s: part(s, "closed", "absent")),
    ("cut content", lambda s: part(s, "cut_content", "present")),
    ("cut readback", lambda s: part(s, "cut_readback", "present")),
    ("cut velocity: not found", lambda s: part(s, "cut_velocity", "present", "not_found")),
    ("q=0.05", lambda s: part(s, "q=0.05", "present")),
    ("q=0.05 pred", lambda s: float(np.mean([r["pred_right"] for r in cond(s, "q=0.05")["by_k"]]))),
    ("q=0.05 false stop", lambda s: part(s, "q=0.05", "present", "false_in_env")
     + part(s, "q=0.05", "present", "false_out_env")),
    ("e2 target (median)", lambda s: s["teacher_e_mse"]["target"][1]),
    ("e2 before (min)", lambda s: s["teacher_e_mse"]["before_target"][0]),
    ("train s", lambda s: s["train_time"]),
]


def _key(name: str):
    head = name.split("_")[0]
    rank = 10**6 if head in ("full", "cfull") else int(head.lstrip("rc"))
    return (name.split("_")[-1] if "_" in name else "", rank)


def sweep_table(sweep_dir: Path) -> str:
    runs = defaultdict(list)
    for f in sorted(glob.glob(str(sweep_dir / "*_s[0-9]" / "summary.json"))):
        runs[Path(f).parent.name.rsplit("_s", 1)[0]].append(json.loads(Path(f).read_text()))
    rows = []
    for name in sorted(runs, key=_key):
        cells = [f"{name} (n={len(runs[name])})"]
        for _, fn in COLUMNS:
            v = np.array([fn(s) for s in runs[name]], dtype=float)
            cells.append(f"{np.nanmean(v):.3f}+-{np.nanstd(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}")
        rows.append(cells)
    return table(["run"] + [c[0] for c in COLUMNS], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dirs", nargs="+")
    args = ap.parse_args()
    for d in args.sweep_dirs:
        print(f"== {Path(d).name}")
        print(sweep_table(Path(d)))
        print()


if __name__ == "__main__":
    main()
