"""Table of T1 variant 1 sweeps (reads the summary.json of every <name>_s<seed>/ run; no simulation): mean +- sd over
seeds of each run name, test set.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_cue_table <sweep dir> [<sweep dir> ...]

Columns: closed loop: answer accuracy, recall right, final address right, answer accuracy given a right recall,
answers right although the recall was wrong; the cuts (answer accuracy; no completion: answer = the item at P + k d;
velocity: answer = X); cue noise f = 0.2 / 0.3 / 0.4: recall right and answer right; velocity noise q = 0.05: accuracy
and the hand-set prediction p_zero (mean over k); teacher-forced ||s~ - X||^2 / Ns at the jump; training time.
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


def ov(s: dict, name: str, key: str = "acc") -> float:
    v = cond(s, name)["overall"][key]
    return np.nan if v is None else v


COLUMNS = [
    ("acc", lambda s: ov(s, "closed")),
    ("recall ok", lambda s: ov(s, "closed", "recall_ok")),
    ("addr ok", lambda s: ov(s, "closed", "addr_ok")),
    ("acc | recall ok", lambda s: ov(s, "closed", "acc_given_recall_ok")),
    ("right, recall wrong", lambda s: ov(s, "closed", "right_despite_wrong_recall")),
    ("cut readback", lambda s: ov(s, "cut_readback")),
    ("cut content", lambda s: ov(s, "cut_content")),
    ("cut complete", lambda s: ov(s, "cut_complete")),
    ("cut complete: = P+kd", lambda s: ov(s, "cut_complete", "answer_is_p_kd_item")),
    ("cut velocity: = X", lambda s: ov(s, "cut_velocity", "answer_is_goal")),
    ("f=0.2 recall", lambda s: ov(s, "f=0.2", "recall_ok")),
    ("f=0.3 recall", lambda s: ov(s, "f=0.3", "recall_ok")),
    ("f=0.3 acc", lambda s: ov(s, "f=0.3")),
    ("f=0.4 recall", lambda s: ov(s, "f=0.4", "recall_ok")),
    ("f=0.4 acc", lambda s: ov(s, "f=0.4")),
    ("q=0.05", lambda s: ov(s, "q=0.05")),
    ("q=0.05 p_zero", lambda s: float(np.mean([r["p_zero"] for r in cond(s, "q=0.05")["by_k"]]))),
    ("content err", lambda s: np.nan if s["content_err_at_jump"] is None else s["content_err_at_jump"]),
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
