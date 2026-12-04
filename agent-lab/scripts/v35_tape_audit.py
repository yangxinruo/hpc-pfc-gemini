"""Offline verification of recorded finite-tape trials and strict success counts."""

import argparse
import json
from pathlib import Path

import numpy as np

from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.mec import STAY, move_index
from scripts.v35_counter_check import rescore


def palindrome_trace(number, width, gap, begin):
    """Independent two-ended scan, expanded to physical moves without the transition table."""
    symbols = [2 + ((number >> bit) & 1) for bit in reversed(range(width))]
    tape = [begin, *symbols, begin + 1]
    head = 0
    trace = []
    def move(d, write=-1):
        nonlocal head
        cmd = move_index((d, 0))
        trace.append((cmd, write, begin+2))
        trace.extend([(cmd, -1, begin+2)] * (gap-1))
        if write >= 0:
            tape[head] = write
        head += d

    while True:
        move(1)
        while tape[head] == 4:
            move(1)
        if head == width + 1:
            break
        left = tape[head]
        move(1, 4)
        while tape[head] in (2, 3):
            move(1)
        move(-1)
        if tape[head] != left:
            break
        move(-1, 4)
        while head:
            move(-1)
    trace.append((STAY, -1, begin + int(symbols == symbols[::-1])))
    return np.asarray(trace), tape, head


def audit_palindrome(folder):
    cfg = json.loads((folder / "run_meta.json").read_text())["config"]
    rows = json.loads((folder / "trials.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    begin = preset_config("v3.5").n_items
    verified = 0
    for cell in summary:
        arm, width = cell["arm"], cell["width"]
        group = [r for r in rows if (r["arm"], r["width"]) == (arm, width)]
        with np.load(folder / f"trace_{arm}_L{width}.npz") as packed:
            for lo in range(0, len(group), cfg["eval_batch"]):
                observed = packed[f"batch_{lo}"]
                for i,row in enumerate(group[lo:lo+cfg["eval_batch"]]):
                    ref, tape, site = palindrome_trace(row["number"], width, cfg["gap"], begin)
                    hist = observed[:, i, :3]
                    stops = np.flatnonzero(hist[:, 2] != begin+2)
                    assert len(stops) <= 1
                    t = int(stops[0] + 1) if len(stops) else None
                    answer = t is not None and hist[t-1, 2] == ref[-1, 2]
                    head = [row["origin"][0] + site*cfg["gap"], row["origin"][1]]
                    strict = (answer and t == len(ref) and np.array_equal(hist[:t], ref)
                              and tape == row["final_tape"] and head == row["final_head"])
                    assert row["trial"] == lo+i and row["halt"] == t
                    assert row["answer_ok"] == answer and row["strict"] == strict
                    assert row["expected_steps"] == len(ref) and row["tape_ok"] == (tape == row["final_tape"])
                    if arm == "no_write":
                        assert (hist[:, 1] == -1).all()
                    verified += 1
        for stats in cell["groups"]:
            selected = [r for r in group if r["palindrome"] == stats["palindrome"]]
            assert stats["n"] == len(selected)
            assert stats["strict"] == sum(r["strict"] for r in selected)
            assert stats["answer"] == sum(r["answer_ok"] for r in selected)
    expected = (len({r["arm"] for r in rows}) * len(cfg["eval_origins"]) * cfg["trials_per_origin"]
                * sum(2**n for n in cfg["pal_eval_widths"]))
    assert verified == len(rows) == expected
    print(f"Verified all {verified} palindrome trials in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    for folder in args.folders:
        if (folder / "widths.json").exists():
            widths = json.loads((folder / "widths.json").read_text())
            done = json.loads((folder / "complete.json").read_text())
            assert set(widths) == {str(w) for w in done["widths"]}
            for path in widths.values():
                rescore(Path(path))
            continue
        if next(folder.glob("trace_native_L*.npz"), None) or next(folder.glob("trace_teacher_L*.npz"), None):
            audit_palindrome(folder)
        else:
            rescore(folder)


if __name__ == "__main__":
    main()
