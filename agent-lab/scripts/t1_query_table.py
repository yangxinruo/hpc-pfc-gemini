"""Table of trained T1 first-form runs of both interfaces (I-query: scripts.t1_query_train; I-command:
scripts.t1_rnn_train), grouped by room and setting, mean +- sd over seeds (reads summary.json; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_query_table <sweep dir> [<sweep dir> ...] [--conditions closed closed_hard cut_address]

A sweep directory contributes its run directories (<name>_s<seed>/ with a summary.json); a run directory counts as
itself. Groups: (dim, interface, query rank, readback, address readback, held-out k, training environments).
Columns per condition: answer right, last address = destination, answer right given the right last address.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from hpcpfc_lab.report import stats, table


def run_dirs(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        if (p / "summary.json").exists():
            out.append(p)
        else:
            out += sorted(d for d in p.iterdir() if (d / "summary.json").exists())
    return out


def group_key(s: dict) -> tuple:
    c = s["config"]
    kind = "I-query" if "query" in c else "I-command"
    q = c["pfc"].get("query_rank", 0)
    qname = "-" if kind == "I-command" else ("full" if q is None else str(q))
    train_k, test_k = c["resolved"]["train_k"], c["resolved"]["test_k"]
    held = sorted(set(test_k) - set(train_k))
    return (c["hpc"]["dim"], kind, qname, s["readback"], bool(c["task"].get("address_readback")),
            ",".join(map(str, held)) or "-", str(c["split"]["n_train_envs"] or "fresh"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--conditions", nargs="+", default=["closed", "closed_hard", "cut_address", "cut_readback"])
    args = ap.parse_args()
    groups = defaultdict(list)
    for d in run_dirs(args.paths):
        s = json.loads((d / "summary.json").read_text())
        groups[group_key(s)].append(s)
    head = ["dim", "interface", "query", "readback", "addr rb", "held-out k", "train envs", "n"]
    for c in args.conditions:
        head += [f"{c} acc", f"{c} addr ok", f"{c} acc|addr"]
    rows = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        ss = groups[key]
        row = [str(key[0]), key[1], key[2], key[3], "y" if key[4] else "n", key[5], key[6], str(len(ss))]
        for c in args.conditions:
            o = [next((x["overall"] for x in s["conditions"] if x["name"] == c), None) for s in ss]
            if all(v is None for v in o):
                row += ["-", "-", "-"]
                continue
            row += [stats([v[f] for v in o if v is not None]) for f in ("acc", "addr_ok", "acc_given_addr_ok")]
        rows.append(row)
    print(table(head, rows))


if __name__ == "__main__":
    main()
