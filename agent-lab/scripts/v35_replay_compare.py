"""Paired, question-by-question comparison of two (or more) nine-task evaluations of the V3.5 common dev pack.

Inputs are `scripts.v35_common_dev evaluate --kind nine` output directories (predictions.jsonl). For every cell
(suite, rule, pairing, L) it reports correct / n per arm and, against the reference arm (the first --arm), the number
of questions newly right and newly wrong, with an exact two-sided sign test on those discordant pairs. Writes
compare.json and compare.png into a new run directory. No simulation here.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

from hpcpfc_lab.analysis.plotstyle import INK2, SERIES, setup
from hpcpfc_lab.paths import new_run_dir, write_run_meta


def sign_test(a: int, b: int) -> float:
    """Exact two-sided binomial (p = 0.5) p-value for a vs b discordant pairs."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load(path: Path) -> dict:
    return {r["id"]: r for r in (json.loads(x) for x in (path / "predictions.jsonl").read_text().splitlines())}


def cell_of(r) -> str:
    return f"{r['suite']}/{r['rule']}/{r['pairing']}/L{r['L']}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", nargs=2, action="append", metavar=("NAME", "EVAL_DIR"), required=True,
                    help="name and evaluate output dir; the first arm is the reference of the paired counts")
    ap.add_argument("--tag", default="v35_replay_compare")
    args = ap.parse_args()
    names = [n for n, _ in args.arm]
    preds = {n: load(Path(p)) for n, p in args.arm}
    ids = set(preds[names[0]])
    for n in names[1:]:
        if set(preds[n]) != ids:
            raise ValueError(f"{n}: question IDs differ from {names[0]}")
    out = new_run_dir(args.tag)
    write_run_meta(out, {"arms": args.arm}, 0)
    ref = names[0]
    cells = defaultdict(list)
    for q in sorted(ids):
        cells[cell_of(preds[ref][q])].append(q)
    table = {}
    for cell, qs in sorted(cells.items()):
        row = {"n": len(qs)}
        for n in names:
            row[n] = sum(preds[n][q]["correct"] for q in qs)
        for n in names[1:]:
            up = [q for q in qs if preds[n][q]["correct"] and not preds[ref][q]["correct"]]
            down = [q for q in qs if preds[ref][q]["correct"] and not preds[n][q]["correct"]]
            row[f"{n}_new_right"], row[f"{n}_new_wrong"] = len(up), len(down)
            row[f"{n}_p"] = sign_test(len(up), len(down))
            row[f"{n}_new_right_ids"], row[f"{n}_new_wrong_ids"] = up, down
        table[cell] = row
    # pooled groups
    pools = {
        "dual A1+A5 L4-12": lambda c: c.startswith("dual/A1/") or c.startswith("dual/A5/"),
        "dual A1+A5 L8": lambda c: (c.startswith("dual/A1/") or c.startswith("dual/A5/")) and c.endswith("/L8"),
        "dual A3 L4-12": lambda c: c.startswith("dual/A3/"),
        "single A1+A5 L4-12": lambda c: c.startswith("single/A1/") or c.startswith("single/A5/"),
        "dual B0-B4 (all pairings)": lambda c: c.split("/")[0] == "dual" and c.split("/")[1][0] == "B",
        "single B0-B4": lambda c: c.split("/")[0] == "single" and c.split("/")[1][0] == "B",
    }
    pooled = {}
    for name, keep in pools.items():
        rows = [r for c, r in table.items() if keep(c)]
        p = {"n": sum(r["n"] for r in rows), **{n: sum(r[n] for r in rows) for n in names}}
        for n in names[1:]:
            p[f"{n}_new_right"] = sum(r[f"{n}_new_right"] for r in rows)
            p[f"{n}_new_wrong"] = sum(r[f"{n}_new_wrong"] for r in rows)
            p[f"{n}_p"] = sign_test(p[f"{n}_new_right"], p[f"{n}_new_wrong"])
        pooled[name] = p
    (out / "compare.json").write_text(json.dumps({"arms": args.arm, "cells": table, "pooled": pooled}, indent=1))

    # print tables
    hdr = f"{'cell':34s} {'n':>3s} " + " ".join(f"{n:>8s}" for n in names)
    hdr += "".join(f"  {n[:6]}:+/-  p" for n in names[1:])
    print(hdr)
    for cell, r in table.items():
        line = f"{cell:34s} {r['n']:3d} " + " ".join(f"{r[n]:8d}" for n in names)
        line += "".join(f"  {r[f'{n}_new_right']:3d}/{r[f'{n}_new_wrong']:<3d} {r[f'{n}_p']:.2f}" for n in names[1:])
        print(line)
    print("\npooled:")
    for name, p in pooled.items():
        line = f"{name:34s} {p['n']:3d} " + " ".join(f"{p[n]:8d}" for n in names)
        line += "".join(f"  {p[f'{n}_new_right']:3d}/{p[f'{n}_new_wrong']:<3d} {p[f'{n}_p']:.3f}" for n in names[1:])
        print(line)

    # figure: replay and B cells, dual and single
    plt = setup()
    show = [c for c in table if c.split("/")[1] in ("A1", "A3", "A5")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1]})
    for ax, suite in zip(axs, ("dual", "single")):
        cs = [c for c in show if c.startswith(suite + "/")]
        x = np.arange(len(cs))
        w = 0.8 / len(names)
        for i, n in enumerate(names):
            vals = [table[c][n] for c in cs]
            ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w * 0.92, color=SERIES[i], label=n)
            for xx, v in zip(x + (i - (len(names) - 1) / 2) * w, vals):
                ax.text(xx, v + 0.2, str(v), ha="center", va="bottom", fontsize=6, color=INK2)
        ax.set_xticks(x, [c.split("/")[1] + " " + c.split("/")[-1] for c in cs], fontsize=7.5)
        ax.set_ylim(0, 27)
        ax.axhline(24, color=INK2, lw=0.6, ls=":")
        ax.set_title(f"{suite} env, strict correct of 24")
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(names))
    fig.tight_layout()
    fig.savefig(out / "compare.png")
    print(out)


if __name__ == "__main__":
    main()
