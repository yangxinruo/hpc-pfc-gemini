"""Figures for scripts/v11_m3_train_check.py (reads results.json only).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m3_train_check --run-dir <run dir>

Writes into <run dir>/figures/ (or --out):
    m3_check_start.png    step 0, training split: stage A per rule over L with BLANK off and on; rooms per rule over K,
                          one line per room side n (BLANK on)
    m3_check_overfit.png  a small fixed batch: loss terms and episode accuracy (rooms, stage A) over the steps
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.v11_plot_m1 import SERIES, SURFACE, TEXT, TEXT_2, style  # noqa: E402

A_RULES = ["A1", "A2", "A3", "A4", "A5"]
B_RULES = ["B0", "B1", "B2", "B3", "B4"]


def fig_start(st: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), facecolor=SURFACE)
    ax = axes[0]
    for (key, ls, lab) in (("no_blank", "--", "BLANK off"), ("blank", "-", "BLANK on")):
        acc = st[key]["a"]
        for ri, rule in enumerate(A_RULES):
            pts = sorted((int(k.split("|")[1]), v) for k, v in acc.items() if k.split("|")[0] == rule)
            if not pts:
                continue
            L, v = zip(*pts)
            ax.plot(range(len(L)), v, linestyle=ls, color=SERIES[ri], linewidth=2, marker="o", markersize=5,
                    label=f"{rule} ({lab})")
    ax.set_xticks(range(len(L)))
    ax.set_xticklabels([str(x) for x in L])
    ax.set_ylim(-0.03, 1.05)
    style(ax, "L", "episode accuracy", "Stage A at the start (the source PFC, extended)")
    ax.legend(frameon=False, fontsize=7, labelcolor=TEXT_2, ncol=2, loc="lower left")

    ax = axes[1]
    acc = st["blank"]["b"]
    Ks = sorted({int(k.split("|")[2]) for k in acc})
    x = np.arange(len(B_RULES))
    sides = sorted({int(k.split("|")[1]) for k in acc})
    w = 0.8 / len(sides)
    for si, n in enumerate(sides):
        vals = [np.mean([v for k, v in acc.items() if k.split("|")[0] == r and int(k.split("|")[1]) == n])
                for r in B_RULES]
        ax.bar(x + (si - (len(sides) - 1) / 2) * w, vals, width=w - 0.03, color=SERIES[si], label=f"n = {n}")
    ax.set_xticks(x)
    ax.set_xticklabels(B_RULES)
    ax.set_ylim(0, 1.05)
    style(ax, "", "episode accuracy (mean over K " + ", ".join(map(str, Ks)) + ")", "Rooms at the start (BLANK on)")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.suptitle("Step 0 on the training split", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m3_check_start.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_overfit(ov: dict, out: Path):
    cv = ov["curve"]
    s = [p["step"] for p in cv]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), facecolor=SURFACE)
    ax = axes[0]
    for i, k in enumerate(("answer", "cmd", "cue")):        # (the total can be negative: A4's REINFORCE term)
        ax.plot(s, [max(p[k], 1e-6) for p in cv], color=SERIES[i], linewidth=2, label=k)
    ax.set_yscale("log")
    style(ax, "step", "loss", f"Fixed batch of {ov['B']} ({ov['rooms']} rooms)")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2)
    ax = axes[1]
    ax.plot(s, [p["acc_rooms"] for p in cv], color=SERIES[0], linewidth=2, label="rooms")
    ax.plot(s, [p["acc_a"] for p in cv], color=SERIES[1], linewidth=2, label="stage A")
    ax.set_ylim(-0.03, 1.05)
    style(ax, "step", "episode accuracy (PFC's own run)", "Overfitting the fixed batch")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "m3_check_overfit.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run_dir)
    res = json.loads((run / "results.json").read_text())
    out = Path(args.out) if args.out else run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if "start" in res:
        fig_start(res["start"], out)
    if "overfit" in res:
        fig_overfit(res["overfit"], out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
