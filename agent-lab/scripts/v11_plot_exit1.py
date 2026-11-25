"""Figures for scripts/v11_exit1_decode.py runs (reads results.json only).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_exit1 --run-dir <run dir>

Writes into <run dir>/figures/ (or --out):
    exit1_regions.png  accuracy in the training vs the test region per input, for both targets
    exit1_absdx.png    order target: test-region accuracy vs |dx| per input (d_r 16 for the bottlenecked inputs)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Reference palette (dataviz skill): slots 1-2 for the two regions; slots 1-5 for the inputs (adjacent pairs validated).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
REGION_COLOR = {"train": SERIES[0], "test": SERIES[1]}


def style(ax, xlabel, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")


def label(r: dict) -> str:
    return f"{r['input']}\nd_r {r['d_r']}" if r["d_r"] else r["input"]


def fig_regions(rows, out, chance):
    targets = list(dict.fromkeys(r["target"] for r in rows))
    fig, axes = plt.subplots(len(targets), 1, figsize=(12, 3.6 * len(targets)), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, target in zip(axes, targets):
        rs = [r for r in rows if r["target"] == target]
        keys = list(dict.fromkeys(label(r) for r in rs))
        x = np.arange(len(keys))
        for j, region in enumerate(("train", "test")):
            vals = [[r[f"acc_{region}"] for r in rs if label(r) == k] for k in keys]
            mean = np.array([np.mean(v) for v in vals])
            ax.bar(x + (j - 0.5) * 0.38, mean, width=0.36, color=REGION_COLOR[region], label=f"{region} region",
                   edgecolor=SURFACE, linewidth=2)
            for i, v in enumerate(vals):
                ax.scatter(np.full(len(v), x[i] + (j - 0.5) * 0.38), v, s=10, color=TEXT_2, zorder=3)
        ax.axhline(chance[target], color=TEXT_2, linewidth=1, linestyle=":")
        ax.text(len(keys) - 0.5, chance[target], " chance", color=TEXT_2, fontsize=9, va="bottom", ha="right")
        ax.set_xticks(x)
        ax.set_xticklabels(keys, fontsize=8)
        ax.set_ylim(0, 1.05)
        style(ax, "", "accuracy", f"target: {target}")
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    fig.suptitle("M1 exit-1 decoding: probe trained on pairs in x in [0, 30), tested on fresh pairs in both regions "
                 "(bars = mean over seeds, dots = seeds)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "exit1_regions.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_absdx(rows, out, d_r=16):
    rs = [r for r in rows if r["target"] == "order" and r["d_r"] in (None, d_r)]
    keys = list(dict.fromkeys(label(r).replace("\n", ", ") for r in rs))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE, sharey=True)
    for ax, region in zip(axes, ("train", "test")):
        for color, k in zip(SERIES, keys):
            sel = [r for r in rs if label(r).replace("\n", ", ") == k]
            by = [r[f"acc_{region}_by_absdx"] for r in sel]
            mags = sorted(int(m) for m in by[0])
            vals = np.array([[b[str(m)] if str(m) in b else b[m] for m in mags] for b in by])
            ax.plot(mags, vals.mean(axis=0), color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1, label=k)
        ax.axhline(0.5, color=TEXT_2, linewidth=1, linestyle=":")
        ax.set_ylim(-0.03, 1.03)
        style(ax, "|dx| between the two positions", "accuracy (B after A?)", f"{region} region")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="lower right")
    fig.suptitle(f"M1 exit-1 decoding, order target (A4) by distance; d_r {d_r} for P h; mean over seeds",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "exit1_absdx.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    out = Path(args.out) if args.out else run_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((run_dir / "results.json").read_text())
    meta = json.loads((run_dir / "run_meta.json").read_text())
    disp_max = meta["config"]["decode"]["disp_max"]
    rows = data["rows"]
    fig_regions(rows, out, {"order": 0.5, "displacement": 1 / (2 * disp_max + 1) ** 2})
    if any(r["target"] == "order" for r in rows):
        fig_absdx(rows, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
