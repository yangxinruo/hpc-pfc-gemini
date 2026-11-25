"""Figures for the M3 exit-1 decoding run (scripts/v11_exit1_decode.py with configs/v11/m3_exit1_decode.json;
reads results.json only).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m3_exit1 --run-dir <run dir>

Writes into <run dir>/figures/ (or --out):
    m3_exit1.png      training vs test region accuracy per input, for B1 (displacement), B3 and B4 each asked
                      directly (categorical target) and through named displacements (answer derived from them)
    m3_exit1_gap.png  test-region accuracy of B3 / B4 by how clear the answer is (the gap |d_X - d_Y|, ||dx| - |dy||),
                      direct vs derived, per input
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.v11_plot_m1 import SERIES, SURFACE, TEXT, TEXT_2, style  # noqa: E402

INPUT_NAMES = {"learned_P": "P_r h\nlearned", "random_P": "P_r h\nrandom", "h": "h", "mec_phase": "MEC\nphase",
               "place": "place\ncells"}
# (panel title, target, accuracy key prefix, chance)
PANELS = [("B1 displacement (dx and dy exact)", "displacement", "acc", 1 / 289),
          ("B3 nearer: answer directly", "near", "acc", 0.5),
          ("B3 nearer: from named X - me, Y - me", "near_disp", "acc_derived", 0.5),
          ("B4 side: answer directly", "direction", "acc", 0.25),
          ("B4 side: from named X - Y", "direction_disp", "acc_derived", 0.25)]


def key(r: dict) -> str:
    return r["input"]


def collect(rows: list[dict], target: str, field: str) -> dict:
    """{input: values over seeds} for `field` of `target` (inputs with several d_r: the first d_r)."""
    out = defaultdict(list)
    for r in rows:
        if r["target"] == target and field in r:
            out[key(r)].append(r[field])
    return out


def fig_main(rows, out):
    inputs = [k for k in INPUT_NAMES if any(key(r) == k for r in rows)]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(20, 4.4), facecolor=SURFACE, sharey=True)
    x = np.arange(len(inputs))
    w = 0.38
    for ax, (title, target, prefix, chance) in zip(axes, PANELS):
        for off, region, c, lab in ((-w / 2, "train", SERIES[0], "training region"),
                                    (w / 2, "test", SERIES[1], "test region (unseen phases)")):
            vals = collect(rows, target, f"{prefix}_{region}")
            mean = [np.mean(vals[i]) if vals[i] else np.nan for i in inputs]
            ax.bar(x + off, mean, width=w - 0.04, color=c, label=lab)
            for i, name in enumerate(inputs):
                ax.plot(np.full(len(vals[name]), x[i] + off), vals[name], linestyle="none", marker="o", markersize=3,
                        color=TEXT_2)
                if region == "test" and not np.isnan(mean[i]):
                    ax.text(x[i] + off, mean[i] + 0.02, f"{mean[i]:.2f}", ha="center", fontsize=7, color=TEXT_2)
        ax.axhline(chance, color=TEXT_2, linewidth=1, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([INPUT_NAMES[i] for i in inputs], fontsize=8)
        style(ax, "", "accuracy" if ax is axes[0] else "", title)
        ax.set_ylim(0, 1.08)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, labelcolor=TEXT_2, loc="upper right", ncol=2)
    fig.suptitle("Exit-1 decoding for stage B: probe trained in x in [0, 30), tested in both regions (dots: seeds; "
                 "dashed: chance)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "m3_exit1.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_gap(rows, out):
    inputs = [k for k in INPUT_NAMES if any(key(r) == k for r in rows)]
    pairs = [("B3 nearer", "near", "near_disp"), ("B4 side", "direction", "direction_disp")]
    fig, axes = plt.subplots(len(pairs), len(inputs), figsize=(3.4 * len(inputs), 6.4), facecolor=SURFACE,
                             sharey=True, squeeze=False)
    for pi, (name, direct, via) in enumerate(pairs):
        for ii, inp in enumerate(inputs):
            ax = axes[pi, ii]
            for target, field, c, lab in ((direct, "acc_test_by_gap", SERIES[0], "answer directly"),
                                          (via, "acc_derived_test_by_gap", SERIES[1], "from named displacements")):
                per_seed = [r[field] for r in rows if r["target"] == target and key(r) == inp and field in r]
                if not per_seed:
                    continue
                gaps = sorted({int(g) for d in per_seed for g in d})
                vals = np.array([[d.get(str(g), d.get(g, np.nan)) for g in gaps] for d in per_seed], dtype=float)
                for row in vals:
                    ax.plot(gaps, row, color=c, linewidth=1, alpha=0.35)
                ax.plot(gaps, vals.mean(axis=0), color=c, linewidth=2, label=lab)
            style(ax, "gap" if pi == len(pairs) - 1 else "", f"{name}: test acc" if ii == 0 else "",
                  INPUT_NAMES[inp].replace("\n", " "))
            ax.set_ylim(0, 1.05)
    axes[0, -1].legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="lower right")
    fig.suptitle("Test region by gap: B3 |d_X - d_Y|, B4 ||dx| - |dy|| (larger = clearer answer)", color=TEXT,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m3_exit1_gap.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run_dir)
    rows = json.loads((run / "results.json").read_text())["rows"]
    out = Path(args.out) if args.out else run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_main(rows, out)
    fig_gap(rows, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
