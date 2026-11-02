"""Figures for scripts/v11_m1_check.py runs (reads results.json only; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m1 --run-dir <run dir>

Writes into <run dir>/figures/ (or --out):
    m1_ceiling.png    oracle accuracy vs L per driver; query steps the oracle needs vs L (A4: comparison vs scan)
    m1_hpc_alone.png  HPC alone vs L per rule (episode and per-answer accuracy)
    m1_recovery.png   after one wrong command: fraction answered right within the normal T_q; extra steps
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

# Reference palette (dataviz skill): categorical slots 1-6 in fixed order (adjacent pairs validated for lines),
# one slot per driver so a rule keeps its color in every figure.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
DRIVERS = ["A1", "A2", "A3", "A4-compare", "A4-scan", "A5"]
COLOR = dict(zip(DRIVERS, SERIES))
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style(ax, xlabel, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")


def pooled(results: dict, check: str, by: str, value: str) -> dict:
    """{series: (L (n,), values (n_seeds, n))}: `value` averaged over the other conditions, per seed."""
    out = {}
    seeds = list(results)
    names = list(dict.fromkeys(r[by] for r in results[seeds[0]][check]["rows"]))
    for name in names:
        per_seed = []
        for s in seeds:
            acc = defaultdict(list)
            for r in results[s][check]["rows"]:
                if r[by] == name and r[value] is not None:
                    acc[r["L"]].append(r[value])
            Ls = sorted(acc)
            per_seed.append([np.mean(acc[L]) for L in Ls])
        out[name] = (np.array(Ls), np.array(per_seed, dtype=float))
    return out


def lines(ax, data: dict, label_last: bool = True):
    for name, (L, vals) in data.items():
        color = COLOR.get(name, COLOR.get(f"{name}-compare", TEXT_2))
        for row in vals:
            ax.plot(L, row, color=color, linewidth=1, alpha=0.35)
        ax.plot(L, vals.mean(axis=0), color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, label=name)
    ax.set_xscale("log", base=2)
    ticks = sorted({int(x) for _, (L, _) in data.items() for x in L})
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2)


def fig_ceiling(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    lines(axes[0], pooled(results, "ceiling", "driver", "episode_acc"))
    axes[0].set_ylim(0.9, 1.005)
    style(axes[0], "sequence length L", "episode accuracy", "Oracle in PFC's place")
    lines(axes[1], pooled(results, "ceiling", "driver", "steps_mean"))
    axes[1].set_ylim(0, None)
    style(axes[1], "sequence length L", "query steps until the last answer (mean)", "Steps the oracle needs")
    axes[1].annotate("A2 and A4-compare: 4 steps at every L", (24, 4), xytext=(0, -6), textcoords="offset points", va="top",
                     color=TEXT_2, fontsize=9, ha="right")
    fig.suptitle("M1 ceiling (pooled over D, regions and object sets; thin lines = seeds, markers = mean)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m1_ceiling.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_hpc_alone(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    lines(axes[0], pooled(results, "hpc_alone", "rule", "episode_acc"))
    style(axes[0], "sequence length L", "episode accuracy", "HPC alone: whole episode right")
    lines(axes[1], pooled(results, "hpc_alone", "rule", "answer_acc"))
    style(axes[1], "sequence length L", "accuracy per answer", "HPC alone: per answer")
    for ax in axes:
        ax.set_ylim(-0.03, 1.03)
    fig.suptitle("M1 HPC alone: cue BEGIN + jump, then +x every step; answer = item nearest to x_rec "
                 "(A4 has no binary answer, not scored)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m1_hpc_alone.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_recovery(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    lines(axes[0], pooled(results, "recovery", "driver", "acc_within_Tq"))
    axes[0].set_ylim(0.5, 1.02)
    style(axes[0], "sequence length L", "fraction right within the normal T_q", "After one wrong command")
    lines(axes[1], pooled(results, "recovery", "driver", "extra_mean"))
    style(axes[1], "sequence length L", "extra query steps (mean, right episodes)", "Cost of the detour")
    fig.suptitle("M1 recovery: one random wrong command at a random query step (given enough steps, every episode "
                 "ends right)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m1_recovery.png", dpi=150, facecolor=SURFACE)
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
    results = data["results"]
    first = results[next(iter(results))]
    if "ceiling" in first:
        fig_ceiling(results, out)
    if "hpc_alone" in first:
        fig_hpc_alone(results, out)
    if "recovery" in first:
        fig_recovery(results, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
