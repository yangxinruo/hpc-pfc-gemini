"""Figures for scripts/t1_handset.py runs (reads summary.json and outputs_seed*.npz; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_t1_handset --run-dirs <1D run dir> <2D run dir>

Writes into <first run dir>/figures/ (or --out):
    t1_example.png    seed 0. (a) 1D, exact: overlap of s_hat with every stored item along one imagined
                      walk of the largest k (the readout walks along the track to the answer);
                      (b) 1D, noisiest q: position error of the imagined walk vs step, one line per query
                      of the largest k; (c) 2D, the same queries' imagined paths in the room, exact vs
                      noisiest q
    t1_accuracy.png   (a, b) accuracy vs k (mean over seeds, bars = sd): exact, the two controls, and each
                      velocity-noise level q next to its predicted P(net extra displacement = 0) (dashed);
                      (c) accuracy at the largest k by readback (random rank r or full), 1D solid / 2D dashed
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-3 (validated all-pairs; aqua is below 3:1 on the
# surface, so its line is labelled), the blue ordinal ramp for the noise level q, text and surface tokens.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TEXT, TEXT_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a9a8a2", "#e4e3df", "#fcfcfb"
BLUE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
             "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#eef4fc"] + BLUE_RAMP)
DIM_STYLE = {1: "-", 2: "--"}


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=9.5, color=TEXT)


def axis_labels(ax, size=8.5):
    ax.set_xlabel(ax.get_xlabel(), color=TEXT_2, fontsize=size)
    ax.set_ylabel(ax.get_ylabel(), color=TEXT_2, fontsize=size)


def q_colors(qs):
    """Ordinal blue steps, lighter for smaller q."""
    steps = np.linspace(1, len(BLUE_RAMP) - 1, len(qs)).round().astype(int)
    return {q: BLUE_RAMP[i] for q, i in zip(qs, steps)}


def load(run_dir: Path):
    summary = json.loads((run_dir / "summary.json").read_text())
    seeds = summary["seeds"]
    arrays = {s: np.load(run_dir / f"outputs_seed{s}.npz") for s in seeds}
    return summary, arrays


def cond_rows(summary: dict, name: str) -> list[list[dict]]:
    per_seed = [next(c for c in summary["per_seed"][str(s)]["conditions"] if c["name"] == name)["by_k"]
                for s in summary["seeds"]]
    return [list(rs) for rs in zip(*per_seed)]


def wrap(x, side):
    return (x + side // 2) % side - side // 2


# --- figure 1 -------------------------------------------------------------------------------------

def plot_example(runs: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    for ax in axes:
        style(ax)

    if 1 in runs:
        summary, arrays = runs[1]
        a = arrays[summary["seeds"][0]]
        k = a["queries/k"]
        k_max = int(k.max())
        first = np.flatnonzero(k == k_max)[0]
        ov = a["exact/example_overlap"]                              # (k_max + 1, L)
        ax = axes[0]
        ax.grid(False)
        im = ax.imshow(ov, aspect="auto", origin="lower", cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
        s_idx, d_idx = int(a["queries/start_idx"][first]), int(a["queries/answer"][first])
        ax.plot([s_idx], [0], "o", ms=7, mfc=ORANGE, mec=SURFACE, mew=1.5)
        ax.plot([d_idx], [k_max], "s", ms=7, mfc=ORANGE, mec=SURFACE, mew=1.5)
        L = ov.shape[1]
        for name, (xi, yi), dy in (("start", (s_idx, 0), 8), ("answer", (d_idx, k_max), -14)):
            right = xi > L / 2
            ax.annotate(name, (xi, yi), xytext=(-8 if right else 8, dy), textcoords="offset points", fontsize=8,
                        color=TEXT, ha="right" if right else "left")
        ax.set_xlabel("stored item (route index along the track)")
        ax.set_ylabel("imagined step t")
        axis_labels(ax)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
        cb.set_label("overlap  s_hat · item / Ns", fontsize=8, color=TEXT_2)
        cb.ax.tick_params(labelsize=7, colors=TEXT_2)
        title(ax, f"(a) 1D, exact: CA1 readout along one imagined walk (k = {k_max})")

        noisy = sorted(c["q"] for c in summary["per_seed"][str(summary["seeds"][0])]["conditions"] if c["q"])
        q = noisy[-1]
        side = math.prod(summary["config"]["hpc"]["periods"])
        ex = a[f"exact/path_flat_k{k_max}"].astype(np.int64)
        nz = a[f"q{q:g}/path_flat_k{k_max}"].astype(np.int64)
        err = wrap(nz - ex, side)                                     # (k_max + 1, n)
        ax = axes[1]
        t = np.arange(k_max + 1)
        right = err[-1] == 0
        n_show = min(40, err.shape[1])
        for j in range(n_show):
            ax.plot(t, err[:, j], color=BLUE if right[j] else ORANGE, lw=1.0, alpha=0.6)
        ax.axhline(0, color=TEXT_2, lw=1)
        ax.set_xlabel("imagined step t")
        ax.set_ylabel("imagined − intended position")
        axis_labels(ax)
        ax.text(0.02, 0.97, f"q = {q:g}, {n_show} of {err.shape[1]} queries shown\n"
                f"blue: ends at the right place ({right.mean():.0%} of all)\norange: ends elsewhere",
                transform=ax.transAxes, va="top", fontsize=8, color=TEXT)
        title(ax, "(b) 1D, imagined velocity noise: the walk drifts locally")

    if 2 in runs:
        summary, arrays = runs[2]
        a = arrays[summary["seeds"][0]]
        k = a["queries/k"]
        k_max = int(k.max())
        idx = np.flatnonzero(k == k_max)
        side = math.prod(summary["config"]["hpc"]["periods"])
        size = summary["config"]["t1"]["env_size"]
        lo = np.broadcast_to(np.asarray(summary["config"]["t1"]["env_lower"]), (2,))
        noisy = sorted(c["q"] for c in summary["per_seed"][str(summary["seeds"][0])]["conditions"] if c["q"])
        q = noisy[-1]
        ex = a[f"exact/path_flat_k{k_max}"].astype(np.int64)
        nz = a[f"q{q:g}/path_flat_k{k_max}"].astype(np.int64)
        xy = lambda f: (wrap(f // side, side), wrap(f % side, side))
        ax = axes[2]
        ax.add_patch(Rectangle((lo[0] - 0.5, lo[1] - 0.5), size, size, fill=False, ec=TEXT_2, lw=1.2))
        rng = np.random.default_rng(0)
        pick = rng.choice(len(idx), size=min(6, len(idx)), replace=False)
        for n_line, j in enumerate(pick):
            jitter = (n_line - len(pick) / 2) * 0.06
            x0, y0 = xy(ex[:, j])
            x1, y1 = xy(nz[:, j])
            ax.plot(x0 + jitter, y0 + jitter, color=TEXT, lw=1.6, alpha=0.8, label="exact" if n_line == 0 else None)
            ax.plot(x1 - jitter, y1 - jitter, color=BLUE, lw=1.2, label=f"q = {q:g}" if n_line == 0 else None)
            ax.plot(x0[0] + jitter, y0[0] + jitter, "o", ms=5, color=TEXT)
            ax.plot(x0[-1] + jitter, y0[-1] + jitter, "s", ms=6, mfc=SURFACE, mec=TEXT)
            ok = nz[-1, j] == ex[-1, j]
            ax.plot(x1[-1] - jitter, y1[-1] - jitter, "x" if not ok else "+", ms=7, mew=1.8,
                    color=ORANGE if not ok else BLUE)
        ax.set_aspect("equal")
        ax.set_xlim(lo[0] - 3, lo[0] + size + 2)
        ax.set_ylim(lo[1] - 3, lo[1] + size + 2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        axis_labels(ax)
        ax.legend(fontsize=7.5, loc="upper right", frameon=False)
        ax.text(0.02, 0.02, "circle: start, square: intended end\norange x: noisy walk ends elsewhere",
                transform=ax.transAxes, fontsize=7.5, color=TEXT_2)
        title(ax, f"(c) 2D room: 6 walks, k = {k_max}, exact vs noisy")

    fig.tight_layout()
    fig.savefig(out / "t1_example.png", dpi=150, facecolor="white")
    plt.close(fig)


# --- figure 2 -------------------------------------------------------------------------------------

def _line(ax, rows, key, color, ls="-", lw=2, marker="o", text=None, extract=None, dy=0):
    ks = [rs[0]["k"] for rs in rows]
    vals = np.array([[extract(r) if extract else r["acc"][key] for r in rs] for rs in rows])
    ax.errorbar(ks, vals.mean(axis=1), yerr=vals.std(axis=1), color=color, ls=ls, lw=lw, marker=marker, ms=4,
                capsize=2)
    if text:
        ax.annotate(text, (ks[-1], vals.mean(axis=1)[-1]), xytext=(5, dy), textcoords="offset points",
                    fontsize=7.5, color=TEXT, va="center")


def plot_accuracy(runs: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for ax in axes:
        style(ax)
    for col, dim in enumerate((1, 2)):
        if dim not in runs:
            continue
        summary, _ = runs[dim]
        ax = axes[col]
        noisy = sorted(c["q"] for c in summary["per_seed"][str(summary["seeds"][0])]["conditions"] if c["q"])
        colors = q_colors(noisy)
        for q in noisy:
            rows = cond_rows(summary, f"q={q:g}")
            _line(ax, rows, "full", colors[q], text=f"q = {q:g}")
            ks = [rs[0]["k"] for rs in rows]
            ax.plot(ks, [rs[0]["p_zero"] for rs in rows], color=colors[q], ls=":", lw=1.5)
        _line(ax, cond_rows(summary, "exact"), "full", TEXT, text="exact")
        _line(ax, cond_rows(summary, "cut_velocity"), "full", ORANGE, text="cut velocity", dy=-6)
        _line(ax, cond_rows(summary, "cut_readback"), "full", AQUA, text="cut readback", dy=6)
        rows = cond_rows(summary, "cut_readback")
        ax.plot([rs[0]["k"] for rs in rows], [np.mean([r["best_constant"] for r in rs]) for rs in rows],
                color=MUTED, ls="--", lw=1.2)
        ax.annotate("best constant answer", (rows[0][0]["k"], np.mean([r["best_constant"] for r in rows[0]])),
                    xytext=(0, 6), textcoords="offset points", fontsize=7, color=TEXT_2)
        if dim == 1:
            ax.set_xscale("log", base=2)
            ax.set_xticks([rs[0]["k"] for rs in rows])
            ax.set_xticklabels([str(rs[0]["k"]) for rs in rows])
        ax.set_ylim(-0.04, 1.06)
        ax.set_xlabel("steps k")
        ax.set_ylabel("accuracy (full readback)")
        axis_labels(ax)
        env = summary["config"]["t1"]["env_size"]
        where = f"track of {env}" if dim == 1 else f"{env} x {env} room"
        title(ax, f"({'ab'[col]}) {dim}D, {where}: accuracy vs k  (dotted: predicted)")
        ax.margins(x=0.12)

    ax = axes[2]
    for dim in (1, 2):
        if dim not in runs:
            continue
        summary, _ = runs[dim]
        s0 = summary["per_seed"][str(summary["seeds"][0])]
        names = [n for n in s0["readbacks"] if n != "full"] + ["full"]
        noisy = sorted(c["q"] for c in s0["conditions"] if c["q"])
        colors = q_colors(noisy)
        x = np.arange(len(names))
        for cname, color in [("exact", TEXT)] + [(f"q={q:g}", colors[q]) for q in noisy]:
            last = cond_rows(summary, cname)[-1]
            vals = [np.mean([r["acc"][n] for r in last]) for n in names]
            ax.plot(x, vals, color=color, ls=DIM_STYLE[dim], lw=1.6, marker="o", ms=3.5)
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace("r", "r = ") if n != "full" else "full" for n in names], fontsize=7.5)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("readback V^T [s_hat; e]")
    ax.set_ylabel("accuracy at the largest k")
    axis_labels(ax)
    ax.text(0.02, 0.03, "black: exact; blue: q (darker = larger)\nsolid 1D (k = 128), dashed 2D (k = 13)",
            transform=ax.transAxes, fontsize=7.5, color=TEXT_2)
    title(ax, "(c) readback rank does not change the answer")
    fig.tight_layout()
    fig.savefig(out / "t1_accuracy.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", nargs="+", required=True, help="1D and / or 2D run directories")
    ap.add_argument("--out", default=None, help="output directory (default: <first run dir>/figures)")
    args = ap.parse_args()
    runs = {}
    for d in args.run_dirs:
        summary, arrays = load(Path(d))
        runs[summary["config"]["hpc"]["dim"]] = (summary, arrays)
    out = Path(args.out) if args.out else Path(args.run_dirs[0]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot_example(runs, out)
    plot_accuracy(runs, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
