"""Figures for scripts/t0_walk_recall.py runs (reads summary.json only; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_t0_walk_recall --run-dirs <1D run dir> <2D run dir>

Writes into <first run dir>/figures/ (or --out):
    t0_capacity.png    position -> item bit error and item -> position error vs L / Np
    t0_noisy_cue.png   noisy cues: full model vs no-scaffold control, by flip fraction
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-2, text and surface tokens.
SERIES = ["#2a78d6", "#eb6834"]
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load(run_dir: Path) -> dict:
    data = json.loads((run_dir / "summary.json").read_text())
    data["label"] = f"{data['config']['hpc']['dim']}D, periods {tuple(data['config']['hpc']['periods'])}"
    return data


def per_env(data: dict, key) -> np.ndarray:
    """(n_seeds, n_envs) array of an environment-level value; key may be a function of the env dict."""
    get = key if callable(key) else (lambda e: e[key])
    return np.array([[get(e) for e in s["envs"]] for s in data["per_seed"].values()], dtype=float)


def style(ax, xlabel, ylabel):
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


def plot_capacity(runs: list[dict], out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, facecolor=SURFACE)
    panels = [("position -> item: bit error", lambda e: e["pos2item_bit_error"]),
              ("item -> position (clean cue): position error", lambda e: 1 - e["item2pos_acc"])]
    for ax, (title, key) in zip(axes, panels):
        # The runs nearly coincide: different line styles and marker sizes keep both visible.
        for color, run, ls, ms in zip(SERIES, runs, ("-", "--"), (8, 5)):
            x = per_env(run, "n_over_Np")[0]
            y = per_env(run, key)
            ax.plot(x, y.mean(axis=0), color=color, linewidth=2, linestyle=ls, marker="o", markersize=ms,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=run["label"])
        ax.axvline(1.0, color=TEXT_2, linewidth=1, linestyle=":")
        ax.text(1.03, 0.385, "L = Np", color=TEXT_2, fontsize=9, va="top")
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2.5, 9], labels=["0.25", "0.5", "1", "2.5", "9"])
        ax.set_ylim(-0.01, 0.4)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        style(ax, "environment size L / Np", "error (mean over seeds)" if ax is axes[0] else "")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="lower right", handlelength=3)
    np_ = runs[0]["config"]["hpc"]["n_place"]
    ns = runs[0]["config"]["hpc"]["n_sensory"]
    fig.suptitle(f"T0 without training: Np = {np_}, Ns = {ns}; item -> position errors are the scaffold's "
                 "non-fixed points (0-1 per seed)", color=TEXT_2, fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "t0_capacity.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_noisy(runs: list[dict], out: Path):
    sizes = [[e for e in next(iter(r["per_seed"].values()))["envs"] if "noisy_cue" in e] for r in runs]
    n_cols = max(len(s) for s in sizes)
    fig, axes = plt.subplots(len(runs), n_cols, figsize=(5 * n_cols, 3.6 * len(runs)), sharey=True,
                             squeeze=False, facecolor=SURFACE)
    lines = [("full model: output = clean-cue output", "full_same_as_clean", SERIES[0], "-"),
             ("full model: nearest stored item correct", "full_nearest_acc", SERIES[0], "--"),
             ("no scaffold: output = clean-cue output", "ctrl_same_as_clean", SERIES[1], "-"),
             ("no scaffold: nearest stored item correct", "ctrl_nearest_acc", SERIES[1], "--")]
    for row, (run, envs) in enumerate(zip(runs, sizes)):
        for col, env0 in enumerate(envs):
            ax = axes[row, col]
            i = [e["size"] for e in next(iter(run["per_seed"].values()))["envs"]].index(env0["size"])
            for label, key, color, ls in lines:
                vals = np.array([[r[key] for r in s["envs"][i]["noisy_cue"]] for s in run["per_seed"].values()])
                flips = [r["flip"] for r in env0["noisy_cue"]]
                ax.plot(flips, vals.mean(axis=0), color=color, linestyle=ls, linewidth=2, marker="o",
                        markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{run['label']}: L = {env0['n_positions']} (L / Np = {env0['n_over_Np']:.2g})",
                         color=TEXT, fontsize=10, loc="left")
            style(ax, "fraction of cue bits flipped", "fraction of items" if col == 0 else "")
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="lower left", handlelength=4)
    fig.tight_layout()
    fig.savefig(out / "t0_noisy_cue.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <first run dir>/figures")
    args = ap.parse_args()
    if len(args.run_dirs) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} run directories")
    runs = [load(d) for d in args.run_dirs]
    out = args.out or args.run_dirs[0] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot_capacity(runs, out)
    plot_noisy(runs, out)
    print(f"wrote {out}/t0_capacity.png, {out}/t0_noisy_cue.png")


if __name__ == "__main__":
    main()
