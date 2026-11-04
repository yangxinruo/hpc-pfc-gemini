"""Figures for scripts/v11_m0_check.py runs (reads results.json only; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m0 --run-dir <run dir>
    .venv/bin/python -m scripts.v11_plot_m0 --run-dir <run dir> --hebb-ref <older run dir>

Writes into <run dir>/figures/ (or --out):
    m0_capacity.png   check 3: recall vs number of bindings, RLS vs Hebbian (address -> object; jump);
                      --hebb-ref adds that run's Hebbian curve, dashed (e.g. the unnormalized W += y x^T of M0)
    m0_rls_delta.png  check 2: online RLS vs the pseudo-inverse as delta shrinks (vs ridge: rounding only)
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
SERIES_4 = SERIES + ["#1baf7a", "#eda100"]   # validated (scripts/validate_palette.js, light mode)
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
RULES = {"rls": "RLS (online pseudo-inverse)", "hebb": "Hebbian"}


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


def per_seed(results: dict, check: str, part: str, key: str, rule: str) -> tuple[np.ndarray, np.ndarray]:
    """L (n,) and values (n_seeds, n) of one rule."""
    seeds = list(results)
    rows = [[r for r in results[s][check][part] if r["rule"] == rule] for s in seeds]
    return np.array([r["L"] for r in rows[0]]), np.array([[r[key] for r in rs] for rs in rows], dtype=float)


def plot_capacity(data: dict, out: Path, n_h: int, n_s: int, ref: dict | None = None,
                  ref_label: str = "Hebbian, unnormalized (M0)"):
    res = data["results"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    panels = [("recall", "address -> object (W_sh): objects drawn with replacement"),
              ("jump", "object -> address (W_hs + scaffold): distinct objects")]
    for ax, (part, title) in zip(axes, panels):
        for color, rule in zip(SERIES, RULES):
            L, acc = per_seed(res, "capacity", part, "acc", rule)
            for row in acc:
                ax.plot(L, row, color=color, linewidth=1, alpha=0.35)
            ax.plot(L, acc.mean(axis=0), color=color, linewidth=2, marker="o", markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=RULES[rule])
            ax.annotate(RULES[rule].split(" ")[0], (L[-1], acc.mean(axis=0)[-1]), xytext=(6, 0),
                        textcoords="offset points", color=TEXT_2, fontsize=9, va="center")
        if ref is not None:
            L, acc = per_seed(ref["results"], "capacity", part, "acc", "hebb")
            ax.plot(L, acc.mean(axis=0), color=SERIES[1], linewidth=1.5, linestyle="--", alpha=0.8, label=ref_label)
        if part == "recall":
            ax.axvline(n_h, color=TEXT_2, linewidth=1, linestyle=":")
            ax.text(n_h, 0.88, f" N_h = {n_h}", color=TEXT_2, fontsize=9)
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.04)
        style(ax, "bound positions L (room side squared)", "fraction correct", title)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="lower left")
    seeds = ", ".join(str(s) for s in data["seeds"])
    fig.suptitle(f"M0 check 3: recall vs number of bindings (2D, N_s = {n_s}, V = 100; seeds {seeds}; "
                 "thin lines = seeds, markers = mean)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m0_capacity.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_rls_delta(data: dict, out: Path):
    res = data["results"]
    seeds = list(res)
    rows0 = res[seeds[0]]["rls"]["rows"]
    sides = sorted({r["side"] for r in rows0})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    for ax, (w, title) in zip(axes, [("sh", "W_sh (input h, |h|^2 ~ 220)"), ("hs", "W_hs (input E[o], unit norm)")]):
        for side, color in zip(sides, SERIES_4):
            rs = [[r for r in res[s]["rls"]["rows"] if r["side"] == side] for s in seeds]
            delta = np.array([r["delta"] for r in rs[0]])
            pinv_err = np.array([[r[f"pinv_{w}"] for r in row] for row in rs]).mean(axis=0)
            ridge_err = np.array([[r[f"ridge_{w}"] for r in row] for row in rs]).max(axis=0)
            label = f"L = {side * side}" + ("" if rs[0][0]["distinct"] else " (repeated objects)")
            ax.plot(delta, pinv_err, color=color, linewidth=2, marker="o", markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=label)
            ax.plot(delta, ridge_err, color=color, linewidth=1, linestyle="--", alpha=0.6)
        # slots 3-4 are below 3:1 contrast on the surface: the lines are too close for direct labels, so
        # both panels carry the legend and report.txt has the values as a table
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="center right")
        ax.set_xscale("log")
        ax.set_yscale("log")
        style(ax, "rls_delta", "max |W_RLS - W_ref| / max |W_ref|", title)
    fig.suptitle("M0 check 2: online RLS vs the pseudo-inverse (solid, mean over seeds)\n"
                 "and vs the one-shot ridge solution with the same delta (dashed, max over seeds)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m0_rls_delta.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--hebb-ref", default=None, help="run dir whose Hebbian capacity curve is drawn dashed")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    data = json.loads((run_dir / "results.json").read_text())
    model = json.loads((run_dir / "run_meta.json").read_text())["config"]["model"]
    out = Path(args.out) if args.out else run_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    first = data["results"][next(iter(data["results"]))]
    if "capacity" in first:
        ref = json.loads((Path(args.hebb_ref) / "results.json").read_text()) if args.hebb_ref else None
        plot_capacity(data, out, model["n_h"], model["n_s"], ref)
    if "rls" in first:
        plot_rls_delta(data, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
