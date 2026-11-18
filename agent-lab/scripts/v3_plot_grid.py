"""Figures of the field grid (not committed; written next to the runs).

    --check <run>   the ceiling check (scripts/v3_grid_check.py): the 4 x 3 grid with each cell's name, the existing
                    rule it is, the splits that hold it out, the lowest ceiling accuracy over every (L, delay, region,
                    seed) and the lowest lenient accuracy of the recovery check

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_grid --check ~/Dev/runs/hpc_pfc/lab/<stamp>_v3_grid_check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from hpcpfc_lab.tasks.route_grid import CELLS, DISTANCES, EXISTING, ROWS, SPLITS  # noqa: E402

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SURFACE = "#fcfcfb"
SPLIT_COLOR = {"main": "#2a78d6", "split2": "#eb6834", "split3": "#1baf7a"}     # categorical slots 1-3
ALIAS = {cell: rule for rule, cell in EXISTING.items()}
ROW_LABEL = {("BEGIN", "fwd"): "BEGIN, forward", ("END", "bwd"): "END, backward", ("X", "fwd"): "X, forward",
             ("X", "bwd"): "X, backward"}
COL_LABEL = {"1": "1 landmark\n(answer where it stops)", "k": "k landmarks\n(answer where it stops)",
             "all": "to the end\n(report every one)"}


def plot_check(run: Path) -> Path:
    res = json.loads((run / "results.json").read_text())
    results = res["results"]
    low, low_rec, n_ep = {}, {}, {}
    for seed_res in results.values():
        for r in seed_res.get("ceiling", {}).get("rows", []):
            low[r["cell"]] = min(low.get(r["cell"], 1.0), r["acc"])
            n_ep[r["cell"]] = n_ep.get(r["cell"], 0) + r["n"]
        for r in seed_res.get("recovery", {}).get("rows", []):
            low_rec[r["cell"]] = min(low_rec.get(r["cell"], 1.0), r["lenient_acc"])
    fig, ax = plt.subplots(figsize=(10.5, 7.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    W, H = 3.0, 1.5
    for c in CELLS:
        x, y = c.col * W, (len(ROWS) - 1 - c.row) * H
        held = [s for s in ("main", "split2", "split3") if c.name in SPLITS[s]]
        edge = SPLIT_COLOR[held[0]] if held else GRID
        ax.add_patch(FancyBboxPatch((x + 0.06, y + 0.06), W - 0.12, H - 0.12, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="white", ec=edge, lw=2.0 if held else 1.0))
        title = c.name + (f"  = {ALIAS[c.name]}" if c.name in ALIAS else "")
        ax.text(x + 0.2, y + H - 0.32, title, fontsize=10.5, color=INK, fontweight="bold", va="center")
        ax.text(x + 0.2, y + H - 0.62, "held out in " + ", ".join(held) if held else "trained in every split",
                fontsize=8.5, color=SPLIT_COLOR[held[0]] if held else MUTED, va="center")
        ax.text(x + 0.2, y + 0.5, f"ceiling {low.get(c.name, float('nan')):.3f}  ({n_ep.get(c.name, 0)} episodes)",
                fontsize=8.5, color=INK2, va="center")
        ax.text(x + 0.2, y + 0.26, f"recovery, lenient {low_rec.get(c.name, float('nan')):.3f}", fontsize=8.5,
                color=INK2, va="center")
    for i, rc in enumerate(ROWS):
        ax.text(-0.1, (len(ROWS) - 1 - i) * H + H / 2, ROW_LABEL[rc], ha="right", va="center", fontsize=10, color=INK)
    for j, d in enumerate(DISTANCES):
        ax.text(j * W + W / 2, len(ROWS) * H + 0.05, COL_LABEL[d], ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xlim(-1.5, 3 * W + 0.05)
    ax.set_ylim(-0.35, len(ROWS) * H + 0.6)
    ax.axis("off")
    ax.text(-1.5, -0.25, "ceiling: lowest episode accuracy of the scripted controller over L 2-12, delays 0/5/20, both "
            "halves and the model seeds;\nrecovery: one random wrong command, lowest over L 2/5/8 and seeds",
            fontsize=7.5, color=MUTED, va="center")
    fig.suptitle("Field grid: 12 cells, the scripted controller through the full step()", fontsize=12, color=INK,
                 x=0.02, ha="left")
    out = run / "figures"
    out.mkdir(exist_ok=True)
    path = out / "grid_ceiling.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=Path, default=None)
    args = ap.parse_args()
    if args.check:
        print(plot_check(args.check.expanduser()))


if __name__ == "__main__":
    main()
