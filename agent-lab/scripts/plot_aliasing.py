"""Figure for scripts/aliasing_check.py runs (reads summary.json and outputs_seed*.npz; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_aliasing --run-dirs <1D run dir> <2D run dir>

Writes <first run dir>/figures/aliasing.png (or --out):
    (a) outcome of a clean cue of a shared item, by d, with the independent-modules reference
    (b) chimera fraction vs A-B distance
    (c) A vs B: the position with the larger place-state norm wins
    (d) chimera fraction vs the place-state norm difference
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-3; text, grid and surface tokens.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TEXT, TEXT_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a9a8a2", "#e4e3df", "#fcfcfb"
OUTCOME_COLORS = {"A": BLUE, "B": AQUA, "chimera": ORANGE, "other": MUTED}


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def load(run_dir: Path) -> dict:
    data = json.loads((run_dir / "summary.json").read_text())
    hpc = data["config"]["hpc"]
    data["label"] = f"{hpc['dim']}D"
    data["npz"] = [np.load(run_dir / f"outputs_seed{s}.npz") for s in data["seeds"]]
    return data


def by_d(run: dict, key: str) -> dict[int, float]:
    seeds = list(run["per_seed"].values())
    return {r["d"]: float(np.mean([s["by_d"][i][key] for s in seeds]))
            for i, r in enumerate(seeds[0]["by_d"]) if r["n_pairs"]}


def panel_outcomes(ax, runs):
    width = 0.36
    ds = sorted(by_d(runs[0], "frac_A"))
    for k, run in enumerate(runs):
        x = np.arange(len(ds)) + (k - (len(runs) - 1) / 2) * (width + 0.04)
        bottom = np.zeros(len(ds))
        for o, color in OUTCOME_COLORS.items():
            vals = np.array([by_d(run, f"frac_{o}")[d] for d in ds])
            ax.bar(x, vals, width, bottom=bottom, color=color, edgecolor=SURFACE, linewidth=1,
                   label=o if k == 0 else None)
            bottom += vals
        for xi in x:
            ax.text(xi, 1.02, run["label"], ha="center", va="bottom", color=TEXT_2, fontsize=8)
    ref = [1 - 2.0 ** (1 - d) for d in ds]
    for i, r in enumerate(ref):
        ax.hlines(1 - r, i - 0.42, i + 0.42, color=TEXT, linewidth=1.2, linestyle="--",
                  label="A + B if each module picked\nA or B independently (p = 1/2)" if i == 0 else None)
    ax.set_xticks(range(len(ds)), [f"d = {d}" for d in ds])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("fraction of aliased pairs", color=TEXT_2)
    ax.set_xlabel("modules in which A and B differ", color=TEXT_2)
    ax.set_title("(a) where the cue of a shared item lands", color=TEXT, fontsize=10, loc="left")
    style(ax)
    ax.grid(False, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8,
              labelcolor=TEXT_2)


def panel_distance(ax, runs):
    for run, ls in zip(runs, ("-", "--")):
        seeds = list(run["per_seed"].values())
        for i, row in enumerate(seeds[0]["by_d"]):
            if row["d"] == 1 or not row["n_pairs"]:
                continue
            # Bins differ between 1D and 2D: put both on the bin centre / largest distance in the env.
            max_dist = row["by_distance"][-1]["hi"] - 1
            idx = [j for j, b in enumerate(row["by_distance"]) if b["n_pairs"]]
            x = [(row["by_distance"][j]["lo"] + row["by_distance"][j]["hi"] - 1) / 2 / max_dist for j in idx]
            y = [np.mean([s["by_d"][i]["by_distance"][j]["frac_chimera"] for s in seeds]) for j in idx]
            color = ORANGE if row["d"] == 3 else BLUE
            ax.plot(x, y, color=color, linestyle=ls, linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, label=f"{run['label']}, d = {row['d']}")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("A-B distance (bin centre) / largest distance in the environment", color=TEXT_2)
    ax.set_ylabel("chimera fraction", color=TEXT_2)
    ax.set_title("(b) distance between A and B does not matter", color=TEXT, fontsize=10, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="lower right", handlelength=3)


def panel_norm(ax, run):
    diff_a, diff_b = [], []
    for z in run["npz"]:
        for d in (1, 2, 3):
            if f"d{d}/outcome_iter1" not in z.files:
                continue
            out = z[f"d{d}/outcome_iter1"]
            diff = z[f"d{d}/norm_a"] - z[f"d{d}/norm_b"]
            diff_a.append(diff[out == 0])
            diff_b.append(diff[out == 1])
    diff_a, diff_b = np.concatenate(diff_a), np.concatenate(diff_b)
    lim = np.percentile(np.abs(np.concatenate([diff_a, diff_b])), 99)
    bins = np.linspace(-lim, lim, 41)
    ax.hist(diff_a, bins=bins, color=BLUE, alpha=0.85, label=f"recall went to A (n = {len(diff_a)})")
    ax.hist(diff_b, bins=bins, color=AQUA, alpha=0.85, label=f"recall went to B (n = {len(diff_b)})")
    ax.axvline(0, color=TEXT_2, linewidth=1, linestyle=":")
    ax.set_xlabel("|p_A| - |p_B|", color=TEXT_2)
    ax.set_ylabel("aliased pairs", color=TEXT_2)
    ax.set_title(f"(c) {run['label']}: the larger place state wins", color=TEXT, fontsize=10, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper left")


def panel_norm_groups(ax, runs):
    for run, ls in zip(runs, ("-", "--")):
        seeds = list(run["per_seed"].values())
        for i, row in enumerate(seeds[0]["by_d"]):
            if row["d"] == 1 or not row["by_norm_diff"]:
                continue
            y = [np.mean([s["by_d"][i]["by_norm_diff"][j]["frac_chimera"] for s in seeds])
                 for j in range(len(row["by_norm_diff"]))]
            x = np.arange(1, len(y) + 1)
            color = ORANGE if row["d"] == 3 else BLUE
            ax.plot(x, y, color=color, linestyle=ls, linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, label=f"{run['label']}, d = {row['d']}")
            if run is runs[0]:
                ref = row["independent_chimera_ref"]
                ax.axhline(ref, color=color, linewidth=1, linestyle=":")
                ax.text(len(y) + 0.1, ref, f"independent\nd = {row['d']}", color=TEXT_2, fontsize=7.5,
                        va="center")
    ax.set_ylim(0, 1)
    ax.set_xlim(0.7, len(y) + 1.0)
    ax.set_xticks(x)
    ax.set_xlabel("equal-count group of | |p_A| - |p_B| |  (1 = most similar norms)", color=TEXT_2)
    ax.set_ylabel("chimera fraction", color=TEXT_2)
    ax.set_title("(d) similar norms -> almost always a chimera", color=TEXT, fontsize=10, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="lower left", handlelength=3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <first run dir>/figures")
    args = ap.parse_args()
    runs = [load(d) for d in args.run_dirs]
    out = args.out or args.run_dirs[0] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), facecolor=SURFACE)
    panel_outcomes(axes[0, 0], runs)
    panel_distance(axes[0, 1], runs)
    panel_norm(axes[1, 0], runs[0])
    panel_norm_groups(axes[1, 1], runs)
    hpc = runs[0]["config"]["hpc"]
    fig.suptitle(f"Aliasing: one item bound at two positions A, B (Np = {hpc['n_place']}, Ns = {hpc['n_sensory']}, "
                 f"L / Np ~ 0.5; seeds {runs[0]['seeds']})", color=TEXT_2, fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "aliasing.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {out / 'aliasing.png'}")


if __name__ == "__main__":
    main()
