"""Figures of v3.4-M0 (scripts/v34_m0_check.py, scripts/v34_m0_carry.py). Plotting only: reads run directories.

Run from agent-lab/:
    .venv/bin/python -m scripts.v34_plot_m0 --tasks <run of v34_m0_check --part tasks> \
        --model <run of v34_m0_check --part model> --carry <runs of v34_m0_carry ...> [--out <directory>]

Writes <first run given>/figures/ (or --out):
    v34_m0_readouts.png   check C: what PFC reads on the fields layer against the slot layer, by the pointer's distance
                          from the nearest landmark: the blank signal, how far it differs, how often "blank < 0.5"
                          differs
    v34_m0_jumps.png      checks F and I: where a jump lands relative to its landmark; landmarks closer than 8 cells:
                          what is read on a landmark, whether its jump still lands on it
    v34_m0_carry.png      check E: the trained checkpoints on the fields layer without training, on the same episodes:
                          accuracy per checkpoint and per rule for the two steps against the slot layer, one row per
                          group of checkpoints (the groups of all the runs given)
    v34_m0_carry_readouts.png   check E: the same with each field_readout, for the groups that have those arms
The numbers are in each run's report.txt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colours as scripts/v3_plot_m3.py: fixed categorical slots; text always in the ink colours.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#c3c2b7"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#8a5ad6"
ARM_COLOR = {"v3.3": MUTED, "v3.4 stored": BLUE, "v3.4": ORANGE}
ARM_LABEL = {"v3.3": "slot layer (v3.3)", "v3.4 stored": "fields, exact jumps (\"stored\")",
             "v3.4": "fields, default (\"centres\")"}
CARRY_COLOR = {"slots": MUTED, "stored": BLUE, "centres": ORANGE}
GROUP_NAME = {"m3": "v3-M3 checkpoints (six route tasks)", "m4": "v3-M4 checkpoints (nine tasks)",
              "stage_c": "stage-C checkpoints (cue shown for 1 step)", "compose": "composition-grid checkpoints"}


def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=3, color=AXIS)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(ax, **kw):
    leg = ax.legend(fontsize=8, frameon=False, labelcolor=INK2, **kw)
    return leg


def _save(fig, path: Path):
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def plot_readouts(run: Path, out: Path):
    res = json.loads((run / "results.json").read_text())["results"]
    seeds = list(res)
    arms = [a for a in ("v3.4 stored", "v3.4") if a in res[seeds[0]].get("readouts", {})]
    if not arms:
        return
    labels = [r["distance"] for r in res[seeds[0]]["readouts"][arms[0]] if r["distance"] != "study"]
    x = np.arange(len(labels))

    def col(arm, key, agg=np.mean):
        return np.array([agg([res[s]["readouts"][arm][i][key] for s in seeds]) for i in range(len(labels))])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ax = axes[0]
    ax.plot(x, col(arms[0], "blank_slots"), color=MUTED, marker="o", markersize=6, linewidth=2, label="slot layer (v3.3)")
    for a in arms:
        ax.plot(x, col(a, "blank_fields"), color=ARM_COLOR[a], marker="o", markersize=6, linewidth=2,
                label=ARM_LABEL[a], linestyle="-" if a == "v3.4 stored" else "--")
    ax.axhline(0.5, color=AXIS, linewidth=1, linestyle=":")
    ax.text(0, 0.52, "READ rule: blank above 0.5", fontsize=8, color=MUTED, ha="left")
    _style(ax, "Blank signal PFC reads (mean)", "cells from the nearest landmark", "blank")
    _legend(ax, loc="upper left")
    ax = axes[1]
    w = 0.36
    for k, a in enumerate(arms):
        off = (k - (len(arms) - 1) / 2) * (w + 0.03)
        ax.bar(x + off, col(a, "d_blank_mean"), width=w, color=ARM_COLOR[a])
        ax.scatter(x + off, col(a, "d_blank_max", np.max), color=ARM_COLOR[a], marker="_", s=260, linewidths=2,
                   zorder=3)
    # colours as in the first panel; this legend only says what a bar and a tick are
    ax.bar([np.nan], [np.nan], color=MUTED, label="bar: mean over the states")
    ax.scatter([np.nan], [np.nan], color=MUTED, marker="_", s=260, linewidths=2, label="tick: largest")
    _style(ax, "Difference from the slot layer, same commands", "cells from the nearest landmark", "|blank difference|")
    _legend(ax, loc="upper left")
    ax = axes[2]
    for k, a in enumerate(arms):
        off = (k - (len(arms) - 1) / 2) * (w + 0.03)
        v = col(a, "flip_frac")
        ax.bar(x + off, v, width=w, color=ARM_COLOR[a], label=ARM_LABEL[a])
        for xi, vi in zip(x + off, v):
            if vi >= 0.005:
                ax.text(xi, vi + 0.008, f"{vi:.0%}", ha="center", fontsize=8, color=INK2)
    _style(ax, "States where \"blank < 0.5\" differs from the slot layer", "cells from the nearest landmark",
           "fraction of states")
    _legend(ax, loc="upper left")
    for ax in axes:
        ax.set_xticks(x, labels)
    n = int(sum(r["n_states"] for s in seeds for r in res[s]["readouts"][arms[0]] if r["distance"] != "study"))
    fig.suptitle(f"v3.4-M0 check C: fields layer against slot layer, six route tasks, scripted controller "
                 f"({n:,} states after the study, {len(seeds)} seeds)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out / "v34_m0_readouts.png")


def plot_jumps(run: Path, out: Path):
    res = json.loads((run / "results.json").read_text())["results"]
    arrays = np.load(run / "arrays.npz") if (run / "arrays.npz").exists() else {}
    arms = [a for a in ("v3.3", "v3.4 stored", "v3.4") if a in res]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    ax = axes[0]
    exact = []
    for a in arms:
        offs = [arrays[k] for k in getattr(arrays, "files", []) if k.startswith(f"jump_offsets/{a}/")]
        if offs:
            d = np.concatenate(offs)
            ax.scatter(d[:, 0], d[:, 1], s=64, color=ARM_COLOR[a], edgecolors=SURFACE, linewidths=1.2, zorder=3)
            m = d.mean(axis=0)
            if np.abs(d).max() < 1e-6:
                exact.append(ARM_LABEL[a])
            else:   # direct label: every jump of this arm lands on (nearly) the same point
                ax.annotate(f"{ARM_LABEL[a]}:\n{len(d)} jumps, all at ({m[0]:+.3f}, {m[1]:+.3f})", xy=m,
                            xytext=(m[0] - 0.01, m[1] + 0.035), fontsize=8, color=INK2, ha="center",
                            arrowprops={"arrowstyle": "-", "color": AXIS})
    if exact:
        ax.annotate(" and\n".join(exact) + ":\nevery jump on the landmark (below 1e-10)", xy=(0, 0),
                    xytext=(-0.005, -0.075), fontsize=8, color=INK2, ha="center",
                    arrowprops={"arrowstyle": "-", "color": AXIS})
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(0.1 * np.cos(t), 0.1 * np.sin(t), color=AXIS, linewidth=1, linestyle=":")
    ax.text(0.074, -0.085, "0.1 cell", fontsize=8, color=MUTED, ha="left")
    ax.axhline(0, color=GRID, linewidth=0.8)
    ax.axvline(0, color=GRID, linewidth=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-0.13, 0.13)
    ax.set_ylim(-0.13, 0.13)
    _style(ax, "F: where a jump lands, relative to its landmark", "x offset (cells)", "y offset (cells)")
    ax.grid(False)
    seeds = list(res[arms[0]])
    gaps = [r["gap"] for r in res[arms[0]][seeds[0]]["density"]["rows"]] if "density" in res[arms[0]][seeds[0]] else []
    for ax, key, title, ylabel in ((axes[1], "read_cos_mean", "I: what is read on a landmark", "cosine with its own item"),
                                   (axes[2], "jump_within_half_cell", "I: jumps that land within 0.5 cell of the landmark",
                                    "fraction of jumps")):
        for a in arms:
            v = [np.mean([next(r[key] for r in res[a][s]["density"]["rows"] if r["gap"] == g) for s in seeds])
                 for g in gaps]
            ax.plot(range(len(gaps)), v, color=ARM_COLOR[a], marker="o", markersize=6, linewidth=2, label=ARM_LABEL[a],
                    linestyle="--" if a == "v3.4" else "-")
        ax.set_xticks(range(len(gaps)), [str(g) for g in gaps])
        ax.set_ylim(-0.05, 1.08)
        _style(ax, title, "cells between neighbouring landmarks", ylabel)
        _legend(ax, loc="lower left" if key == "read_cos_mean" else "center right")
    fig.suptitle(f"v3.4-M0 checks F and I: jumps, and landmarks closer than the 8 cells of the tasks ({len(seeds)} "
                 "seeds)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out / "v34_m0_jumps.png")


def _kind(arm: str) -> str:
    return "slots" if arm == "slots" else ("stored" if "stored" in arm else "centres")


MAIN_ARMS = ("slots", "fields stored", "fields")
MAIN_LABEL = {"slots": "slot layer (the checkpoints' own)", "fields stored": "fields, exact jumps (\"stored\")",
              "fields": "fields, default (\"centres\")"}
# Check E's readout arms: (label on the axis, colour in the per-rule panel or None if not drawn there).
READOUT_ARMS = {"slots": ("slot layer (the checkpoints' own)", MUTED),
                "fields stored": ("logistic, \"stored\"", BLUE),
                "fields": ("logistic, \"centres\" (v3.4 default)", None),
                "fields stored divisive": ("divisive, \"stored\"", AQUA),
                "fields divisive": ("divisive, \"centres\"", None),
                "fields stored raw": ("raw, \"stored\"", VIOLET),
                "fields raw": ("raw, \"centres\"", None),
                "fields stored divisive-plain": ("divisive without (1 + c), \"stored\"", None)}


def _load_carry(runs: list[Path]) -> dict:
    """The groups of one or more runs of scripts/v34_m0_carry.py: {group: {checkpoint: {arm: result}}}."""
    merged = {}
    for run in runs:
        for g, v in json.loads((run / "results.json").read_text()).items():
            if v:
                merged.setdefault(g, {}).update(v)
    return merged


def _common_arms(group: dict) -> list[str]:
    runs = list(group)
    return [a for a in group[runs[0]] if all(a in group[r] for r in runs)]


def _overall_panel(ax, group: dict, arms: list[str], labels: list[str], colors: list[str], name: str, floor: float):
    runs = list(group)
    y = np.arange(len(arms))[::-1]
    for yi, a, c in zip(y, arms, colors):
        accs = [group[r][a]["summary"]["all"]["acc"] for r in runs]
        ax.scatter(accs, [yi] * len(accs), s=42, facecolors=SURFACE, edgecolors=c, linewidths=1.6, zorder=3)
        ax.scatter([np.mean(accs)], [yi], s=90, color=c, marker="|", linewidths=3, zorder=4)
        ax.text(1.02, yi, f"{np.mean(accs):.3f}", va="center", fontsize=8, color=INK2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(y, labels)
    lo = min(group[r][a]["summary"]["all"]["acc"] for r in runs for a in arms)
    ax.set_xlim(min(floor, lo - 0.01), 1.0)
    ax.set_ylim(-0.6, len(arms) - 0.4)
    n_ep = group[runs[0]][arms[0]]["summary"]["all"]["n"]
    _style(ax, f"{name}: all {n_ep:,} episodes per checkpoint\n(circles: checkpoints, bar: mean)",
           "strict episode accuracy")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)


def _rule_panel(ax, group: dict, arms: list[str], labels: list[str], colors: list[str], title: str, floor: float):
    runs = list(group)
    rules = [r["rule"] for r in group[runs[0]][arms[0]]["summary"]["rule"]]
    x = np.arange(len(rules))
    width = 0.66 / max(len(arms), 3)
    lo = 1.0
    for k, (a, lab, c) in enumerate(zip(arms, labels, colors)):
        off = (k - (len(arms) - 1) / 2) * width
        per = np.array([[next(v["acc"] for v in group[r][a]["summary"]["rule"] if v["rule"] == rule)
                         for rule in rules] for r in runs])
        lo = min(lo, float(per.min()))
        for row in per:
            ax.scatter(x + off, row, s=30, facecolors=SURFACE, edgecolors=c, linewidths=1.4, zorder=3)
        ax.scatter(x + off, per.mean(axis=0), s=110, color=c, marker="_", linewidths=3, zorder=4, label=lab)
    ax.set_xticks(x, rules)
    if len(rules) > 9:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylim(min(floor, lo - 0.02), 1.005 if floor > 0.5 else 1.03)
    _style(ax, title, "", "strict episode accuracy")


def plot_carry(runs: list[Path], out: Path):
    """Check E, the two steps with the default readout, for every group of checkpoints in `runs`."""
    results = _load_carry(runs)
    groups = [g for g in GROUP_NAME if g in results] + [g for g in results if g not in GROUP_NAME]
    fig, axes = plt.subplots(len(groups), 2, figsize=(13.5, 3.5 * len(groups)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.0, 1.35]})
    for gi, g in enumerate(groups):
        arms = [a for a in MAIN_ARMS if a in _common_arms(results[g])]
        colors = [CARRY_COLOR[_kind(a)] for a in arms]
        name = GROUP_NAME.get(g, g)
        _overall_panel(axes[gi, 0], results[g], arms, arms, colors, name, 0.92)
        _rule_panel(axes[gi, 1], results[g], arms, [MAIN_LABEL[a] for a in arms], colors,
                    f"{name}: per rule\n(circles: checkpoints, bar: mean)", 0.9)
        if gi == 0:
            _legend(axes[gi, 1], loc="lower left")
    fig.suptitle("v3.4-M0 check E: checkpoints trained on the slot layer, run on the fields layer without training "
                 "(same episodes, same PFC noise)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    _save(fig, out / "v34_m0_carry.png")


def plot_carry_readouts(runs: list[Path], out: Path):
    """Check E, the three field_readout values (and the divisive form without its (1 + c)), for the groups that have
    those arms."""
    results = _load_carry(runs)
    groups = [g for g in results if any(a not in MAIN_ARMS for a in _common_arms(results[g]))]
    if not groups:
        return
    groups = [g for g in GROUP_NAME if g in groups] + [g for g in groups if g not in GROUP_NAME]
    fig, axes = plt.subplots(len(groups), 2, figsize=(13.5, 4.3 * len(groups)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.0, 1.25]})
    for gi, g in enumerate(groups):
        arms = [a for a in _common_arms(results[g]) if a in READOUT_ARMS]
        name = GROUP_NAME.get(g, g)
        _overall_panel(axes[gi, 0], results[g], arms, [READOUT_ARMS[a][0] for a in arms],
                       [CARRY_COLOR[_kind(a)] for a in arms], name, 0.2)
        drawn = [a for a in arms if READOUT_ARMS[a][1] is not None]
        _rule_panel(axes[gi, 1], results[g], drawn, [READOUT_ARMS[a][0] for a in drawn],
                    [READOUT_ARMS[a][1] for a in drawn],
                    f"{name}: per rule, exact jumps\n(circles: checkpoints, bar: mean)", 0.0)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, labelcolor=INK2, ncols=len(handles), loc="upper right",
               bbox_to_anchor=(0.995, 0.955))
    fig.suptitle("v3.4-M0 check E: the same checkpoints with each way of reading the fields layer (field_readout), "
                 "without training", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out / "v34_m0_carry_readouts.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--carry", nargs="+", default=None, help="one or more runs of scripts/v34_m0_carry.py")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    carry = [Path(p).expanduser().resolve() for p in (args.carry or [])]
    given = [Path(p).expanduser().resolve() for p in (args.tasks, args.model) if p] + carry
    if not given:
        ap.error("give at least one of --tasks, --model, --carry")
    out = Path(args.out).expanduser().resolve() if args.out else given[0] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if args.tasks:
        plot_readouts(Path(args.tasks).expanduser().resolve(), out)
    if args.model:
        plot_jumps(Path(args.model).expanduser().resolve(), out)
    if carry:
        plot_carry(carry, out)
        plot_carry_readouts(carry, out)


if __name__ == "__main__":
    main()
