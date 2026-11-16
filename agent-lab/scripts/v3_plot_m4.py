"""Figures of the v3-M4 preparation (handoff 2026-11-15_v3-m4-prep.md). Plotting only: reads run directories.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_m4 --exit1 <run of v3_m4_exit1> [--swap <runs of v3_m4_swap_r, one per seed>]
        [--out <directory>]
    .venv/bin/python -m scripts.v3_plot_m4 --ceiling <run of v3_m4_ceiling> [--out <directory>]

--ceiling writes <ceiling run>/figures/ (or --out):
    v3_m4_ceiling.png   part 2: B1, B3, B4 with the scripted controller's commands and a reader of r in the answer's
                        place, per source of P_r and way of reading: accuracy in the training and in the test region,
                        with the baselines that need no r
    v3_m4_ceiling.txt   the numbers as text (the run's report.txt)

--exit1 writes <exit1 run>/figures/ (or --out):
    v3_m4_exit1.png     part 1 in one figure: (a) the fitted r along x for a format that repeats with the shift between
                        the regions and for the control that does not; (b) per question, the accuracy of the readers
                        trained in the training region only, in the training and in the test region, for the learned
                        P_r of v3-M2, v3-M2's two fixed formats and the formats of this run; (c) with --swap: wrong
                        episodes of the six tasks per region when the format's P_r is put into a trained PFC of v3-M3
    v3_m4_exit1.txt     the numbers of (b) and (c) as text
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from hpcpfc_lab.report import table  # noqa: E402
from scripts.v3_plot_m3 import AQUA, AXIS, BLUE, INK, INK2, MUTED, ORANGE, SURFACE, VIOLET, note  # noqa: E402

TARGET_NAME = {"cells": "'cells': two cells up to 8 cells apart,\nanswer (dx, dy) in cells",
               "sites": "'sites': two landmark sites (the tasks' geometry),\nanswer (dx, dy) in sites",
               "shifts": "'shifts' (control): any two cells,\nthe displacements of 'sites'"}
SOURCE_NAME = {"learned": "learned\nP_r\n(10 seeds)", "linear": "linear\n(x, y)", "periodic": "periodic\n12 - 24",
               "x32": "x periods\n32", "x32_16": "x periods\n32, 16", "x64_32_16": "control\n64, 32, 16"}
COND_NAME = {"none": "the PFC's own r\n(learned P_r)", "zero_r (ablate)": "r = 0\n(v3-M3 ablation)",
             "shuffle_r (ablate)": "r of another episode\n(v3-M3 ablation)", "r_x32": "x periods\n32", "r_x32_16": "x periods\n32, 16",
             "r_x64_32_16": "control\n64, 32, 16"}
COND_ORDER = ("none", "zero_r (ablate)", "shuffle_r (ablate)", "r_x32", "r_x32_16", "r_x64_32_16")
REGION = {"train": ("training region", BLUE), "test_region": ("test region", ORANGE)}


def load_exit1(path) -> dict:
    d = Path(path)
    res = json.loads((d / "results.json").read_text())
    return {"dir": d, "res": res, "maps": np.load(d / "r_maps.npz"), "prm": res["exit1"], "shift": res["m4"]["shift"]}


def source_rows(run: dict, target: str) -> dict:
    """Per source name: the reader rows (training-region readers only) of a target, reference runs included."""
    out = {}
    for r in run["res"]["reference_rows"] + run["res"]["rows"]:
        if r["target"] == target and r["stage"] == "reader":
            out.setdefault(r["source"], []).append(r)
    return out


# ---- (a) r along x --------------------------------------------------------------------------------------------------

def panel_r(ax, run: dict, kind: str, y: int, title: str):
    prm = run["prm"]
    R = np.asarray(run["maps"][f"{kind}_0"], dtype=float)[:, y, :]
    periods = prm["xy_formats"][kind]["x"]
    xs = np.arange(R.shape[0])
    hues = [AQUA, VIOLET, MUTED]
    lo, hi = prm["cells_regions"]["test"]
    ax.axvspan(lo - 0.5, hi - 0.5, color=ORANGE, alpha=0.07, lw=0)
    for i, lam in enumerate(periods):
        ax.plot(xs, R[:, 2 * i], color=hues[i], lw=1.8, label=f"cos, period {lam:g}")
        ax.plot(xs, R[:, 2 * i + 1], color=hues[i], lw=1.8, ls=(0, (4, 2)), label=f"sin, period {lam:g}")
    gap, origin = prm["site_gap"], prm["site_origin"]
    for name, (c0, c1) in prm["site_regions"].items():
        sx = origin + gap * np.arange(c0, c1)
        ax.plot(sx, np.full(len(sx), -1.32), ls="none", marker="^", ms=6, color=REGION["train" if name == "train"
                                                                                          else "test_region"][1],
                clip_on=False)
    ax.set_ylim(-1.4, 1.25)
    ax.set_xlim(-0.5, R.shape[0] - 0.5)
    ax.set_xlabel("x (cells); triangles: the landmark sites of the two regions")
    ax.set_ylabel("component of r")
    ax.set_title(title)
    ax.text(lo + 0.5, 1.13, "test region", fontsize=8, color=INK2, va="center")
    ax.text(0.5, 1.13, "training region", fontsize=8, color=INK2, va="center")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=len(periods), fontsize=7.5, handlelength=2.4)


# ---- (b) carry-over -------------------------------------------------------------------------------------------------

def panel_carry(ax, run: dict, target: str, sources: list, pass_acc: float):
    rows = source_rows(run, target)
    rng = np.random.default_rng(0)
    for i, src in enumerate(sources):
        rs = rows.get(src)
        if not rs:
            ax.text(i, 0.5, "not run", ha="center", va="center", fontsize=7.5, color=MUTED)
            continue
        spread = 0.09 if len(rs) > 3 else 0.05
        for dx, key, color in ((-0.2, "acc_train", BLUE), (0.0, "acc_test", ORANGE), (0.2, "acc_test_seen", AQUA)):
            vals = [r[key] for r in rs if r.get(key) is not None]
            if key == "acc_test_seen" and (not vals or all(r["seen_share"] == 1.0 for r in rs)):
                continue
            jit = rng.uniform(-spread, spread, len(vals)) if len(vals) > 3 else np.linspace(-spread, spread, len(vals))
            ax.plot(i + dx + jit, vals, ls="none", marker="o", ms=5.5, color=color, markeredgecolor=SURFACE,
                    markeredgewidth=0.9, clip_on=False, zorder=3)
        ax.text(i, 1.085, f"{min(r['acc_test'] for r in rs):.2f}", ha="center", va="center", fontsize=8, color=INK)
    ax.axhline(pass_acc, color=AXIS, lw=1.0, zorder=1)
    ax.text(len(sources) - 0.45, pass_acc - 0.035, f"{pass_acc:g}", fontsize=7.5, color=MUTED, ha="right", va="top")
    ax.set_ylim(-0.02, 1.13)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlim(-0.55, len(sources) - 0.45)
    ax.set_xticks(range(len(sources)), [SOURCE_NAME.get(s, s) for s in sources], fontsize=7.6)
    ax.grid(axis="x", visible=False)
    ax.set_title(TARGET_NAME[target], fontsize=9)


# ---- (c) the format put into a trained PFC --------------------------------------------------------------------------

def load_swaps(paths) -> dict:
    """Totals per condition and split, summed over the runs (seeds); and per seed."""
    runs = [json.loads((Path(p) / "swap.json").read_text()) for p in paths]
    tot, per_seed = {}, {}
    for sw in runs:
        for name, res in sw["results"].items():
            for split, t in res["totals"].items():
                a = tot.setdefault(name, {}).setdefault(split, {"n": 0, "wrong": 0, "lost": 0, "gained": 0})
                for k in a:
                    a[k] += t[k]
                per_seed.setdefault(name, {}).setdefault(split, []).append(t["wrong"])
    by_rule = {name: {rule: float(np.mean([sw["results"][name]["by_rule"][rule] for sw in runs
                                          if name in sw["results"]])) for rule in runs[0]["rules"]}
               for name in tot}
    return {"tot": tot, "per_seed": per_seed, "by_rule": by_rule, "seeds": [sw["seed"] for sw in runs],
            "rules": runs[0]["rules"], "splits": runs[0]["splits"]}


def panel_swap(ax, sw: dict):
    conds = [c for c in COND_ORDER if c in sw["tot"]]
    width = 0.16
    top = max(t["wrong"] for c in conds for t in sw["tot"][c].values())
    for i, c in enumerate(conds):
        for j, split in enumerate(sw["splits"]):
            t = sw["tot"][c][split]
            xpos = i + (j - 0.5) * (width + 0.02)
            ax.bar(xpos, t["wrong"], width=width, color=REGION[split][1], zorder=3)
            ax.text(xpos, t["wrong"] + 0.012 * top, f"{t['wrong']}", ha="center", va="bottom", fontsize=8, color=INK)
    n = sw["tot"][conds[0]][sw["splits"][0]]["n"]
    ax.set_xticks(range(len(conds)), [COND_NAME.get(c, c) for c in conds], fontsize=7.8)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylim(0, top * 1.12)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"wrong episodes of {n} per region")
    ax.legend(handles=[Patch(color=REGION[s][1], label=REGION[s][0]) for s in sw["splits"]], loc="upper left",
              fontsize=8)


# ---- text -----------------------------------------------------------------------------------------------------------

def report(run: dict, sw: dict | None) -> str:
    out = [f"v3-M4 preparation, part 1: {run['dir'].name}", ""]
    stats = run["res"]["format_stats"]
    body = [[k.split("|")[0], f"{s['used']}", f"{s['fit_r2']:.4f}", f"{s['resid_train']:.4f}", f"{s['resid_test']:.4f}",
             f"{s['half_rms']:.4f}", f"{s['half_max']:.3f}", f"{s['half_sites']:.4f}"]
            for k, s in stats.items() if "used" in s]
    out += ["the fitted formats: components used of d_r; R^2 of the fit; residual over the RMS of the format in the "
            "training / test x range; r(x + shift, y) - r(x, y) over the RMS of r: RMS, largest, RMS at the sites",
            table(["format", "used", "fit R2", "resid train", "resid test", "half rms", "half max", "half sites"],
                  body), ""]
    for target in run["prm"]["targets"]:
        rows = source_rows(run, target)
        body = []
        for src, rs in rows.items():
            test = [r["acc_test"] for r in rs]
            seen = [r["acc_test_seen"] for r in rs if r.get("acc_test_seen") is not None]
            unseen = [r["acc_test_unseen"] for r in rs if r.get("acc_test_unseen") is not None]
            body.append([src, str(len(rs)), f"{min(r['acc_train'] for r in rs):.3f}", f"{min(test):.3f}",
                         f"{np.mean(test):.3f}", f"{max(test):.3f}", f"{min(seen):.3f}" if seen else "-",
                         f"{np.mean(unseen):.3f}" if unseen else "-"])
        out += [f"readers trained in the training region, target {target}: test-region accuracy (lowest, mean, "
                f"highest reader), on the seen test pairs (lowest), on the others (mean)",
                table(["source", "readers", "train min", "test min", "test mean", "test max", "seen min",
                       "unseen mean"], body), ""]
    if sw is not None:
        body = []
        for c in [c for c in COND_ORDER if c in sw["tot"]]:
            t = sw["tot"][c]
            body.append([c] + [f"{t[s]['wrong']} ({'/'.join(str(w) for w in sw['per_seed'][c][s])})"
                               for s in sw["splits"]]
                        + [f"{t[s]['lost']}/{t[s]['gained']}" for s in sw["splits"]]
                        + [f"{sw['by_rule'][c][r]:.3f}" for r in sw["rules"]])
        n = sw["tot"]["none"][sw["splits"][0]]["n"]
        out += [f"a format's P_r put into the trained PFC of v3-M3 (seeds {sw['seeds']}): wrong episodes of {n} per "
                f"region summed over the seeds (per seed); episodes lost / gained against the PFC's own r; strict "
                f"accuracy per rule (both regions, mean over seeds)",
                table(["condition"] + [f"wrong, {s}" for s in sw["splits"]] + [f"lost/gained, {s}" for s in
                                                                               sw["splits"]] + sw["rules"], body)]
    return "\n".join(out)


# ---- part 2: the no-training ceiling of B1, B3, B4 ------------------------------------------------------------------

CEIL_SOURCE = {"learned_s0": "learned P_r, seed 0", "learned_s1": "learned P_r, seed 1",
               "learned_s2": "learned P_r, seed 2", "x32": "x periods 32", "x32_16": "x periods 32, 16",
               "x64_32_16": "control: x periods 64, 32, 16"}
CEIL_PANELS = (("B1", "direct", "B1: where is X from me\n(dx, dy) in sites"),
               ("B3", "direct", "B3: is X or Y nearer\nread directly"),
               ("B3", "via_disp", "B3\nthrough the two displacements"),
               ("B4", "direct", "B4: which side of Y is X\nread directly"),
               ("B4", "via_disp", "B4\nthrough the displacement"))
BASE_NAME = {"majority": "most frequent\nanswer", "route_order": "later on the\nroute = nearer",
             "heading": "stored\nheading"}


def plot_ceiling(run_dir: Path, out: Path):
    res = json.loads((run_dir / "results.json").read_text())
    rows, base, prm = res["rows"], res["baselines"], res["ceiling"]
    sources = list(prm["sources"])
    panels = [pan for pan in CEIL_PANELS if pan[0] in base]          # a run of some of the rules
    share = res.get("space", {}).get("shortcut_share") or {}
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 5.3), sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.165 * 5 / len(panels), right=0.99, top=0.77, bottom=0.19, wspace=0.08)
    for ax, (rule, style, title) in zip(axes, panels):
        for i, src in enumerate(sources):
            mine = [r for r in rows if (r["source"], r["rule"], r["style"]) == (src, rule, style)]
            for dy, region, color in ((-0.14, "train", BLUE), (0.14, "test", ORANGE)):
                vals = [r[f"{region}|trained_L"] for r in mine]
                ax.plot(vals, np.full(len(vals), i + dy), ls="none", marker="o", ms=6.5, color=color,
                        markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=3, clip_on=False)
            if mine:
                ax.text(1.07, i + 0.14, f"{min(r['test|trained_L'] for r in mine):.2f}", fontsize=7.8, color=INK,
                        va="center", ha="left")
        b = base[rule]["test"]
        short = "route_order" if rule == "B3" else "heading" if rule == "B4" else None
        for key in ("majority", short):
            if key is None:
                continue
            ax.axvline(b[key], color=MUTED, lw=1.0, zorder=1)
            right_of_line = key != "majority" or short is None or b[key] < 0.15   # two labels point apart
            ax.text(b[key] + (0.02 if right_of_line else -0.02), -1.5, f"{BASE_NAME[key]}\n{b[key]:.2f}", fontsize=7,
                    color=INK2, ha="left" if right_of_line else "right", va="top", linespacing=1.15)
        ax.set_xlim(-0.03, 1.22)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
        ax.set_ylim(len(sources) - 0.4, -1.6)
        ax.set_yticks(range(len(sources)), [CEIL_SOURCE.get(s, s) for s in sources], fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("episodes answered right")
    axes[0].legend(handles=[Line2D([], [], ls="none", marker="o", color=BLUE, label="training region (held-out "
                                                                                    "episodes)"),
                            Line2D([], [], ls="none", marker="o", color=ORANGE, label="test region")],
                   loc="upper left", bbox_to_anchor=(-0.9, -0.2), ncol=2, fontsize=8.5, columnspacing=1.5)
    fig.suptitle(f"{', '.join(base)} without training PFC: the scripted controller's commands in the model, and a "
                 f"reader of r (MLP, trained on the training region) in the answer's place", x=0.01, ha="left",
                 fontsize=10.5 if len(panels) > 4 else 9.5, fontweight="bold", y=0.985)
    kind = (f"Shortcut questions controlled (their share: {share})." if share
            else "Questions as drawn (shortcuts not filtered).")
    sub = (f"One dot per reader ({prm['readers_per']} per source). Number at the right: the lowest test-region "
           f"accuracy. Grey lines: what needs no r, on the test region's episodes. Episodes of L "
           f"{prm['train_lengths']}. {kind}")
    fig.text(0.01, 0.925, textwrap.fill(sub, int(13.5 * fig.get_figwidth())), fontsize=8.2, color=INK2, va="top",
             linespacing=1.3)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "v3_m4_ceiling.png", dpi=150)
    plt.close(fig)
    text = (run_dir / "report.txt").read_text()
    (out / "v3_m4_ceiling.txt").write_text(text)
    print(f"figures: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exit1", default=None, help="run directory of scripts/v3_m4_exit1.py")
    ap.add_argument("--swap", nargs="*", default=[], help="run directories of scripts/v3_m4_swap_r.py, one per seed")
    ap.add_argument("--ceiling", default=None, help="run directory of scripts/v3_m4_ceiling.py")
    ap.add_argument("--out", default=None, help="default: <run>/figures")
    ap.add_argument("--y", type=int, default=18, help="the row of (a): r along x at this y")
    args = ap.parse_args()
    if not (args.exit1 or args.ceiling):
        ap.error("give --exit1 and / or --ceiling")
    if args.ceiling:
        d = Path(args.ceiling).expanduser().resolve()
        plot_ceiling(d, Path(args.out) if args.out else d / "figures")
    if not args.exit1:
        return
    run = load_exit1(args.exit1)
    sw = load_swaps(args.swap) if args.swap else None
    out = Path(args.out) if args.out else run["dir"] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    prm, shift = run["prm"], run["shift"]
    stats = run["res"]["format_stats"]

    rows = 3 if sw else 2
    fig = plt.figure(figsize=(13.2, 4.0 * rows + 0.4))
    gs = fig.add_gridspec(rows, 6, height_ratios=[1.0, 1.15, 0.85][:rows], hspace=0.9, wspace=0.9, left=0.055,
                          right=0.985, top=0.955, bottom=0.06 if sw else 0.15)
    repeat, control = "x32_16", "x64_32_16"
    ax = fig.add_subplot(gs[0, :3])
    panel_r(ax, run, repeat, args.y, f"(a) r along x at y = {args.y}: periods 32 and 16 along x")
    st = stats[f"{repeat}|0"]
    note(ax, f"Fitted from CA3's h by ridge regression (R^2 {st['fit_r2']:.4f}). r at (x + {shift}, y) differs from r "
             f"at (x, y) by {100 * st['half_rms']:.1f}% of the RMS of r (largest {100 * st['half_max']:.0f}%, at the "
             f"edges): the test region's sites read the same r as the training region's.", y=-0.44, width=112)
    ax = fig.add_subplot(gs[0, 3:])
    panel_r(ax, run, control, args.y, "control: x coded as y (periods 64, 32, 16)")
    st = stats[f"{control}|0"]
    note(ax, f"The period 64 does not repeat inside the square, so r tells the two regions apart: r at (x + {shift}, "
             f"y) differs from r at (x, y) by {100 * st['half_rms']:.0f}% of the RMS of r.", y=-0.44, width=112)

    sources = ["learned", "linear", "periodic"] + list(prm["formats"])
    for j, target in enumerate(prm["targets"]):
        ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
        panel_carry(ax, run, target, sources, prm["pass_acc"])
        if j == 0:
            ax.set_ylabel("displacements named right")
            ax.text(0.0, 1.2, "(b) readers trained in the training region only: displacements named right, per "
                              "source of P_r", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
            ax.legend(handles=[Line2D([], [], ls="none", marker="o", color=BLUE, label="in the training region"),
                               Line2D([], [], ls="none", marker="o", color=ORANGE, label="in the test region"),
                               Line2D([], [], ls="none", marker="o", color=AQUA,
                                      label=f"test region, both places at x >= {shift}")],
                      loc="upper left", bbox_to_anchor=(0.0, -0.26), ncol=3, fontsize=8, columnspacing=1.2,
                      handletextpad=0.2)
        if j == 1:
            note(ax, "One dot per reader (3 per P_r). Number on top: the lowest test-region accuracy of the source. "
                     "A source carries over when every reader is at or above 0.95 in the test region.", y=-0.36,
                 width=70)
    if sw:
        ax = fig.add_subplot(gs[2, :])
        panel_swap(ax, sw)
        ax.set_title(f"(c) the six trained tasks with exit 1's P_r replaced at test time (trained PFC of v3-M3, seeds "
                     f"{', '.join(str(s) for s in sw['seeds'])} summed; no training)")
    fig.savefig(out / "v3_m4_exit1.png", dpi=150)
    plt.close(fig)
    text = report(run, sw)
    (out / "v3_m4_exit1.txt").write_text(text + "\n")
    print(text)
    print(f"\nfigures: {out}")


if __name__ == "__main__":
    main()
