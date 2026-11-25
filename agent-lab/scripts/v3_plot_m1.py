"""Figures of the v3-M1 checks (scripts/v3_m1_check.py). Plotting only: reads a run directory.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_m1 --run <run directory of v3_m1_check>

Writes <run>/figures/:
    v3_m1_examples.png   one recorded episode per rule: the route, and what the pointer did in the query
    v3_m1_accuracy.png   episode accuracy per rule and L: the scripted controller (expected: every episode right), the
                         two HPC-alone drivers and PFC alone; the scripted controller by region, item set and delay;
                         pass / fail of every criterion
    v3_m1_steps.png      query steps of the scripted controller per rule and L against the worst case that sets the
                         query length
    v3_m1_routes.png     statistics of the routes and the questions
    v3_m1_recovery.png   after one wrong command: accuracy as scored and with repeated reports dropped; extra steps
Values are means over seeds unless a panel says otherwise.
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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from hpcpfc_lab.model.mec import JUMP  # noqa: E402
from hpcpfc_lab.tasks.route import DIRECTIONS, REPLAY_RULES, RULES, RouteParams  # noqa: E402
from hpcpfc_lab.tasks.route_oracle import HPC_ALONE_VARIANTS  # noqa: E402
from hpcpfc_lab.tasks.v3_m1_check import V3M1Params  # noqa: E402

# Colours (as scripts/v3_plot_m0.py): fixed categorical slots, a one-hue ramp for magnitudes and ordered series,
# status colours with a text label for pass / fail. Text is always in the ink colours, never in a series colour.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
ORDINAL = ["#86b6ef", "#3987e5", "#1c5cab"]
GOOD, BAD, NEUTRAL = "#0ca30c", "#d03b3b", "#c9c8c2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

RULE_TITLE = {"A1": "A1  say the route forward", "A5": "A5  say it backward", "A2": "A2  the item after X",
              "A3": "A3  the k-th object", "B0": "B0  what is here", "B2": "B2  first item towards d"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2.0, "lines.markersize": 6.5, "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 1.2,
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 150,
})


class Run:
    def __init__(self, run_dir: Path):
        raw = json.loads((run_dir / "results.json").read_text())
        cfg = json.loads((run_dir / "run_meta.json").read_text())["config"]
        self.dir = run_dir
        self.seeds = [str(s) for s in raw["seeds"]]
        self.res = raw["results"]
        self.verdicts = raw["verdicts"]
        self.rp = RouteParams.from_dict(cfg.get("route", {}))
        self.prm = V3M1Params.from_dict(cfg.get("v3_m1", {}))

    def has(self, check: str) -> bool:
        return all(check in self.res[s] for s in self.seeds)

    def pooled(self, check: str, keys: tuple, value: str, how=np.mean, where=None) -> dict:
        """key -> (n_seeds,) array: `how` of `value` over each seed's rows grouped by `keys` (rows passing `where`)."""
        out = defaultdict(list)
        for s in self.seeds:
            acc = defaultdict(list)
            for r in self.res[s][check]["rows"]:
                if (where is None or where(r)) and r.get(value) is not None:
                    acc[tuple(r[k] for k in keys)].append(r[value])
            for k, v in acc.items():
                out[k].append(how(v))
        return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def fmt(v: float) -> str:
    """Accuracies in a cell: 0 and 1 exactly, else two or three decimals."""
    if v == 0:
        return "0"
    if v == 1:
        return "1.00"
    if v > 0.995:
        return f"{v:.3f}"
    if v < 0.005:
        return "<.01"
    return f"{v:.2f}".lstrip("0")


def heat(ax, M: np.ndarray, rows: list[str], cols: list[str], row_labels: bool = True, fontsize: float = 8):
    """An annotated grid of values in [0, 1] (one hue, more is darker); cells are separated by the surface."""
    M = np.asarray(M, dtype=float)
    ax.imshow(np.ma.masked_invalid(M), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows if row_labels else [""] * len(rows))
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=fontsize,
                        color="#ffffff" if M[i, j] > 0.55 else INK)


def under(ax, handles, labels):
    """The legend of a panel under its x label (lines cross the whole panel, so no corner is free)."""
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(-0.02, -0.17), borderaxespad=0.0)


def end_label(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8, color=INK2,
                annotation_clip=False, bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.8}, zorder=6)


def end_labels(ax, x, ys, gap: float, fmt_value="{:.2f}"):
    """Value labels at the right end of several lines; labels closer than `gap` (data units) are pushed apart."""
    order = np.argsort(ys)
    at = np.array(ys, dtype=float)[order]
    for i in range(1, len(at)):
        at[i] = max(at[i], at[i - 1] + gap)
    for j, i in enumerate(order):
        end_label(ax, x, at[j], fmt_value.format(ys[i]))


# ---- examples -------------------------------------------------------------------------------------------------------

def slot_name(slot: int, L: int) -> str:
    return "B" if slot == 0 else ("E" if slot == L + 1 else str(slot))


def draw_example(ax, rule: str, e: dict, rp: RouteParams):
    L = e["L"]
    route = np.asarray(e["route"], dtype=float)
    pos = np.asarray(e["pos"], dtype=float)
    cmd = np.asarray(e["cmd"])
    pred = np.asarray(e["pred"])
    real = np.asarray(e["real_move"])
    lo, hi = e["cols"]
    sx = rp.site_origin + rp.site_gap * np.arange(lo, hi)
    sy = rp.site_origin + rp.site_gap * np.arange(rp.n_sites)
    gx, gy = np.meshgrid(sx, sy)
    ax.scatter(gx.ravel(), gy.ravel(), s=10, facecolor=SURFACE, edgecolor=AXIS, linewidth=0.8, zorder=1)
    ax.plot(route[:, 0], route[:, 1], color=NEUTRAL, linewidth=6, solid_capstyle="round", solid_joinstyle="round",
            zorder=2)
    ax.scatter(route[:, 0], route[:, 1], s=26, color=INK2, edgecolor=SURFACE, linewidth=1.0, zorder=4)
    for s, p in enumerate(route):
        ax.annotate(slot_name(s, L), p, xytext=(5, 5), textcoords="offset points", fontsize=7.5, color=INK2, zorder=7)
    if rule == "B0":                                          # the carried walk of the delay
        walk = np.asarray(e["walk"], dtype=float)
        ax.plot(walk[:, 0] + 0.9, walk[:, 1] + 0.9, color=INK2, linewidth=1.3, zorder=5)
        ax.add_patch(FancyArrowPatch(walk[-2] + 0.9, walk[-1] + 0.9, arrowstyle="-|>", mutation_scale=9, color=INK2,
                                     linewidth=1.3, zorder=5, shrinkA=0, shrinkB=0))
    # the pointer in the query: walked cells, jumps, and where an answer that counts was given
    t0 = e["t_act"]
    for t in range(t0, e["T"]):
        a, b = pos[t - 1], pos[t]
        if cmd[t] == JUMP and not real[t]:
            if np.abs(b - a).sum() > 0:
                ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, color=ORANGE, linewidth=1.2,
                                             connectionstyle="arc3,rad=0.28", zorder=6, shrinkA=0, shrinkB=1))
        elif np.abs(b - a).sum() > 0:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=BLUE, linewidth=2, solid_capstyle="round", zorder=5)
    if rule in REPLAY_RULES:
        steps = [t + 1 for t in range(t0, e["T"] - 1) if cmd[t] == JUMP]
    else:
        steps = [e["answer_step"]] if e["answer_step"] >= 0 else []
    said = np.array([pos[t - 1] for t in steps if pred[t] >= 0])
    if len(said):
        ax.scatter(said[:, 0], said[:, 1], s=64, color=AQUA, edgecolor=SURFACE, linewidth=1.5, zorder=8)
    name = lambda s: slot_name(s, L)
    if rule == "A1":
        sub = f"answers: B, 1 ... {L}, E"
    elif rule == "A5":
        sub = f"answers: E, {L} ... 1, B"
    elif rule == "A2":
        sub = f"X = {name(e['x_slot'])}; answer: {name(e['x_slot'] + 1)}"
    elif rule == "A3":
        sub = f"k = {e['k']}; answer: {name(e['k'])}"
    elif rule == "B0":
        sub = "answer: " + (name(e["answer_slot"]) if e["answer_slot"] >= 0 else "nothing")
    else:
        sub = f"X = {name(e['x_slot'])}, d = {DIRECTIONS[e['d']]}; answer: {name(e['answer_slot'])}"
    n_q = (e["t_act"] + e["done_q"] + 1) - e["t_query"]
    ax.text(0, 1.075, RULE_TITLE[rule], transform=ax.transAxes, va="bottom", ha="left", fontsize=9, fontweight="bold")
    ax.text(0, 1.008, f"{sub}\n{n_q} query step{'s' if n_q != 1 else ''}, answer {'right' if e['correct'] else 'WRONG'}",
            transform=ax.transAxes, va="bottom", ha="left", fontsize=7.5, color=INK2)
    ax.set_xlim(sx[0] - 4, sx[-1] + 5)
    ax.set_ylim(sy[0] - 4, sy[-1] + 4)
    ax.set_aspect("equal")
    ax.set_xticks(sx)
    ax.set_yticks(sy)
    ax.tick_params(labelsize=7, length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_examples(run: Run, out: Path):
    ex = run.res[run.seeds[0]]["examples"]
    fig, axes = plt.subplots(1, len(RULES), figsize=(14.6, 6.0), sharey=True)
    for ax, rule in zip(axes, RULES):
        draw_example(ax, rule, ex[rule], run.rp)
    axes[0].set_ylabel("y (cells)")
    for ax in axes:
        ax.set_xlabel("x (cells)")
    handles = [Line2D([], [], color=NEUTRAL, linewidth=6, solid_capstyle="round", label="route of the study (B = BEGIN, "
                      "1 ... L objects, E = END); small circles: the other sites"),
               Line2D([], [], color=BLUE, linewidth=2, label="pointer walks, one cell per step (PFC's move commands)"),
               Line2D([], [], color=ORANGE, linewidth=1.2, marker=">", markersize=5, markeredgewidth=0,
                      label="jump to a cued item"),
               Line2D([], [], color=AQUA, linewidth=0, marker="o", markersize=8, label="an answer that counts is given "
                      "about this landmark"),
               Line2D([], [], color=INK2, linewidth=1.3, label="B0: carried in the delay")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=2.2)
    L = ex[RULES[0]]["L"]
    fig.suptitle(f"v3-M1: one episode per rule (seed {run.seeds[0]}, L = {L}, training region), the scripted controller "
                 "through the complete step()", x=0.012, ha="left", fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.045, right=0.995, top=0.845, bottom=0.175, wspace=0.08)
    fig.savefig(out / "v3_m1_examples.png")
    plt.close(fig)


# ---- accuracy -------------------------------------------------------------------------------------------------------

def fig_accuracy(run: Run, out: Path):
    rp = run.rp
    Ls = list(rp.lengths)
    drivers = [("scripted controller", "ceiling", None)]
    if run.has("hpc_alone"):
        drivers += [("HPC alone: no command", "hpc_alone", "here"),
                    ("HPC alone: BEGIN, then +x", "hpc_alone", "begin_plus_x")]
    if run.has("pfc_alone"):
        drivers.append(("PFC alone: lesion + scripted", "pfc_alone", None))
    fig = plt.figure(figsize=(14.6, 7.4))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.0, 1.3], hspace=0.5, wspace=0.5, left=0.135, right=0.99, top=0.845,
                          bottom=0.085)
    for ki, rule in enumerate(RULES):
        ax = fig.add_subplot(gs[0, 2 * ki:2 * ki + 2])
        M = np.full((len(drivers), len(Ls)), np.nan)
        for di, (_, check, variant) in enumerate(drivers):
            where = (lambda r: r["rule"] == rule) if variant is None else (
                lambda r, v=variant: r["rule"] == rule and r["variant"] == v)
            per = run.pooled(check, ("L",), "episode_acc", where=where)
            for li, L in enumerate(Ls):
                if (L,) in per:
                    M[di, li] = per[(L,)].mean()
        heat(ax, M, [d[0] for d in drivers], [str(L) for L in Ls], row_labels=ki == 0, fontsize=7.5)
        ax.set_title(RULE_TITLE[rule], fontsize=9)
        ax.set_xlabel("L (objects on the route)", fontsize=8)

    # the scripted controller by split: the lowest condition, over seeds and everything else
    ax = fig.add_subplot(gs[1, 0:5])
    regions, item_sets = list(rp.regions), list(rp.item_sets)
    cols, M = [], []
    C = lambda rule, cond: min(r["episode_acc"] for s in run.seeds for r in run.res[s]["ceiling"]["rows"]
                               if r["rule"] == rule and cond(r))
    splits = ([(f"region\n{n}", lambda r, n=n: r["region"] == n) for n in regions]
              + [(f"objects\n{n}" + (" (new\nembeddings)" if n in rp.resample_sets else " (fixed\nembedding)"),
                  lambda r, n=n: r["items"] == n) for n in item_sets]
              + [(f"L\n{'<= ' + str(Ls[-2]) if len(Ls) > 1 else Ls[0]}", lambda r: r["L"] < Ls[-1] or len(Ls) == 1),
                 (f"L\n{Ls[-1]}", lambda r: r["L"] == Ls[-1])])
    for name, cond in splits:
        cols.append(name)
        M.append([C(rule, cond) for rule in RULES])
    heat(ax, np.array(M).T, list(RULES), cols)
    ax.tick_params(axis="x", labelsize=7.5)
    n_ep = sum(r["n"] for r in run.res[run.seeds[0]]["ceiling"]["rows"])
    n_cond = len(run.res[run.seeds[0]]["ceiling"]["rows"])
    ax.set_title("Scripted controller by split: the lowest condition", fontsize=9)
    ax.text(0, -0.3, f"{n_cond} conditions and {n_ep} episodes per seed, {len(run.seeds)} seeds; each cell is the "
            "minimum over the seeds and\nall conditions of that split (every delay included).", transform=ax.transAxes,
            fontsize=7.5, color=INK2, va="top")

    # pass / fail of every criterion
    ax = fig.add_subplot(gs[1, 6:12])
    keys = list(run.verdicts[run.seeds[0]])
    ax.set_xlim(0, 1)
    ax.set_ylim(len(keys) - 0.5, -0.9)
    ax.axis("off")
    x0, dx = 0.80, 0.07
    for j, s in enumerate(run.seeds):
        ax.text(x0 + dx * j, -0.75, f"seed {s}", ha="center", va="center", fontsize=7.5, color=INK2)
    for i, k in enumerate(keys):
        ax.text(0.0, i, k, va="center", fontsize=7.8, color=INK)
        for j, s in enumerate(run.seeds):
            ok = run.verdicts[s][k]
            ax.scatter(x0 + dx * j - 0.02, i, s=30, marker="o" if ok else "X", color=GOOD if ok else BAD,
                       edgecolor=SURFACE, linewidth=1.0, zorder=3)
            ax.text(x0 + dx * j - 0.008, i, "pass" if ok else "FAIL", va="center", fontsize=7.5,
                    color=INK2 if ok else INK, fontweight="normal" if ok else "bold")
    n_pass = sum(all(run.verdicts[s][k] for s in run.seeds) for k in keys)
    ax.set_title(f"Criteria: {n_pass} of {len(keys)} pass on all {len(run.seeds)} seeds", fontsize=9)

    low = min(r["episode_acc"] for s in run.seeds for r in run.res[s]["ceiling"]["rows"])
    fig.suptitle("v3-M1: episode accuracy without training. Scripted controller: expected 1.000 in every condition, "
                 f"measured minimum {low:.3f}", x=0.012, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.012, 0.945, "Top: mean over conditions and seeds per (rule, L); L = 12 is the length test (the spec "
             "trains on L <= 8). HPC alone = a fixed driver that ignores the rule (by construction it can only do B0; "
             "for A2 and B2 its answer END is right by chance).\nPFC alone here = the scripted controller on the "
             "lesioned model; it keeps nothing of the study itself, so this is near 0 by construction. What a PFC "
             "that remembers the study can do needs training (v3-M3).", fontsize=8, color=INK2, va="top")
    fig.savefig(out / "v3_m1_accuracy.png")
    plt.close(fig)


# ---- steps ----------------------------------------------------------------------------------------------------------

def fig_steps(run: Run, out: Path):
    rp = run.rp
    Ls = np.array(rp.lengths)
    fig, axes = plt.subplots(1, len(RULES), figsize=(14.6, 3.7))
    for ax, rule in zip(axes, RULES):
        where = lambda r: r["rule"] == rule
        mean = run.pooled("ceiling", ("L",), "steps_mean", where=where)
        top = run.pooled("ceiling", ("L",), "steps_max", how=max, where=where)
        worst = run.pooled("ceiling", ("L",), "oracle_steps", how=max, where=where)
        hop = run.pooled("ceiling", ("L",), "hop_mean", where=where)
        y_mean = np.array([mean[(L,)].mean() for L in Ls])
        y_top = np.array([top[(L,)].max() for L in Ls])
        y_worst = np.array([worst[(L,)].max() for L in Ls])
        ax.plot(Ls, y_worst, color=NEUTRAL, linewidth=2, zorder=2)
        ax.plot(Ls, y_mean, color=BLUE, marker="o", zorder=4)
        ax.scatter(Ls, y_top, s=30, color=ORANGE, marker="D", edgecolor=SURFACE, linewidth=1.0, zorder=5)
        ax.set_title(RULE_TITLE[rule], fontsize=9)
        ax.set_xticks(Ls)
        ax.set_xlabel("L (objects on the route)", fontsize=8)
        ax.set_ylim(0, max(y_worst.max() * 1.18, 4))
        close = y_worst[-1] - y_mean[-1] < 0.12 * y_worst[-1]
        end_label(ax, Ls[-1], y_worst[-1], f"{y_worst[-1]:.0f}", dy=7 if close else 0)
        if round(y_mean[-1]) != round(y_worst[-1]):
            end_label(ax, Ls[-1], y_mean[-1], f"{y_mean[-1]:.0f}", dy=-7 if close else 0)
        if hop:
            h = np.mean([v.mean() for v in hop.values()])
            ax.text(0.04, 0.93, f"{h:.1f} steps per landmark" if rule != "B2" else f"{h:.1f} steps per walk",
                    transform=ax.transAxes, fontsize=7.5, color=INK2, va="top")
        ax.margins(x=0.08)
    axes[0].set_ylabel("steps from the first command\nto the last answer")
    handles = [Line2D([], [], color=BLUE, marker="o", label="mean"),
               Line2D([], [], color=ORANGE, marker="D", linewidth=0, markersize=5.5, label="longest episode"),
               Line2D([], [], color=NEUTRAL, linewidth=2, label=f"worst case of the controller (the query lasts "
                      f"this + {rp.query_slack} steps)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=2.2)
    fig.suptitle("v3-M1: query steps of the scripted controller (every panel has its own scale)", x=0.012, ha="left",
                 fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.065, right=0.975, top=0.82, bottom=0.25, wspace=0.34)
    fig.savefig(out / "v3_m1_steps.png")
    plt.close(fig)


# ---- routes ---------------------------------------------------------------------------------------------------------

def fig_routes(run: Run, out: Path):
    rp = run.rp
    Ls = np.array(rp.lengths)
    line = lambda value: np.array([run.pooled("routes", ("L",), value)[(L,)].mean() for L in Ls])
    fig, axes = plt.subplots(1, 4, figsize=(14.6, 4.6))

    ax = axes[0]
    for ref in (0.63, 0.50):
        ax.axhline(ref, color=MUTED, linewidth=1.0, zorder=1)
    for value, color, marker, name in (("turn_frac", ORANGE, "s", "landmarks where the route turns"),
                                       ("x_segment_frac", BLUE, "o", "segments along x")):
        y = line(value)
        ax.plot(Ls, y, color=color, marker=marker, label=name, zorder=3)
        end_label(ax, Ls[-1], y[-1], f"{y[-1]:.2f}")
    ax.set_title("Routes use both axes", fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=MUTED, linewidth=1.0))
    labels.append("task spec (whole field): 0.63, 0.50")
    under(ax, handles, labels)

    ax = axes[1]
    y = line("near_not_adjacent_frac")
    ax.plot(Ls, y, color=BLUE, marker="o", zorder=3)
    end_label(ax, Ls[-1], y[-1], f"{y[-1]:.2f}")
    ax.set_title("Routes that come back next to themselves", fontsize=9)
    ax.text(0.0, -0.215, "two landmarks on neighbouring sites that are not\nneighbours on the route (counted, not "
            "filtered)", transform=ax.transAxes, fontsize=8, color=INK, va="top")

    ax = axes[2]
    ends = []
    for i, seg in enumerate(rp.b0_segments):
        per = defaultdict(list)
        for s in run.seeds:
            for r in run.res[s]["routes"]["rows"]:
                per[r["L"]].append(r["b0_occupied"][str(seg)])
        y = np.array([np.mean(per[L]) for L in Ls])
        ax.plot(Ls, y, color=ORDINAL[i % 3], marker="o", label=f"carried over {seg} site{'s' if seg > 1 else ''}",
                zorder=3)
        ends.append(y[-1])
    end_labels(ax, Ls[-1], ends, gap=0.055)
    ax.set_title("B0: the stop site holds a landmark", fontsize=9)
    under(ax, *ax.get_legend_handles_labels())

    ax = axes[3]
    in_batch = run.pooled("ceiling", ("L",), "far_frac", where=lambda r: r["rule"] == "B2") if run.has("ceiling") else {}
    series = [("b2_routes_with_far", AQUA, "^", "routes that have such a question"),
              (None, BLUE, "o", "questions in the batches (half are drawn so)"),
              ("b2_far_frac_uniform", ORANGE, "s", "questions drawn uniformly")]
    ends = []
    for value, color, marker, name in series:
        if value is None:
            if not in_batch:
                continue
            y = np.array([in_batch[(L,)].mean() for L in Ls])
        else:
            y = line(value)
        ax.plot(Ls, y, color=color, marker=marker, label=name, zorder=3)
        ends.append(y[-1])
    end_labels(ax, Ls[-1], ends, gap=0.055)
    ax.set_title("B2: answers not next to X on the route", fontsize=9)
    under(ax, *ax.get_legend_handles_labels())

    for ax in axes:
        ax.set_ylim(0, 1.05)
        ax.set_xticks(Ls)
        ax.set_xlabel("L (objects on the route)", fontsize=8)
        ax.margins(x=0.08)
    axes[0].set_ylabel("fraction")
    fig.suptitle(f"v3-M1: the generated routes and questions ({run.prm.n_route_stats} routes per (L, region) and seed; "
                 "both regions pooled)", x=0.012, ha="left", fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.97, top=0.86, bottom=0.3, wspace=0.3)
    fig.savefig(out / "v3_m1_routes.png")
    plt.close(fig)


# ---- recovery -------------------------------------------------------------------------------------------------------

def fig_recovery(run: Run, out: Path):
    rows0 = run.res[run.seeds[0]]["recovery"]["rows"]
    rules = list(dict.fromkeys(r["rule"] for r in rows0))
    Ls = list(dict.fromkeys(r["L"] for r in rows0))
    get = lambda value, how=np.mean: run.pooled("recovery", ("rule", "L"), value, how=how)
    strict, lenient = get("strict_acc"), get("lenient_acc")
    fig = plt.figure(figsize=(14.6, 3.8))
    gs = fig.add_gridspec(1, len(rules) + 3, wspace=0.35, left=0.125, right=0.985, top=0.73, bottom=0.25)
    for ki, rule in enumerate(rules):
        ax = fig.add_subplot(gs[0, ki])
        M = np.array([[strict[(rule, L)].mean() for L in Ls], [lenient[(rule, L)].mean() for L in Ls]])
        heat(ax, M, ["as scored (task spec)", "repeated reports dropped"], [str(L) for L in Ls], row_labels=ki == 0)
        ax.set_title(rule + ("  (replay)" if rule in REPLAY_RULES else ""), fontsize=9)
        ax.set_xlabel("L", fontsize=8)
    ax = fig.add_subplot(gs[0, len(rules) + 1:])
    mean, top = get("extra_mean"), get("extra_max", how=max)
    for i, rule in enumerate(rules):
        m = np.mean([mean[(rule, L)].mean() for L in Ls])
        t = max(top[(rule, L)].max() for L in Ls)
        ax.plot([0, t], [i, i], color=NEUTRAL, linewidth=2, solid_capstyle="round", zorder=2)
        ax.scatter([m], [i], s=52, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=4)
        ax.scatter([t], [i], s=34, color=ORANGE, marker="D", edgecolor=SURFACE, linewidth=1.2, zorder=4)
        ax.annotate(f"{m:.1f}", (m, i), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.5, color=INK2)
        ax.annotate(f"{t:.0f}", (t, i), xytext=(7, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(rules)), rules)
    ax.set_ylim(len(rules) - 0.5, -0.7)
    ax.set_xlim(left=0)
    ax.margins(x=0.12)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("extra query steps after one wrong command", fontsize=8)
    ax.set_title("Cost of the recovery", fontsize=9)
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", linewidth=0, markersize=7, label="mean"),
                       Line2D([], [], color=ORANGE, marker="D", linewidth=0, markersize=5.5, label="largest")],
              loc="upper left", ncol=2, bbox_to_anchor=(-0.02, -0.26), borderaxespad=0.0)
    fig.suptitle("v3-M1: one random wrong command (a move, or a jump to a random landmark) before the last answer; the "
                 "controller goes on from what it reads", x=0.012, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.012, 0.865, "Episode accuracy. A replay episode with a jump back repeats a report, which the task "
             "spec's scoring counts as wrong; with the repeats dropped the order is right. B0 has no command before its "
             "answer.", fontsize=8, color=INK2, va="top")
    fig.savefig(out / "v3_m1_recovery.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory of scripts.v3_m1_check")
    args = ap.parse_args()
    run_dir = Path(args.run).expanduser()
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    run = Run(run_dir)
    figs = [("examples", fig_examples), ("ceiling", fig_accuracy), ("ceiling", fig_steps), ("routes", fig_routes),
            ("recovery", fig_recovery)]
    for check, fn in figs:
        if run.has(check):
            fn(run, out)
    print(f"figures in {out}: {sorted(p.name for p in out.glob('*.png'))}")


if __name__ == "__main__":
    main()
