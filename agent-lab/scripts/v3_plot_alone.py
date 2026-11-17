"""Figures of the control "PFC alone" of v3-M3 (scripts/v3_alone_check.py, v3_alone_overfit.py, v3_alone_train.py)
against the main network's final evaluations (scripts/v3_m3_reeval.py). Plotting only: reads run directories.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_alone --check <run of v3_alone_check> --overfit <runs of v3_alone_overfit ...> \
        --out <directory>
    .venv/bin/python -m scripts.v3_plot_alone --main <the main network's reeval runs, one per seed> \
        --alone <runs of v3_alone_train with configs/v3/alone_train.json: every width and seed> \
        [--main-long <the main network's reeval runs on the longer routes> \
         --alone-long <runs of v3_alone_train with configs/v3/alone_long.json>] --out <directory>

Writes into --out:
    v3_alone_checks.png       the checks without training: the true list through the pipeline, the readouts and the
                              pointer under the lesion, the main network's PFC under the lesion, the overfit
    v3_alone_by_length.png    strict episode accuracy against L, a panel per rule, the training region above the test
                              region: the main network and PFC alone at each GRU width (mean over seeds, a dot per seed)
    v3_alone_long.png         (--main-long, --alone-long) the same for the group trained up to L = 20
    v3_alone_positions.png    replay rules: the fraction of episodes that got each position of the list right
    v3_alone_curves.png       periodic evaluations: accuracy on the training split against the optimizer step
    v3_alone_report.txt       the numbers of the figures as text, and what is reported apart (B0 with an item / empty,
                              B2 far, A3 with k beyond the trained range, the paired comparison episode by episode)
    v3_alone_errors.png       (--errors <run of scripts/v3_alone_errors.py>) the answers by kind against L: right,
                              another object of the route, BEGIN / END, an object that is not on the route, nothing
    v3_alone_objects.png      (--errors) the fraction right among the answers that are an object of the route
    v3_alone_a3_said.png      (--errors) A3: what is said for each k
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
from matplotlib.lines import Line2D  # noqa: E402

from hpcpfc_lab.report import table  # noqa: E402
from hpcpfc_lab.tasks.route import REPLAY_RULES, RULES  # noqa: E402
from hpcpfc_lab.tasks.route_ablate import paired  # noqa: E402
from hpcpfc_lab.tasks.route_alone_errors import KIND_NAME, a3_said, answers_by_due, pooled_kinds  # noqa: E402
from scripts.v3_plot_m3 import (AQUA, BLUE, GRID, INK, INK2, MUTED, NEUTRAL, ORANGE, RULE_NAME, SEED_STYLE,  # noqa: E402
                                SURFACE, VIOLET, load_run, note, pooled, running_mean)

# Series: fixed colours and markers (validated as a categorical set on the figures' surface); text stays in ink.
MAIN = ("main", "main network (GRU 128, reads HPC)", ORANGE, "o")
WIDTH_STYLE = {128: (BLUE, "s"), 256: (AQUA, "^"), 512: (VIOLET, "D")}
REGIONS = (("train", "training region"), ("test_region", "test region"))
BEHIND = 0.05       # "falls behind": mean accuracy more than this below the main network's (a descriptive mark)
# Kinds of answers (scripts/v3_alone_errors.py), bottom to top of a bar: right answers recede, the wrong ones carry
# the hues (validated in this order on the figures' surface; the numbers are in errors_report.txt).
KIND_STYLE = (("right", NEUTRAL), ("route_object", BLUE), ("marker", AQUA), ("off_route", ORANGE), ("nothing", VIOLET))
ERROR_RULES = ("A1", "A5", "A2", "A3", "B2")          # B0 is given away by the lesion


def width_of(run: dict) -> int:
    return int(run["meta"]["config"].get("model", {}).get("n_z", 128))


def trained_lengths(run: dict) -> list:
    return [int(L) for L in run["meta"]["config"]["train"]["lengths"]]


def by_seed(runs: list, num="correct", den="n") -> dict:
    """(split, rule, L) -> [accuracy per run]."""
    out = defaultdict(list)
    for r in runs:
        for k, a in pooled(r["final"]["rows"], num, den).items():
            out[k].append(a)
    return out


def series_of(main: list, alone: list) -> list:
    """[(key, label, colour, marker, runs)]: the main network, then PFC alone by width."""
    out = [(*MAIN, main)] if main else []
    for w in sorted({width_of(r) for r in alone}):
        col, mk = WIDTH_STYLE.get(w, (INK2, "x"))
        out.append((w, f"PFC alone, GRU {w}", col, mk, [r for r in alone if width_of(r) == w]))
    return out


# ---- accuracy against L ---------------------------------------------------------------------------------------------

def plot_by_length(series: list, trained: list, out: Path, name: str, title: str, extra: list | None = None):
    """series: series_of(). extra: further series [(label, colour, marker, runs)] drawn dashed (context)."""
    lengths = sorted({k[2] for _, _, _, _, runs in series for k in by_seed(runs)})
    xpos = {L: i for i, L in enumerate(lengths)}
    fig, axes = plt.subplots(len(REGIONS), len(RULES), figsize=(17.5, 6.6), sharex=True, sharey=True)
    for i, (split, region) in enumerate(REGIONS):
        for j, rule in enumerate(RULES):
            ax = axes[i, j]
            untrained = [L for L in lengths if L not in trained]
            if untrained:
                ax.axvspan(xpos[untrained[0]] - 0.5, len(lengths) - 0.5, color=GRID, alpha=0.6, linewidth=0)
            for label, col, mk, runs in extra or []:
                acc = by_seed(runs)
                xs = [L for L in lengths if (split, rule, L) in acc]
                ax.plot([xpos[L] for L in xs], [np.mean(acc[(split, rule, L)]) for L in xs], color=col, marker=mk,
                        linestyle="--", linewidth=1.2, markersize=4)
            for _, label, col, mk, runs in series:
                acc = by_seed(runs)
                xs = [L for L in lengths if (split, rule, L) in acc]
                for L in xs:
                    ax.plot([xpos[L]] * len(acc[(split, rule, L)]), acc[(split, rule, L)], linestyle="none",
                            marker=mk, markersize=3, color=col, alpha=0.35, markeredgewidth=0)
                ax.plot([xpos[L] for L in xs], [np.mean(acc[(split, rule, L)]) for L in xs], color=col, marker=mk)
            ax.set_ylim(-0.03, 1.04)
            ax.set_xticks(range(len(lengths)), [str(L) for L in lengths])
            if i == 0:
                ax.set_title(RULE_NAME[rule] + ("  (given away)" if rule == "B0" else ""))
            if i == len(REGIONS) - 1:
                ax.set_xlabel("route length L")
            if j == 0:
                ax.set_ylabel(f"{region}\nepisodes with every answer right")
            if untrained and i == 0 and j == 0:
                ax.text(len(lengths) - 0.55, 0.03, "L not trained", ha="right", va="bottom", fontsize=7.5, color=INK2)
    handles = [Line2D([], [], color=col, marker=mk, label=label) for _, label, col, mk, _ in series]
    handles += [Line2D([], [], color=col, marker=mk, linestyle="--", linewidth=1.2, label=label)
                for label, col, mk, _ in extra or []]
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), bbox_to_anchor=(0.995, 0.955))
    fig.suptitle(title, x=0.008, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.008, 0.925, "lines: mean over seeds; small marks: the seeds. Fresh object embeddings in every episode; "
             "the two networks are evaluated on the same episodes.", fontsize=8.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---- replay rules: position in the list -----------------------------------------------------------------------------

def plot_positions(series: list, out: Path, lengths=(4, 8, 12), split: str = "train"):
    lengths = [L for L in lengths if any(r["L"] == L for _, _, _, _, runs in series for x in runs
                                         for r in x["final"]["rows"] if "pos_right" in r)]
    if not lengths:
        return
    fig, axes = plt.subplots(len(REPLAY_RULES), len(lengths), figsize=(4.6 * len(lengths), 5.6), sharey=True,
                             squeeze=False)
    for i, rule in enumerate(REPLAY_RULES):
        for j, L in enumerate(lengths):
            ax = axes[i, j]
            for _, label, col, mk, runs in series:
                right, n = np.zeros(L + 2), 0
                for x in runs:
                    for r in x["final"]["rows"]:
                        if (r["split"], r["rule"], r["L"]) == (split, rule, L) and "pos_right" in r:
                            right += np.asarray(r["pos_right"])
                            n += r["n"]
                if n:
                    ax.plot(range(L + 2), right / n, color=col, marker=mk, label=label)
            ax.set_ylim(-0.03, 1.04)
            ax.set_xticks(range(L + 2), ["B"] + [str(p) for p in range(1, L + 1)] + ["E"]
                          if rule == "A1" else ["E"] + [str(p) for p in range(L, 0, -1)] + ["B"])
            ax.set_title(f"{RULE_NAME[rule]}, L = {L}")
            if j == 0:
                ax.set_ylabel("episodes with this answer right")
    fig.supxlabel("item said, in the order said (B = BEGIN, E = END, numbers = place on the route)", fontsize=9,
                  color=INK2)
    axes[0, 0].legend(loc="center left")
    fig.suptitle("PFC alone, replay rules: which answers of the list are right (training region, seeds pooled)",
                 x=0.008, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "v3_alone_positions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---- learning curves ------------------------------------------------------------------------------------------------

def eval_curve(run: dict, rule: str, lengths: list, split: str = "train") -> tuple[list, list]:
    xs, ys = [], []
    for ev in run["evals"] or []:
        acc = pooled(ev["rows"])
        vals = [acc[(split, rule, L)] for L in lengths if (split, rule, L) in acc]
        if vals:
            xs.append(ev["step"])
            ys.append(float(np.mean(vals)))
    return xs, ys


def plot_curves(series: list, out: Path, name: str = "v3_alone_curves.png"):
    series = [s for s in series if s[0] != "main"]
    if not series:
        return
    fig, axes = plt.subplots(2, len(RULES), figsize=(17.5, 6.2), sharex=True, sharey=True)
    anneal = series[0][4][0]["meta"]["config"].get("alone", {}).get("steps")
    for j, rule in enumerate(RULES):
        for _, label, col, mk, runs in series:
            for k, run in enumerate(runs):
                tl = trained_lengths(run)
                for i, lengths in enumerate((tl, [max(tl)])):
                    xs, ys = eval_curve(run, rule, lengths)
                    axes[i, j].plot(xs, ys, color=col, linestyle=SEED_STYLE[k % 3], linewidth=1.2)
        for i in range(2):
            ax = axes[i, j]
            if anneal:
                ax.axvline(anneal, color=MUTED, linewidth=0.9, linestyle=":")
            ax.set_ylim(-0.03, 1.04)
            if i == 0:
                ax.set_title(RULE_NAME[rule])
            else:
                ax.set_xlabel("optimizer step")
        axes[0, 0].set_ylabel("mean over the trained L")
        axes[1, 0].set_ylabel("the longest trained L")
    handles = [Line2D([], [], color=col, label=label) for _, label, col, _, _ in series]
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), bbox_to_anchor=(0.995, 0.955))
    fig.suptitle("PFC alone: accuracy on the training split during training (periodic evaluations)", x=0.008,
                 ha="left", fontsize=12, fontweight="bold")
    fig.text(0.008, 0.925, "one line style per seed; dotted vertical line: the learning rate drops to a tenth",
             fontsize=8.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---- report ---------------------------------------------------------------------------------------------------------

def cell(vals) -> str:
    if not vals:
        return "-"
    return f"{np.mean(vals):.3f}" if len(vals) == 1 else f"{np.mean(vals):.3f} ({np.min(vals):.2f}-{np.max(vals):.2f})"


def report_lines(series: list, trained: list, title: str) -> list:
    lengths = sorted({k[2] for _, _, _, _, runs in series for k in by_seed(runs)})
    acc = {key: by_seed(runs) for key, _, _, _, runs in series}
    out = [f"=== {title}", f"trained L: {trained}; evaluated L: {lengths}; seeds per series: "
           + ", ".join(f"{label}: {sorted(r['seed'] for r in runs)}" for _, label, _, _, runs in series),
           "cells: mean over seeds (lowest - highest seed) of the strict episode accuracy", ""]
    for split, region in REGIONS:
        for rule in RULES:
            out.append(f"{region}, {RULE_NAME[rule]}" + ("  (given away by this lesion)" if rule == "B0" else ""))
            out.append(table(["series"] + [f"L{L}" for L in lengths],
                             [[label] + [cell(acc[key].get((split, rule, L))) for L in lengths]
                              for key, label, _, _, _ in series]))
            out.append("")
    if "main" in acc:
        out.append(f"the shortest L at which PFC alone is more than {BEHIND} below the main network (means over "
                   "seeds; '-': nowhere among the evaluated L):")
        rows = []
        for split, region in REGIONS:
            for key, label, _, _, _ in series:
                if key == "main":
                    continue
                first = []
                for rule in RULES:
                    hit = [L for L in lengths if (split, rule, L) in acc[key] and (split, rule, L) in acc["main"]
                           and np.mean(acc[key][(split, rule, L)]) < np.mean(acc["main"][(split, rule, L)]) - BEHIND]
                    first.append(str(hit[0]) if hit else "-")
                rows.append([region, label] + first)
        out += [table(["region", "series"] + list(RULES), rows), ""]
    extras = [("replay rules: accuracy per single answer", "answers_right", "answers", REPLAY_RULES, "train"),
              ("B0: the stop site holds an item", "correct_item", "n_item", ("B0",), "train"),
              ("B0: the stop site is empty", "correct_none", "n_none", ("B0",), "train"),
              ("B2: the answer is not X's neighbour on the route", "correct_far", "n_far", ("B2",), "train"),
              ("A3 with k beyond the trained range (k > 6)", "correct", "n", ("A3",), "k_extrap")]
    for name, num, den, rules, split in extras:
        rows = []
        for key, label, _, _, runs in series:
            a = by_seed(runs, num, den)
            for rule in rules:
                if any((split, rule, L) in a for L in lengths):
                    rows.append([label, rule] + [cell(a.get((split, rule, L))) for L in lengths])
        if rows:
            out += [f"{name} (split {split}):", table(["series", "rule"] + [f"L{L}" for L in lengths], rows), ""]
    main = next((runs for key, _, _, _, runs in series if key == "main"), None)
    if main:
        out.append("the same episodes, one by one (training region; seeds pooled): episodes the main network gets "
                   "right and PFC alone wrong / the other way round, of n")
        by = {r["seed"]: r for r in main}
        for key, label, _, _, runs in series:
            if key == "main":
                continue
            tot = defaultdict(lambda: [0, 0, 0])
            try:
                for r in runs:
                    if r["seed"] not in by:
                        continue
                    for p in paired(r["final"]["rows"], by[r["seed"]]["final"]["rows"]):
                        if p["split"] == "train":
                            t = tot[(p["rule"], p["L"])]
                            t[0], t[1], t[2] = t[0] + p["lost"], t[1] + p["gained"], t[2] + p["n"]
            except ValueError as e:
                out.append(f"  {label}: not the same episodes ({e})")
                continue
            out.append(label)
            out.append(table(["rule"] + [f"L{L}" for L in lengths],
                             [[rule] + ["/".join(str(v) for v in tot[(rule, L)]) if (rule, L) in tot else "-"
                                        for L in lengths] for rule in RULES]))
            out.append("")
    return out


# ---- the checks without training ------------------------------------------------------------------------------------

def plot_checks(check_dir: Path | None, overfit_dirs: list, out: Path):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    ax_r, ax_l, ax_m, ax_o = axes
    if check_dir is not None:
        res = json.loads((Path(check_dir) / "results.json").read_text())
        seeds = [str(s) for s in res["seeds"]]
        R = [res["results"][s] for s in seeds]
        x = np.arange(len(RULES))
        if "reads" in R[0]:
            frac = lambda v, rule: np.mean([r["reads"]["per_rule"][v][rule][0] / max(r["reads"]["per_rule"][v][rule][1], 1)
                                            for r in R])
            for k, (v, label, col) in enumerate((("true_list", "given the true list", BLUE),
                                                 ("one_step_late", "the same, one step late", NEUTRAL))):
                ax_r.bar(x + (k - 0.5) * 0.38, [frac(v, rule) for rule in RULES], 0.36, color=col, label=label)
            ax_r.set_xticks(x, RULES)
            ax_r.set_ylim(0, 1.25)
            ax_r.set_yticks(np.arange(0, 1.01, 0.2))
            ax_r.legend(loc="upper left", ncol=2)
            ax_r.set_title("a stand-in that knows the list")
            ax_r.set_ylabel("episodes right")
            b0 = [r["reads"]["b0_from_read"] for r in R]
            note(ax_r, f"Expected: 1 and 0. Measured: {np.mean([r['reads']['acc'] for r in R]):.3f} on "
                 f"{sum(r['reads']['n'] for r in R)} episodes; one step late: "
                 f"{sum(r['reads']['late_right'] for r in R)} right. B0 answered from the last readout before the "
                 f"query: {np.mean(b0):.3f}.", y=-0.14, width=62)
        if "lesion" in R[0]:
            names = ["x_rec", "r", "n", "blank", "v_in", "v_out"]
            for k, (m, label, col) in enumerate((("lesioned", "with the lesion", BLUE),
                                                 ("intact", "without it (control)", NEUTRAL))):
                ax_l.bar(np.arange(len(names)) + (k - 0.5) * 0.38,
                         [np.mean([r["lesion"][m]["max_in_query"][n] for r in R]) for n in names], 0.36, color=col,
                         label=label)
            ax_l.set_xticks(range(len(names)), ["x_rec", "r", "n", "a_0", "v_in", "v_out"])
            ax_l.legend(loc="upper right")
            ax_l.set_title("what PFC reads on query steps")
            ax_l.set_ylabel("largest |value|")
            moved = lambda m: np.mean([r["lesion"][m]["moved_frac"] for r in R])
            note(ax_l, f"Expected: exactly 0 with the lesion. The pointer moved on {moved('lesioned'):.2f} of the "
                 f"commanded steps with the lesion, {moved('intact'):.2f} without (random commands). X read after "
                 f"the show step: {sum(r['lesion']['lesioned']['x_read'] for r in R)} of "
                 f"{sum(r['lesion']['lesioned']['x_shown'] for r in R)} episodes.", y=-0.14, width=62)
        if "main" in R[0]:
            for k, (m, label, col) in enumerate((("intact", "intact", ORANGE),
                                                 ("lesioned_own", "lesion, its own scoring", BLUE),
                                                 ("lesioned_alone", "lesion, PFC alone's scoring", AQUA))):
                ax_m.bar(x + (k - 1) * 0.27, [np.mean([r["main"][m][rule] for r in R]) for rule in RULES], 0.25,
                         color=col, label=label)
            ax_m.set_xticks(x, RULES)
            ax_m.set_ylim(0, 1.5)
            ax_m.set_yticks(np.arange(0, 1.01, 0.2))
            ax_m.legend(loc="upper left", ncol=1)
            ax_m.set_title("the main network's trained PFC")
            ax_m.set_ylabel("episodes right")
            note(ax_m, "Expected under the lesion: about 0 except B0. With 32 CA1 cells instead of 16: "
                 f"{sum(r['main']['episodes_differ'] for r in R)} of {sum(r['main']['n'] for r in R)} episodes "
                 "change their outcome.", y=-0.14, width=62)
    for k, d in enumerate(overfit_dirs):
        r = json.loads((Path(d) / "results.json").read_text())
        acc = running_mean(r["history"]["episode_acc"], 20)
        ax_o.plot(np.arange(len(acc)) + 20, acc, color=INK, linestyle=SEED_STYLE[k % 3],
                  label=f"seed {r['seed']}: all right from step {r['first_all_right']}")
    ax_o.set_title("overfit of one fixed batch (24 episodes, L = 3)")
    ax_o.set_xlabel("optimizer step (running mean over 20)")
    ax_o.set_ylabel("episodes right")
    ax_o.set_ylim(0, 1.05)
    if overfit_dirs:
        ax_o.legend(loc="lower right")
    fig.suptitle("PFC alone: checks without training", x=0.008, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out / "v3_alone_checks.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---- what the wrong answers are -------------------------------------------------------------------------------------

def plot_object_answers(runs: list, out: Path):
    """v3_alone_objects.png: the fraction right among the answers that are an object of the route (BEGIN / END, which
    need no memory of the route, left out), against L, a panel per rule, a line per series."""
    tab = answers_by_due(runs, "object")
    series = list(dict.fromkeys((r["series"], r["n_z"], max(r["trained_lengths"]) > 8) for r in runs))
    lengths = sorted({k[2] for k in tab})
    xpos = {L: i for i, L in enumerate(lengths)}
    fig, axes = plt.subplots(1, len(ERROR_RULES), figsize=(3.1 * len(ERROR_RULES) + 1.2, 3.9), sharey=True)
    handles = []
    for j, rule in enumerate(ERROR_RULES):
        ax = axes[j]
        for s, n_z, longer in series:
            col, mk = (INK2, "x") if longer else WIDTH_STYLE.get(n_z, (INK2, "x"))
            xs = [L for L in lengths if tab.get((s, rule, L))]
            for L in xs:
                ax.plot([xpos[L]] * len(tab[(s, rule, L)]), tab[(s, rule, L)], linestyle="none", marker=mk,
                        markersize=3, color=col, alpha=0.35, markeredgewidth=0)
            line, = ax.plot([xpos[L] for L in xs], [np.mean(tab[(s, rule, L)]) for L in xs], color=col, marker=mk,
                            linestyle="--" if longer else "-", linewidth=1.2 if longer else 1.6,
                            label=f"PFC alone, {s}")
            if j == 0:
                handles.append(line)
        ax.set_ylim(-0.03, 1.04)
        ax.set_xticks(range(len(lengths)), [str(L) for L in lengths])
        ax.set_title(RULE_NAME[rule])
        ax.set_xlabel("route length L")
        if j == 0:
            ax.set_ylabel("answers that are an object:\nfraction right")
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), bbox_to_anchor=(0.995, 1.0))
    fig.suptitle("PFC alone: the answers that are an object of the route (training region)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.01, 0.875, "BEGIN and END left out: they have the same embedding in every episode, so saying them "
             "needs no memory of the objects. Lines: mean over seeds; small marks: the seeds.", color=INK2,
             fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(out / "v3_alone_objects.png", dpi=150)
    plt.close(fig)


def plot_errors(errors_dir: Path, out: Path, a3_lengths=(2, 4, 8)):
    """v3_alone_errors.png: the answers by kind against L, a row per series, a panel per rule.
    v3_alone_a3_said.png: A3, the fraction of each k's answers that name each object of the route."""
    runs = json.loads((errors_dir / "errors.json").read_text())["runs"]
    kinds = pooled_kinds(runs)
    series = list(dict.fromkeys(r["series"] for r in runs))
    fig, axes = plt.subplots(len(series), len(ERROR_RULES), figsize=(3.1 * len(ERROR_RULES) + 1.2,
                                                                     2.1 * len(series) + 1.5),
                             sharey=True, squeeze=False)
    for i, s in enumerate(series):
        for j, rule in enumerate(ERROR_RULES):
            ax = axes[i, j]
            Ls = sorted(L for (ss, rr, L) in kinds if ss == s and rr == rule)
            total = np.array([max(sum(kinds[(s, rule, L)].values()), 1) for L in Ls])
            bottom = np.zeros(len(Ls))
            for kind, col in KIND_STYLE:
                frac = np.array([kinds[(s, rule, L)][kind] for L in Ls]) / total
                ax.bar(range(len(Ls)), frac, bottom=bottom, color=col, width=0.72, edgecolor=SURFACE, linewidth=1.0)
                bottom += frac
            ax.set_xticks(range(len(Ls)), [str(L) for L in Ls])
            ax.set_ylim(0, 1)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(RULE_NAME[rule] + (": the objects" if rule in REPLAY_RULES else ""))
            if i == len(series) - 1:
                ax.set_xlabel("route length L")
            if j == 0:
                ax.set_ylabel(f"{s}\nfraction of the answers")
    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for _, col in KIND_STYLE]
    fig.legend(handles, [KIND_NAME[k] for k, _ in KIND_STYLE], loc="upper right", ncol=len(KIND_STYLE),
               bbox_to_anchor=(0.995, 0.93))
    fig.suptitle("PFC alone: what it says, right or wrong (training region, seeds pooled)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.01, 0.925, "every answer placed on the episode's own route; 100 objects have an embedding in every "
             "episode, the route holds L of them", color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "v3_alone_errors.png", dpi=150)
    plt.close(fig)

    plot_object_answers(runs, out)
    said = a3_said(runs)
    main_series = [s for s in series if "trained up to" not in s] or series
    lengths = [L for L in a3_lengths if any((s, L) in said for s in main_series)]
    if not lengths:
        return
    fig, axes = plt.subplots(len(main_series), len(lengths), figsize=(1.6 + 3.6 * len(lengths),
                                                                      0.9 + 2.3 * len(main_series)), squeeze=False)
    for i, s in enumerate(main_series):
        for j, L in enumerate(lengths):
            ax = axes[i, j]
            m = said[(s, L)].astype(float)
            asked = m.sum(axis=1)
            rows = [k for k in range(L) if asked[k] > 0]
            frac = m[rows] / asked[rows, None]
            ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for a, k in enumerate(rows):
                for b in range(L + 3):
                    if L <= 4 or frac[a, b] >= 0.1:
                        ax.text(b, a, f"{frac[a, b]:.2f}"[1:] if frac[a, b] < 1 else "1.", ha="center", va="center",
                                fontsize=7 if L > 4 else 8, color=SURFACE if frac[a, b] > 0.55 else INK)
            ax.set_xticks(range(L + 3), [str(x) for x in range(1, L + 1)] + ["B/E", "off", "none"],
                          fontsize=7 if L > 4 else 8)
            ax.set_yticks(range(len(rows)), [str(k + 1) for k in rows])
            ax.grid(visible=False)
            if i == 0:
                ax.set_title(f"A3, L = {L}")
            if i == len(main_series) - 1:
                ax.set_xlabel("what is said: the object on place 1 .. L of the route,\n"
                              "BEGIN / END, an object not on the route, nothing")
            if j == 0:
                ax.set_ylabel(f"{s}\nasked k")
    fig.suptitle("PFC alone, A3 'the k-th': what is said for each k (fraction of the row; the diagonal is right)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "v3_alone_a3_said.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", default=None, help="run directory of scripts/v3_alone_check.py")
    ap.add_argument("--overfit", nargs="*", default=[], help="run directories of scripts/v3_alone_overfit.py")
    ap.add_argument("--main", nargs="*", default=[], help="the main network's reeval runs (fresh test objects)")
    ap.add_argument("--alone", nargs="*", default=[], help="runs of scripts/v3_alone_train.py, main group")
    ap.add_argument("--main-long", nargs="*", default=[], help="the main network's reeval runs on the longer routes")
    ap.add_argument("--alone-long", nargs="*", default=[], help="runs of scripts/v3_alone_train.py, longer group")
    ap.add_argument("--errors", default=None, help="run directory of scripts/v3_alone_errors.py")
    ap.add_argument("--out", required=True, help="directory for the figures (outside the repo)")
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    if args.check or args.overfit:
        plot_checks(Path(args.check) if args.check else None, args.overfit, out)
        print(f"wrote {out / 'v3_alone_checks.png'}")
    if args.errors:
        plot_errors(Path(args.errors).expanduser(), out)
        print(f"wrote {out / 'v3_alone_errors.png'}, v3_alone_objects.png and v3_alone_a3_said.png")
    lines = []
    load = lambda paths: sorted((load_run(p) for p in paths), key=lambda r: r["seed"])
    alone = load(args.alone)
    if alone:
        series = series_of(load(args.main), alone)
        trained = trained_lengths(alone[0])
        plot_by_length(series, trained, out, "v3_alone_by_length.png",
                       "PFC alone against the main network on the six route tasks, by route length")
        plot_positions(series, out)
        plot_curves(series, out)
        lines += report_lines(series, trained, "main group: trained on L <= 8")
    long = load(args.alone_long)
    if long:
        series = series_of(load(args.main_long), long)
        series = [(k, label + (" trained up to L = 20" if k != "main" else ""), c, m, r) for k, label, c, m, r in series]
        trained = trained_lengths(long[0])
        extra = [("PFC alone, GRU 128 trained up to L = 8", INK2, "x", [r for r in alone if width_of(r) == 128])]
        plot_by_length(series, trained, out, "v3_alone_long.png",
                       "Longer routes: PFC alone trained up to L = 20 against the main network (trained up to L = 8)",
                       extra=extra if extra[0][3] else None)
        plot_curves(series, out, "v3_alone_long_curves.png")
        lines += report_lines(series, trained, "longer group: PFC alone trained on L <= 20, GRU 128")
    if lines:
        (out / "v3_alone_report.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print(f"wrote the figures and v3_alone_report.txt into {out}")


if __name__ == "__main__":
    main()
