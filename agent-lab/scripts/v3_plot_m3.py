"""Figures of v3-M3 (scripts/v3_m3_check.py, v3_m3_overfit.py, v3_m3_train.py). Plotting only: reads run directories.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_m3 --check <run of v3_m3_check> --overfit <runs of v3_m3_overfit ...> \
        [--variants <overfit runs of the variants ...> --grad-paths <run of v3_m3_grad_paths>]
    .venv/bin/python -m scripts.v3_plot_m3 --runs <runs of v3_m3_train, one per seed ...> [--out <directory>]

Writes <first run>/figures/ (or --out):
    v3_m3_checks.png     the four checks without training: the pipeline against v3-M1's runner, perfect imitation at
                         the floor, the gradient of every loss term on every parameter, the overfit of a fixed batch
    v3_m3_overfit_variants.png   (--variants, --grad-paths) the overfit under the variants that were tried, and each
                         loss term's gradient through HPC against its direct gradient
    v3_m3_training.png   per optimizer step (running mean): the loss terms, the batch's strict and lenient episode
                         accuracy, the agreement with the scripted controller, the gradient norm
    v3_m3_eval.png       periodic evaluations: strict episode accuracy per rule and L on the training split (replay
                         rules: lenient dashed), the lowest (rule, L) against the stop rule, the test splits
    v3_m3_final.png      the final evaluation: every (rule, L) on the four splits against the "learned" line; what is
                         reported apart (replay strict / lenient, B0 with an item / empty, B2 far, A3 by k)
    v3_m3_report.txt     the same numbers as text
    v3_m3_anneal.png     (--runs <runs> --anneal <their annealing runs>) the final evaluation before against after
                         the annealing phase: every cell of the criterion, the cells below it, the lowest cell per split
    v3_m3_anneal_report.txt   the same as text
    v3_m3_reeval.png     (--runs <runs> --reeval <their runs of scripts/v3_m3_reeval.py>) the final evaluation with
                         the test objects as the model's 20 fixed vectors against drawn afresh per episode
    v3_m3_reeval_report.txt   the same as text
Lines are one per seed unless a panel says otherwise.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from hpcpfc_lab.report import table  # noqa: E402

# Colours (as scripts/v3_plot_m2.py): fixed categorical slots, a one-hue ramp for ordered series, status colours
# with a text label for pass / fail. Text is always in the ink colours, never in a series colour.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#c3c2b7"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#8a5ad6"
GOOD, BAD, NEUTRAL = "#0ca30c", "#d03b3b", "#c9c8c2"
RAMP = ["#b9d5f6", "#86b6ef", "#559ae8", "#2a78d6", "#1c5cab", "#0f3a70"]        # L = 2 .. 12, light to dark
TERM_COLOR = {"answer": BLUE, "cmd": ORANGE, "cue": AQUA, "activity": MUTED, "total": INK}
TERM_NAME = {"answer": "answer", "cmd": "command (imitation)", "cue": "cue (imitation)", "activity": "activity cost",
             "total": "total"}
SEED_STYLE = ["-", "--", ":"]
RULE_NAME = {"A1": "A1 say it forward", "A5": "A5 say it backward", "A2": "A2 what follows X", "A3": "A3 the k-th",
             "B0": "B0 what is here", "B2": "B2 from X towards d"}
SPLIT_NAME = {"train": "training region,\ntraining objects", "test_region": "test region,\ntraining objects",
              "test_items": "training region,\ntest objects", "test_both": "test region,\ntest objects"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 1.6, "lines.markersize": 5, "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 0.8,
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 150,
})


def note(ax, text: str, y: float = -0.22, width: int = 74):
    """Expected / measured lines under a panel, wrapped to `width` characters."""
    ax.text(0.0, y, textwrap.fill(text, width), transform=ax.transAxes, fontsize=7.6, color=INK2, va="top", ha="left",
            linespacing=1.25)


def running_mean(x, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) < window or window <= 1:
        return x
    c = np.nancumsum(np.insert(np.nan_to_num(x), 0, 0.0))
    return (c[window:] - c[:-window]) / window


def length_color(L: int, lengths) -> str:
    return RAMP[min(sorted(lengths).index(L), len(RAMP) - 1)]


def load_run(path) -> dict:
    d = Path(path)
    read = lambda name: json.loads((d / name).read_text()) if (d / name).exists() else None
    meta = read("run_meta.json")
    return {"dir": d, "meta": meta, "seed": int(meta["seed"]), "history": read("history.json"),
            "evals": read("evals.json"), "final": read("final_eval.json")}


def pooled(rows, num="correct", den="n", by=("split", "rule", "L")) -> dict:
    tot = defaultdict(lambda: [0, 0])
    for r in rows:
        if r.get(num) is None or r.get(den) is None:
            continue
        t = tot[tuple(r[k] for k in by)]
        t[0] += r[num]
        t[1] += r[den]
    return {k: c / n for k, (c, n) in tot.items() if n > 0}


# ---- the checks without training ------------------------------------------------------------------------------------

def plot_checks(check_dir: Path | None, overfit_dirs: list, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    (ax_p, ax_i), (ax_g, ax_o) = axes
    res = json.loads((check_dir / "results.json").read_text()) if check_dir else None
    seeds = [str(s) for s in res["seeds"]] if res else []
    R = [res["results"][s] for s in seeds] if res else []

    # (a) pipeline
    ax_p.set_title("(a) Scripted controller through the new pipeline")
    if R and "pipeline" in R[0]:
        P = [r["pipeline"] for r in R]
        rules = sorted({x["rule"] for x in P[0]["rows"]})
        lengths = sorted({x["L"] for x in P[0]["rows"]})
        low = np.array([[min(x["acc"] for p in P for x in p["rows"] if x["rule"] == rule and x["L"] == L)
                         for L in lengths] for rule in rules])
        ax_p.imshow(np.where(low >= 1.0, 1.0, 0.0), vmin=-0.6, vmax=1.9, cmap="RdYlGn", aspect="auto", alpha=0.45)
        for i in range(len(rules)):
            for j in range(len(lengths)):
                ax_p.text(j, i, f"{low[i, j]:.3f}", ha="center", va="center", fontsize=8.5, color=INK)
        ax_p.set_xticks(range(len(lengths)), [f"L = {L}" for L in lengths])
        ax_p.set_yticks(range(len(rules)), rules)
        ax_p.grid(False)
        n_cond = sum(p["n_conditions"] for p in P)
        n_ep = sum(p["n_episodes"] for p in P)
        diff = sum(p["n_different_run"] + p["n_different_score"] for p in P)
        note(ax_p, f"Lowest episode accuracy of any condition and seed. Expected: 1.000 everywhere, and every step "
                   f"identical to v3-M1's runner. Measured over {len(P)} seeds: {n_cond} conditions, {n_ep} episodes, "
                   f"{diff} conditions that differ in a command, cue, answer or score; labels disagreeing with what "
                   f"was executed: {sum(p['n_labels_disagree'] for p in P)}. The mixed batch runs on "
                   f"{P[0]['n_a']} CA1 cells, the reference on {P[0]['reference_n_a']}: a_0 differs by at most "
                   f"{max(p['max_blank_diff'] for p in P):.1e}. Padding: {np.mean([p['padding_frac'] for p in P]):.0%} "
                   "of the steps.", y=-0.1)

    # (b) imitation
    ax_i.set_title("(b) Perfect imitation: the loss at its floor")
    if R and "imitation" in R[0]:
        I = [r["imitation"] for r in R]
        terms = ("cmd", "cue", "answer")
        x = np.arange(len(terms))
        ax_i.bar(x - 0.2, [I[0]["floors"][t] for t in terms], width=0.38, color=NEUTRAL, label="floor (computed)")
        ax_i.bar(x + 0.2, [max(i["worst"][t] for i in I) for t in terms], width=0.38, color=BLUE,
                 label="measured (worst batch and seed)")
        ax_i.set_yscale("log")
        ax_i.set_xticks(x, [TERM_NAME[t] for t in terms])
        ax_i.set_ylabel("cross-entropy")
        ax_i.legend(loc="upper left")
        note(ax_i, "The controllers' labels as logits 30 x one-hot, run through the loss with controllers of its own. "
                   "Expected: every term at log(1 + (C - 1) e^-30), every episode right under the event-based "
                   f"scoring. Measured: lowest episode accuracy {min(i['min_episode_acc'] for i in I):.3f}, lowest "
                   f"agreement with the labels {min(i['min_agree'] for i in I):.3f}; rules drawn "
                   f"{', '.join(I[0]['rules_seen'])}; L {I[0]['lengths_seen']}.", y=-0.1)

    # (c) gradients
    ax_g.set_title("(c) Random GRU PFC: gradient of each loss term on each parameter")
    if R and "gradients" in R[0]:
        G = [r["gradients"] for r in R]
        names = list(G[0]["norms"])
        terms = ("answer", "cmd", "cue", "activity")
        y = np.arange(len(names))
        for k, t in enumerate(terms):
            vals = [np.mean([g["norms"][n][t] or np.nan for g in G]) for n in names]
            ax_g.barh(y + (k - 1.5) * 0.2, vals, height=0.2, color=TERM_COLOR[t], label=TERM_NAME[t])
        ax_g.set_xscale("log")
        ax_g.set_yticks(y, [n.replace("pfc.", "") for n in names])
        ax_g.invert_yaxis()
        ax_g.set_xlabel("gradient norm (term times its weight in the loss; mean over seeds)")
        ax_g.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=7.6, handlelength=1.2,
                    columnspacing=1.0)
        ax_g.set_title("(c) Random GRU PFC: gradient of each loss term on each parameter", pad=22)
        ok = all(g["all_finite_nonzero"] for g in G)
        note(ax_g, f"Expected: every trained parameter gets a finite non-zero gradient ({'yes' if ok else 'NO'}); the "
                   f"frozen exit 1 gets none ({', '.join(G[0]['frozen'])}). The answer term reaches the command head "
                   f"({np.mean([g['answer_to_cmd_head'] for g in G]):.2g}) and the cue head "
                   f"({np.mean([g['answer_to_cue_head'] for g in G]):.2g}) only through HPC: that path is kept. "
                   "The imitation terms go back through PFC alone (no command-term bar on U_c, no cue-term bar on "
                   "W_cmd). U_y is trained by the answer term alone.", y=-0.16)

    # (d) overfit
    ax_o.set_title("(d) Overfitting one small fixed batch")
    ax2 = ax_o.twinx()
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    info = []
    for k, d in enumerate(overfit_dirs):
        o = json.loads((Path(d) / "results.json").read_text())
        h = o["history"]
        w = 50
        steps = np.arange(w, len(h["total"]) + 1)
        for t in ("answer", "cmd", "cue"):
            ax_o.plot(steps, running_mean(h[t], w), color=TERM_COLOR[t], linestyle=SEED_STYLE[k % 3], linewidth=1.2)
        ax2.plot(steps, running_mean(h["episode_acc"], w), color=INK, linestyle=SEED_STYLE[k % 3], linewidth=1.3)
        info.append(f"seed {o['seed']}: all {o['n']} right from step {o['first_all_right']}, last-100 mean "
                    f"{o['tail_acc']:.3f}")
        last = o
    ax_o.set_yscale("log")
    ax_o.set_xlabel("optimizer step (running mean over 50; one line style per seed)")
    ax_o.set_ylabel("loss term")
    ax2.set_ylabel("episodes right (strict), black")
    ax2.set_ylim(-0.02, 1.05)
    handles = [Line2D([], [], color=TERM_COLOR[t], label=TERM_NAME[t]) for t in ("answer", "cmd", "cue")]
    handles.append(Line2D([], [], color=INK, label="episodes right"))
    ax_o.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=7.6, handlelength=1.2,
                columnspacing=1.0)
    ax_o.set_title("(d) Overfitting one small fixed batch", pad=22)
    if overfit_dirs:
        note(ax_o, f"{last['n']} episodes ({len(last['rules'])} rules x {last['n'] // len(last['rules'])}, L = "
                   f"{last['L']}), the same at every step; PFC's own choices are executed, noise and activity cost on. "
                   "Expected: every episode right, the imitation terms near 0. Measured: " + "; ".join(info) + ".",
             y=-0.16)
    fig.tight_layout(h_pad=5.5, w_pad=2.5)
    fig.savefig(out / "v3_m3_checks.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


VARIANT_NAME = {("direct", "answer_open"): "final: labels 'direct'; answer through HPC, open loop",
                ("direct", "answer_closed"): "labels 'direct'; answer through HPC, closed loop",
                ("strict", "answer_open"): "labels 'strict' (v3-M1's); answer through HPC, open loop",
                ("strict", "answer_closed"): "labels 'strict'; answer through HPC, closed loop",
                ("direct", "all"): "labels 'direct'; every loss through HPC (as v1.2)",
                ("strict", "all"): "first version: labels 'strict'; every loss through HPC",
                ("direct", "none"): "control: labels 'direct'; no loss through HPC"}
VARIANT_COLOR = {("direct", "answer_open"): BLUE, ("direct", "answer_closed"): VIOLET, ("strict", "answer_open"): AQUA,
                 ("strict", "answer_closed"): "#7fc8a9", ("direct", "all"): ORANGE, ("strict", "all"): BAD,
                 ("direct", "none"): MUTED}


def variant_key(v: dict | None) -> tuple:
    """(rejoin, hpc_grad) of an overfit run; runs from before train.hpc_grad existed recorded the two switches it
    replaced (the answer term then went around the closed loop), or nothing (the settings of that time)."""
    if v is None:
        return ("direct", "answer_closed")
    if "hpc_grad" in v:
        return (v["rejoin"], v["hpc_grad"])
    if v.get("no_hpc_path"):
        return (v["rejoin"], "none")
    return (v["rejoin"], "all" if v["imitation_through_hpc"] else "answer_closed")


def plot_variants(overfit_dirs: list, grad_dir: Path | None, out: Path, window: int = 100):
    """The overfit under the variants that were tried (one seed each), and each loss term's gradient through HPC
    next to its direct gradient."""
    fig, (ax_v, ax_g) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    ax_v.set_title("Overfit of the fixed batch under the variants (seed 0)", pad=10)
    lines = []
    for d in overfit_dirs:
        o = json.loads((Path(d) / "results.json").read_text())
        key = variant_key(o.get("variant"))
        acc = o["history"]["episode_acc"]
        ax_v.plot(np.arange(window, len(acc) + 1), running_mean(acc, window), color=VARIANT_COLOR[key],
                  linewidth=2.2 if key == ("direct", "answer_open") else 1.4, label=VARIANT_NAME[key])
        when = f"all right from step {o['first_all_right']}" if o["first_all_right"] else "never all right"
        lines.append(f"[{VARIANT_NAME[key]}] {when}, last-100 mean {o['tail_acc']:.2f}")
    ax_v.set_ylim(-0.02, 1.03)
    ax_v.set_xlabel(f"optimizer step (running mean over {window})")
    ax_v.set_ylabel("episodes right (strict)")
    ax_v.legend(loc="upper left", bbox_to_anchor=(0.0, -0.13), fontsize=7.6, ncol=2, columnspacing=1.2)
    note(ax_v, "24 episodes (6 rules x 4, L = 3), the same at every step. Expected of a working pipeline: every "
               "episode right. " + "; ".join(lines) + ".", y=-0.36, width=118)

    ax_g.set_title("Gradient of each loss term through HPC, against its direct gradient", pad=10)
    if grad_dir is not None:
        res = json.loads((Path(grad_dir) / "results.json").read_text())
        for k, (seed, r) in enumerate(res["results"].items()):
            steps = [x["step"] for x in r["rows"]]
            for term in ("answer", "cmd", "cue"):
                ax_g.plot(steps, [x[f"{term}_hpc"] for x in r["rows"]], color=TERM_COLOR[term],
                          linestyle=SEED_STYLE[k % 3], marker="o", markersize=3.5)
                ax_g.plot(steps, [x[f"{term}_direct"] for x in r["rows"]], color=TERM_COLOR[term],
                          linestyle=SEED_STYLE[k % 3], linewidth=0.8, alpha=0.45)
            if "answer_open" in r["rows"][0]:
                ax_g.plot(steps, [x["answer_open"] for x in r["rows"]], color=VIOLET, linestyle=SEED_STYLE[k % 3],
                          marker="s", markersize=3.2)
        ax_g.set_yscale("log")
        ax_g.set_xlabel("optimizer step of an overfit with no gradient through HPC")
        ax_g.set_ylabel("gradient norm on the trained parameters")
        handles = [Line2D([], [], color=TERM_COLOR[t], marker="o", markersize=3.5,
                          label=f"{TERM_NAME[t]}: through HPC" + (", closed loop" if t == "answer" else ""))
                   for t in ("answer", "cmd", "cue")]
        handles.insert(1, Line2D([], [], color=VIOLET, marker="s", markersize=3.2,
                                 label="answer: through HPC, open loop (training)"))
        handles.append(Line2D([], [], color=INK2, linewidth=0.8, alpha=0.6, label="thin lines: the same term's "
                                                                                 "direct gradient"))
        ax_g.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.13), fontsize=7.6, ncol=2,
                    columnspacing=1.2)
        rows = [x for r in res["results"].values() for x in r["rows"] if x["step"] > 0]
        med = lambda t: np.median([x[f"{t}_hpc"] / x[f"{t}_direct"] for x in rows])
        mx = lambda t: np.max([x[f"{t}_hpc"] for x in rows])
        has_open = "answer_open" in rows[0]
        opened = (f"; open loop (what training uses): up to {np.max([x['answer_open'] for x in rows]):.1f}, median "
                  f"{np.median([x['answer_open'] / x['answer_direct'] for x in rows]):.1f} times") if has_open else ""
        note(ax_g, "Same batch and noise, executed commands and cues with and without their straight-through "
                   "gradient; \"through HPC\" = the difference. Measured after step 0, "
                   f"{len(res['results'])} seeds. Imitation terms through HPC: up to {mx('cmd'):.0f} (command) and "
                   f"{mx('cue'):.0f} (cue), median {med('cmd'):.0f} and {med('cue'):.0f} times their direct gradient. "
                   f"Answer term through HPC, closed loop: up to {mx('answer'):.1f}, median {med('answer'):.1f} times "
                   f"its direct gradient{opened}. Training clips the total at 1.", y=-0.36, width=118)
    fig.tight_layout()
    fig.savefig(out / "v3_m3_overfit_variants.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---- training -------------------------------------------------------------------------------------------------------

def plot_training(runs: list, out: Path, window: int = 100):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    (ax_l, ax_a), (ax_g, ax_n) = axes
    for k, run in enumerate(runs):
        h, ls = run["history"], SEED_STYLE[k % 3]
        x = np.arange(len(h["step"]))[window - 1:] if len(h["step"]) >= window else np.arange(len(h["step"]))
        for t in ("answer", "cmd", "cue"):
            ax_l.plot(x, running_mean(h[t], window), color=TERM_COLOR[t], linestyle=ls)
        ax_a.plot(x, running_mean(h["episode_acc"], window), color=BLUE, linestyle=ls)
        ax_a.plot(x, running_mean(h["lenient_acc"], window), color=AQUA, linestyle=ls, linewidth=1.1)
        for key, col in (("cmd_agree", ORANGE), ("cue_agree", AQUA), ("answer_agree", BLUE)):
            ax_g.plot(x, running_mean(h[key], window), color=col, linestyle=ls)
        ax_n.plot(x, running_mean(h["grad_norm"], window), color=INK2, linestyle=ls)
    seeds = ", ".join(f"{r['seed']} ({SEED_STYLE[k % 3]})" for k, r in enumerate(runs))
    ax_l.set_title("Loss terms")
    ax_l.set_yscale("log")
    ax_l.legend(handles=[Line2D([], [], color=TERM_COLOR[t], label=TERM_NAME[t]) for t in ("answer", "cmd", "cue")])
    ax_a.set_title("Training batch: episodes right")
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.legend(handles=[Line2D([], [], color=BLUE, label="strict (the spec's scoring)"),
                         Line2D([], [], color=AQUA, label="lenient (repeats of a replay dropped)")], loc="lower right")
    ax_g.set_title("Agreement with the scripted controller on the labelled steps")
    ax_g.set_ylim(-0.02, 1.02)
    ax_g.legend(handles=[Line2D([], [], color=ORANGE, label="command"), Line2D([], [], color=AQUA, label="cue"),
                         Line2D([], [], color=BLUE, label="answer")], loc="lower right")
    ax_n.set_title("Gradient norm before clipping (clipped at 1)")
    ax_n.set_yscale("log")
    ax_n.axhline(1.0, color=MUTED, linewidth=0.9, linestyle=":")
    for ax in axes.ravel():
        ax.set_xlabel(f"optimizer step (running mean over {window}); seeds {seeds}")
    fig.tight_layout()
    fig.savefig(out / "v3_m3_training.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def eval_series(run, split, rule, L, num="correct", den="n"):
    xs, ys = [], []
    for ev in run["evals"]:
        a = pooled([r for r in ev["rows"] if r["split"] == split and r["rule"] == rule and r["L"] == L], num, den)
        if a:
            xs.append(ev["step"])
            ys.append(next(iter(a.values())))
    return xs, ys


def plot_eval(runs: list, out: Path):
    cfg = runs[0]["meta"]["config"]
    rules, lengths = cfg["train"]["rules"], cfg["eval"]["lengths"]
    trained = cfg["train"]["lengths"]
    crit = cfg["curriculum"]["criterion"]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11.5))
    for i, rule in enumerate(rules):
        ax = axes.ravel()[i]
        for k, run in enumerate(runs):
            for L in lengths:
                x, y = eval_series(run, "train", rule, L)
                ax.plot(x, y, color=length_color(L, lengths), linestyle=SEED_STYLE[k % 3],
                        linewidth=1.0 if L not in trained else 1.5)
        ax.axhline(crit, color=MUTED, linewidth=0.9, linestyle=":")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"{RULE_NAME[rule]}: training split, strict")
        ax.set_xlabel("optimizer step")
    axes.ravel()[0].legend(handles=[Line2D([], [], color=length_color(L, lengths),
                                           label=f"L = {L}" + ("" if L in trained else " (not trained)"))
                                    for L in lengths], loc="lower right", ncol=2)
    # the stop rule: lowest (rule, L) of the trained lengths
    ax = axes.ravel()[6]
    for k, run in enumerate(runs):
        x = [ev["step"] for ev in run["evals"]]
        ax.plot(x, [ev["curriculum"]["min_acc"] for ev in run["evals"]], color=INK, linestyle=SEED_STYLE[k % 3])
    ax.axhline(crit, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Stop rule: the lowest (rule, L) on the training split")
    ax.set_xlabel("optimizer step")
    note(ax, f"Pass = at or above {crit} (dotted) {cfg['curriculum']['patience']} evaluations in a row, then "
             f"{cfg['curriculum']['consolidate_steps']} more steps; {cfg['eval']['n']} episodes per (rule, L) at each "
             "evaluation.", y=-0.2, width=62)
    # replay rules: strict against lenient at the longest trained L; the test splits
    ax = axes.ravel()[7]
    Lmax = max(trained)
    for k, run in enumerate(runs):
        for rule, col in (("A1", BLUE), ("A5", ORANGE)):
            if rule not in rules:
                continue
            x, y = eval_series(run, "train", rule, Lmax)
            ax.plot(x, y, color=col, linestyle=SEED_STYLE[k % 3])
            x, y = eval_series(run, "train", rule, Lmax, "lenient")
            ax.plot(x, y, color=col, linestyle=SEED_STYLE[k % 3], linewidth=0.9, alpha=0.55)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Replay rules at L = {Lmax}: strict (thick) and lenient (thin)")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="A1"), Line2D([], [], color=ORANGE, label="A5")],
              loc="lower right")
    ax.set_xlabel("optimizer step")
    ax = axes.ravel()[8]
    for k, run in enumerate(runs):
        for split, col in (("train", BLUE), ("test_region", ORANGE), ("test_items", AQUA)):
            xs, ys = [], []
            for ev in run["evals"]:
                a = pooled([r for r in ev["rows"] if r["split"] == split and r["L"] in trained], by=("split",))
                if a:
                    xs.append(ev["step"])
                    ys.append(a[(split,)])
            ax.plot(xs, ys, color=col, linestyle=SEED_STYLE[k % 3])
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("All rules and trained L pooled, by split")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="training split"),
                       Line2D([], [], color=ORANGE, label="test region"),
                       Line2D([], [], color=AQUA, label="test objects")], loc="lower right")
    ax.set_xlabel("optimizer step")
    fig.tight_layout(h_pad=2.0)
    fig.savefig(out / "v3_m3_eval.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---- the final evaluation -------------------------------------------------------------------------------------------

def final_tables(runs: list) -> dict:
    """Per (split, rule, L): the accuracy of every seed, for the strict score and what is reported apart."""
    kinds = {"strict": ("correct", "n"), "lenient": ("lenient", "n"), "item": ("correct_item", "n_item"),
             "empty": ("correct_none", "n_none"), "far": ("correct_far", "n_far")}
    out = {k: defaultdict(list) for k in kinds}
    for run in runs:
        for kind, (num, den) in kinds.items():
            for key, a in pooled(run["final"]["rows"], num, den).items():
                out[kind][key].append(a)
    return out


def a3_by_k(runs: list, splits=("train", "k_extrap")) -> dict:
    """(L, k) -> accuracy of every seed, pooled over the delays of the given splits."""
    out = defaultdict(list)
    for run in runs:
        tot = defaultdict(lambda: [0, 0])
        for r in run["final"]["rows"]:
            if r["rule"] == "A3" and r["split"] in splits:
                for k, ok in zip(r["k"], r["ok"]):
                    tot[(r["L"], k)][0] += ok
                    tot[(r["L"], k)][1] += 1
        for key, (c, n) in tot.items():
            out[key].append(c / n)
    return out


def plot_final(runs: list, out: Path):
    cfg = runs[0]["meta"]["config"]
    rules, lengths = cfg["train"]["rules"], cfg["eval"]["lengths"]
    trained = cfg["train"]["lengths"]
    learned = cfg.get("learned", {"criterion": 0.98, "splits": ["train", "test_region", "test_items", "test_both"]})
    crit = learned["criterion"]
    T = final_tables(runs)
    splits = learned["splits"]
    fig = plt.figure(figsize=(16, 12.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0])

    # top: one grid per split, the lowest seed in each cell
    for j, split in enumerate(splits):
        ax = fig.add_subplot(gs[0, j])
        low = np.array([[min(T["strict"].get((split, rule, L), [np.nan])) for L in lengths] for rule in rules])
        mean = np.array([[np.mean(T["strict"].get((split, rule, L), [np.nan])) for L in lengths] for rule in rules])
        shade = np.where(low >= crit, 1.0, np.where(np.isnan(low), np.nan, 0.0))
        ax.imshow(shade, vmin=-0.6, vmax=1.9, cmap="RdYlGn", aspect="auto", alpha=0.55)
        for a in range(len(rules)):
            for b in range(len(lengths)):
                if not np.isnan(low[a, b]):
                    ax.text(b, a, f"{low[a, b]:.3f}\n({mean[a, b]:.3f})", ha="center", va="center", fontsize=7.4,
                            color=INK)
        first_untrained = next((b for b, L in enumerate(lengths) if L not in trained), None)
        if first_untrained is not None:
            ax.axvline(first_untrained - 0.5, color=INK2, linewidth=1.2)
        ax.set_xticks(range(len(lengths)), [f"L{L}" for L in lengths])
        ax.set_yticks(range(len(rules)), rules if j == 0 else [""] * len(rules))
        ax.grid(False)
        ax.set_title(SPLIT_NAME.get(split, split).replace("\n", " "), fontsize=9)
    fig.text(0.01, 0.985, f"Final evaluation, strict episode accuracy: lowest seed (mean over {len(runs)} seeds). "
                          f"Green: at or above {crit}. Right of the line: L not trained.", fontsize=10.5,
             fontweight="bold", va="top")

    # bottom: what is reported apart (training split and test_both)
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(len(lengths))
    for rule, col in (("A1", BLUE), ("A5", ORANGE)):
        for kind, ls, lw in (("strict", "-", 1.8), ("lenient", "--", 1.1)):
            vals = [np.mean(T[kind].get(("train", rule, L), [np.nan])) for L in lengths]
            ax.plot(x, vals, color=col, linestyle=ls, linewidth=lw, marker="o")
    ax.set_xticks(x, [f"L{L}" for L in lengths])
    ax.set_ylim(-0.02, 1.03)
    ax.axhline(crit, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_title("Replay: strict (solid), lenient (dashed)")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="A1"), Line2D([], [], color=ORANGE, label="A5")],
              loc="lower left")
    note(ax, "Training split, mean over seeds. Lenient drops immediate repeats of a report; strict low and lenient "
             "high would mean: knows the order, walks unsteadily.", y=-0.14, width=48)

    ax = fig.add_subplot(gs[1, 1])
    for kind, col, name in (("item", BLUE, "stop site holds an item"), ("empty", ORANGE, "stop site is empty")):
        for split, ls in (("train", "-"), ("test_both", "--")):
            vals = [np.mean(T[kind].get((split, "B0", L), [np.nan])) for L in lengths]
            ax.plot(x, vals, color=col, linestyle=ls, marker="o", label=name if split == "train" else None)
    ax.set_xticks(x, [f"L{L}" for L in lengths])
    ax.set_ylim(-0.02, 1.03)
    ax.axhline(crit, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_title("B0: the two kinds of episodes apart")
    ax.legend(loc="lower left")
    note(ax, "Solid: training split; dashed: test region and test objects. Always answering \"nothing\" would give "
             "0 and 1.", y=-0.14, width=48)

    ax = fig.add_subplot(gs[1, 2])
    for kind, col, name in (("far", BLUE, "answer not X's route neighbour"), ("strict", INK2, "all questions")):
        for split, ls in (("train", "-"), ("test_both", "--")):
            vals = [np.mean(T[kind].get((split, "B2", L), [np.nan])) for L in lengths]
            ax.plot(x, vals, color=col, linestyle=ls, marker="o", label=name if split == "train" else None)
    ax.set_xticks(x, [f"L{L}" for L in lengths])
    ax.set_ylim(-0.02, 1.03)
    ax.axhline(crit, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_title("B2: questions that need the direction")
    ax.legend(loc="lower left")
    note(ax, "Only an answer that is not next to X on the route shows that PFC walked towards d and not along the "
             "route (none exists at L = 2).", y=-0.14, width=48)

    ax = fig.add_subplot(gs[1, 3])
    byk = a3_by_k(runs)
    k_max = cfg["train"]["k_max"]
    for L in [L for L in lengths if any(key[0] == L for key in byk)]:
        ks = sorted(k for (LL, k) in byk if LL == L)
        ax.plot(ks, [np.mean(byk[(L, k)]) for k in ks], color=length_color(L, lengths), marker="o", label=f"L = {L}")
    if k_max:
        ax.axvline(k_max + 0.5, color=INK2, linewidth=1.2)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("k")
    ax.set_title("A3 by k")
    ax.legend(loc="lower left", ncol=2)
    note(ax, f"Training region and objects, mean over seeds. Right of the line: k > {k_max}, not trained (reported "
             "only).", y=-0.2, width=48)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=3.0)
    fig.savefig(out / "v3_m3_final.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(runs: list, out: Path) -> str:
    cfg = runs[0]["meta"]["config"]
    rules, lengths = cfg["train"]["rules"], cfg["eval"]["lengths"]
    T = final_tables(runs)
    cell = lambda v: "-" if not v else (f"{min(v):.3f}" if len(v) == 1 else f"{min(v):.3f} ({np.mean(v):.3f})")
    lines = ["v3-M3 final evaluation: strict episode accuracy, lowest seed (mean over seeds)",
             "runs: " + ", ".join(f"seed {r['seed']}: {r['dir'].name}, step {r['final']['step']}, stop "
                                  f"{r['final']['stop']}, learned {r['final']['learned']['pass']}" for r in runs), ""]
    for split in cfg["eval"]["splits"]:
        rows = []
        for rule in rules:
            vals = [T["strict"].get((split, rule, L)) for L in lengths]
            if all(v is None for v in vals):
                continue
            rows.append([rule] + [cell(v) for v in vals])
            for kind, which in (("lenient", ("A1", "A5")), ("item", ("B0",)), ("empty", ("B0",)), ("far", ("B2",))):
                if rule in which:
                    rows.append([f"{rule} {kind}"] + [cell(T[kind].get((split, rule, L))) for L in lengths])
        if rows:
            lines += [f"== {split}", table(["rule"] + [f"L{L}" for L in lengths], rows), ""]
    byk = a3_by_k(runs)
    if byk:
        ks = sorted({k for _, k in byk})
        lines += ["== A3 by k (training region and objects; splits train and k_extrap)",
                  table(["L"] + [f"k{k}" for k in ks],
                        [[str(L)] + [cell(byk.get((L, k))) for k in ks] for L in sorted({L for L, _ in byk})]), ""]
    for r in runs:
        v = r["final"]["learned"]
        lines.append(f"seed {r['seed']}: learned {v['pass']} (criterion {v['criterion']}, lowest cell {v['min']:.3f} "
                     f"of {v['n_cells']}); below: " + (", ".join(f"{s} {ru} L{L} {w} {a:.3f}"
                                                                 for s, ru, L, w, a in v["failed"][:12]) or "none"))
    text = "\n".join(lines)
    (out / "v3_m3_report.txt").write_text(text + "\n")
    return text


# ---- the annealing phase against the runs it continues --------------------------------------------------------------

SPLIT_COLOR = {"train": BLUE, "test_region": ORANGE, "test_items": AQUA, "test_both": VIOLET}
SPLIT_SHORT = {"train": "training split", "test_region": "test region", "test_items": "test objects",
               "test_both": "test region + objects"}
SEED_MARKER = ["o", "s", "^", "D"]
DEFAULT_LEARNED = {"criterion": 0.98, "splits": ["train", "test_region", "test_items", "test_both"]}


def criterion_cells(run: dict, learned: dict, lengths) -> dict:
    """(split, rule, L, which) -> strict accuracy of every cell the "learned" criterion is judged on (the cells of
    tasks.route_train.learned_verdict: B0's episodes with an item on the stop site and with none apart)."""
    rows = [r for r in run["final"]["rows"] if r["L"] in lengths and r["split"] in learned["splits"]]
    cells = {(s, ru, L, "all"): a for (s, ru, L), a in pooled(rows).items() if ru != "B0"}
    b0 = [r for r in rows if r["rule"] == "B0"]
    for which, num, den in (("item", "correct_item", "n_item"), ("empty", "correct_none", "n_none")):
        cells.update({(s, ru, L, which): a for (s, ru, L), a in pooled(b0, num, den).items()})
    return cells


def anneal_pairs(base: list, annealed: list) -> list:
    """[(run before, run after, cells before, cells after)] per seed present in both lists, by seed."""
    by_seed = {r["seed"]: r for r in annealed if r["final"]}
    out = []
    for b in sorted((r for r in base if r["final"]), key=lambda r: r["seed"]):
        a = by_seed.get(b["seed"])
        if a is None:
            continue
        cfg = b["meta"]["config"]
        learned = cfg.get("learned", DEFAULT_LEARNED)
        lengths = learned.get("lengths", cfg["train"]["lengths"])
        out.append((b, a, criterion_cells(b, learned, lengths), criterion_cells(a, learned, lengths)))
    return out


def plot_anneal(base: list, annealed: list, out: Path):
    pairs = anneal_pairs(base, annealed)
    cfg = pairs[0][0]["meta"]["config"]
    learned = cfg.get("learned", DEFAULT_LEARNED)
    crit, splits = learned["criterion"], learned["splits"]
    an = pairs[0][1]["meta"]["config"]["anneal"]
    lr_after = pairs[0][1]["meta"]["config"]["train"]["lr"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.1, 0.75, 1.3]})

    ax = axes[0]
    lo = crit
    for i, (b, a, cb, ca) in enumerate(pairs):
        for split in splits:
            keys = [k for k in cb if k[0] == split and k in ca]
            ax.scatter([cb[k] for k in keys], [ca[k] for k in keys], s=20, color=SPLIT_COLOR.get(split, INK2),
                       alpha=0.75, linewidths=0, marker=SEED_MARKER[i % len(SEED_MARKER)])
        lo = min(lo, min(cb.values()), min(ca.values()))
    lo = np.floor((lo - 0.005) * 20) / 20
    ax.plot([lo, 1.0], [lo, 1.0], color=MUTED, linewidth=0.9)
    ax.axhline(crit, color=MUTED, linewidth=0.9, linestyle=":")
    ax.axvline(crit, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_xlim(lo, 1.004)
    ax.set_ylim(lo, 1.004)
    ax.set_aspect("equal")
    ax.set_xlabel(f"before (learning rate {an['lr_before']:g})")
    ax.set_ylabel(f"after {an['steps']} more steps at {lr_after:g}")
    ax.set_title("Every cell of the criterion: before against after")
    ax.legend(handles=[Line2D([], [], color=SPLIT_COLOR.get(s, INK2), marker="o", linestyle="", label=SPLIT_SHORT.get(s, s))
                       for s in splits]
              + [Line2D([], [], color=INK2, marker=SEED_MARKER[i % len(SEED_MARKER)], linestyle="",
                        label=f"seed {b['seed']}") for i, (b, *_) in enumerate(pairs)], loc="lower right")
    note(ax, "One point per (rule, L, split) of the trained L and per seed (B0: its two kinds of episodes apart); the "
             "same evaluation episodes before and after. Above the diagonal: better after. Dotted: the criterion "
             f"{crit}.", y=-0.2, width=62)

    ax = axes[1]
    for i, (b, a, cb, ca) in enumerate(pairs):
        nb, na = sum(v < crit for v in cb.values()), sum(v < crit for v in ca.values())
        ax.bar(i - 0.2, nb, 0.38, color=NEUTRAL)
        ax.bar(i + 0.2, na, 0.38, color=BLUE)
        ax.text(i - 0.2, nb, f"{nb}", ha="center", va="bottom", fontsize=8.5)
        ax.text(i + 0.2, na, f"{na}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(pairs)), [f"seed {b['seed']}" for b, *_ in pairs])
    ax.set_ylim(0, 1.3 * max(1, max(sum(v < crit for v in cells.values()) for *_, cb, ca in pairs for cells in (cb, ca))))
    ax.set_ylabel(f"cells below {crit} (of {len(pairs[0][2])})")
    ax.set_title("Cells below the criterion")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Line2D([], [], color=NEUTRAL, linewidth=6, label="before"),
                       Line2D([], [], color=BLUE, linewidth=6, label="after")], loc="upper right")
    note(ax, "\"Learned\" asks for 0 on every seed.", y=-0.13, width=40)

    ax = axes[2]
    ticks, names = [], []
    y = 0
    for split in splits:
        for i, (b, a, cb, ca) in enumerate(pairs):
            kb = min((k for k in cb if k[0] == split), key=lambda k: cb[k])
            ka = min((k for k in ca if k[0] == split), key=lambda k: ca[k])
            ax.plot([cb[kb], ca[ka]], [y, y], color=AXIS, linewidth=1.4, zorder=1)
            ax.scatter([cb[kb]], [y], s=34, color=MUTED, zorder=2)
            ax.scatter([ca[ka]], [y], s=34, color=BLUE, zorder=3)
            name = lambda k: f"{k[1]} L{k[2]}" + ("" if k[3] == "all" else f" {k[3]}")
            ax.text(1.006, y, f"{name(kb)} {cb[kb]:.3f} -> {name(ka)} {ca[ka]:.3f}", fontsize=7.4, va="center",
                    color=INK2)
            ticks.append(y)
            names.append(f"{SPLIT_SHORT.get(split, split)}, seed {b['seed']}")
            y += 1
        y += 0.6
    ax.axvline(crit, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_yticks(ticks, names)
    ax.invert_yaxis()
    ax.set_xlim(right=1.004)
    ax.set_xlabel("strict episode accuracy of the lowest cell")
    ax.set_title("Lowest cell per split and seed: before (grey), after (blue)")
    ax.grid(axis="y", visible=False)
    note(ax, "The lowest cell can be another (rule, L) after than before; both are named on the right.", y=-0.13,
         width=70)
    fig.suptitle(f"Annealing phase: {an['steps']} more steps at a learning rate of {lr_after:g} (before: "
                 f"{an['lr_before']:g}), from each seed's last step; final evaluation, strict", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.9, 0.95), w_pad=2.0)
    fig.savefig(out / "v3_m3_anneal.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def anneal_report(base: list, annealed: list, out: Path) -> str:
    pairs = anneal_pairs(base, annealed)
    cfg = pairs[0][0]["meta"]["config"]
    learned = cfg.get("learned", DEFAULT_LEARNED)
    crit, splits = learned["criterion"], learned["splits"]
    an = pairs[0][1]["meta"]["config"]["anneal"]
    lines = [f"v3-M3 annealing phase: {an['steps']} more steps at a learning rate of "
             f"{pairs[0][1]['meta']['config']['train']['lr']:g} (before: {an['lr_before']:g}); strict episode accuracy "
             f"of the final evaluation (the same episodes) before -> after; criterion {crit}", ""]
    for b, a, cb, ca in pairs:
        nb, na = sum(v < crit for v in cb.values()), sum(v < crit for v in ca.values())
        lines.append(f"seed {b['seed']}: {b['dir'].name} (step {b['final']['step']}) -> {a['dir'].name} (step "
                     f"{a['final']['step']}); cells below: {nb} -> {na} of {len(cb)}; lowest cell {min(cb.values()):.3f} "
                     f"-> {min(ca.values()):.3f}; learned {b['final']['learned']['pass']} -> "
                     f"{a['final']['learned']['pass']}")
        lines.append("  cells below per split: " + "; ".join(
            f"{s} {sum(v < crit for k, v in cb.items() if k[0] == s)} -> {sum(v < crit for k, v in ca.items() if k[0] == s)}"
            for s in splits))
    lines += ["", "== cells below the criterion before or after"]
    rows = []
    for b, a, cb, ca in pairs:
        for k in sorted(cb):
            if cb[k] < crit or ca.get(k, 1.0) < crit:
                rows.append([str(b["seed"]), k[0], k[1], f"L{k[2]}", k[3], f"{cb[k]:.3f}", f"{ca[k]:.3f}",
                             f"{ca[k] - cb[k]:+.3f}"])
    lines.append(table(["seed", "split", "rule", "L", "which", "before", "after", "change"], rows) if rows else "none")
    text = "\n".join(lines)
    (out / "v3_m3_anneal_report.txt").write_text(text + "\n")
    return text


# ---- the test objects drawn afresh per episode (scripts/v3_m3_reeval.py) ---------------------------------------------

def changed_splits(pairs: list) -> list:
    """The splits whose object set is drawn afresh in the re-evaluation and was fixed in the run's own."""
    b, a = pairs[0][0]["meta"]["config"], pairs[0][1]["meta"]["config"]
    before = a["reeval"]["resample_sets_before"]
    fresh = [s for s in a["route"]["resample_sets"] if s not in before]
    return [name for name, spec in b["eval"]["splits"].items() if spec["items"] in fresh and spec["k"] == "train"]


def plot_reeval(base: list, redone: list, out: Path):
    pairs = anneal_pairs(base, redone)
    cfg = pairs[0][0]["meta"]["config"]
    learned = cfg.get("learned", DEFAULT_LEARNED)
    crit, splits = learned["criterion"], learned["splits"]
    changed = changed_splits(pairs)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.1, 0.75, 1.3]})

    ax = axes[0]
    lo = crit
    for i, (b, a, cb, ca) in enumerate(pairs):
        for split in changed:
            keys = [k for k in cb if k[0] == split and k in ca]
            ax.scatter([cb[k] for k in keys], [ca[k] for k in keys], s=20, color=SPLIT_COLOR.get(split, INK2),
                       alpha=0.75, linewidths=0, marker=SEED_MARKER[i % len(SEED_MARKER)])
            lo = min([lo] + [cb[k] for k in keys] + [ca[k] for k in keys])
    lo = np.floor((lo - 0.005) * 20) / 20
    ax.plot([lo, 1.0], [lo, 1.0], color=MUTED, linewidth=0.9)
    ax.axhline(crit, color=MUTED, linewidth=0.9, linestyle=":")
    ax.axvline(crit, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_xlim(lo, 1.004)
    ax.set_ylim(lo, 1.004)
    ax.set_aspect("equal")
    ax.set_xlabel("test objects: the model's 20 fixed vectors")
    ax.set_ylabel("test objects: fresh vectors in every episode")
    ax.set_title("Cells of the test-object splits: fixed against fresh")
    ax.legend(handles=[Line2D([], [], color=SPLIT_COLOR.get(s, INK2), marker="o", linestyle="", label=SPLIT_SHORT.get(s, s))
                       for s in changed]
              + [Line2D([], [], color=INK2, marker=SEED_MARKER[i % len(SEED_MARKER)], linestyle="",
                        label=f"seed {b['seed']}") for i, (b, *_) in enumerate(pairs)], loc="lower right")
    note(ax, "One point per (rule, L) of the trained L, per test-object split and per seed (B0: its two kinds of "
             "episodes apart); the same checkpoint, other episodes. Above the diagonal: higher with fresh vectors. "
             f"Dotted: the criterion {crit}.", y=-0.2, width=62)

    ax = axes[1]
    for i, (b, a, cb, ca) in enumerate(pairs):
        nb, na = sum(v < crit for v in cb.values()), sum(v < crit for v in ca.values())
        ax.bar(i - 0.2, nb, 0.38, color=NEUTRAL)
        ax.bar(i + 0.2, na, 0.38, color=BLUE)
        ax.text(i - 0.2, nb, f"{nb}", ha="center", va="bottom", fontsize=8.5)
        ax.text(i + 0.2, na, f"{na}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(pairs)), [f"seed {b['seed']}" for b, *_ in pairs])
    ax.set_ylim(0, 1.3 * max(1, max(sum(v < crit for v in cells.values()) for *_, cb, ca in pairs for cells in (cb, ca))))
    ax.set_ylabel(f"cells below {crit} (of {len(pairs[0][2])}, all four splits)")
    ax.set_title("Cells below the criterion")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Line2D([], [], color=NEUTRAL, linewidth=6, label="20 fixed vectors"),
                       Line2D([], [], color=BLUE, linewidth=6, label="fresh per episode")], loc="upper right")
    note(ax, "\"Learned\" asks for 0 on every seed. The two training-object splits keep their episodes, so their "
             "cells are the same in both bars.", y=-0.13, width=44)

    ax = axes[2]
    ticks, names = [], []
    y = 0
    for split in splits:
        for i, (b, a, cb, ca) in enumerate(pairs):
            kb = min((k for k in cb if k[0] == split), key=lambda k: cb[k])
            ka = min((k for k in ca if k[0] == split), key=lambda k: ca[k])
            ax.plot([cb[kb], ca[ka]], [y, y], color=AXIS, linewidth=1.4, zorder=1)
            ax.scatter([cb[kb]], [y], s=34, color=MUTED, zorder=2)
            ax.scatter([ca[ka]], [y], s=34, color=BLUE, zorder=3)
            name = lambda k: f"{k[1]} L{k[2]}" + ("" if k[3] == "all" else f" {k[3]}")
            ax.text(1.006, y, f"{name(kb)} {cb[kb]:.3f} -> {name(ka)} {ca[ka]:.3f}", fontsize=7.4, va="center",
                    color=INK2)
            ticks.append(y)
            names.append(f"{SPLIT_SHORT.get(split, split)}, seed {b['seed']}")
            y += 1
        y += 0.6
    ax.axvline(crit, color=MUTED, linewidth=0.9, linestyle=":")
    ax.set_yticks(ticks, names)
    ax.invert_yaxis()
    ax.set_xlim(right=1.004)
    ax.set_xlabel("strict episode accuracy of the lowest cell")
    ax.set_title("Lowest cell per split and seed: fixed (grey), fresh (blue)")
    ax.grid(axis="y", visible=False)
    note(ax, "The lowest cell can be another (rule, L) with fresh vectors; both are named on the right.", y=-0.13,
         width=70)
    steps = ", ".join(f"seed {b['seed']} step {a['final']['step']}" for b, a, *_ in pairs)
    fig.suptitle("Test objects as the model's 20 fixed vectors against fresh vectors in every episode; the same "
                 f"checkpoints ({steps}); final evaluation, strict", x=0.01, ha="left", fontsize=10.5,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.9, 0.95), w_pad=2.0)
    fig.savefig(out / "v3_m3_reeval.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def reeval_report(base: list, redone: list, out: Path) -> str:
    pairs = anneal_pairs(base, redone)
    cfg = pairs[0][0]["meta"]["config"]
    learned = cfg.get("learned", DEFAULT_LEARNED)
    crit, splits = learned["criterion"], learned["splits"]
    changed = changed_splits(pairs)
    lines = ["v3-M3, the test objects drawn afresh per episode (scripts/v3_m3_reeval.py): strict episode accuracy of "
             f"the final evaluation with the model's 20 fixed test vectors -> with fresh vectors in every episode; the "
             f"same checkpoints; splits whose episodes change: {changed}; criterion {crit}", ""]
    for b, a, cb, ca in pairs:
        nb, na = sum(v < crit for v in cb.values()), sum(v < crit for v in ca.values())
        lines.append(f"seed {b['seed']}: {b['dir'].name} -> {a['dir'].name} (step {a['final']['step']}); cells below: "
                     f"{nb} -> {na} of {len(cb)}; lowest cell {min(cb.values()):.3f} -> {min(ca.values()):.3f}; "
                     f"learned {b['final']['learned']['pass']} -> {a['final']['learned']['pass']}")
        lines.append("  cells below per split: " + "; ".join(
            f"{s} {sum(v < crit for k, v in cb.items() if k[0] == s)} -> {sum(v < crit for k, v in ca.items() if k[0] == s)}"
            for s in splits))
    lines += ["", "== cells below the criterion with fixed or with fresh test vectors"]
    rows = []
    for b, a, cb, ca in pairs:
        for k in sorted(cb):
            if cb[k] < crit or ca.get(k, 1.0) < crit:
                rows.append([str(b["seed"]), k[0], k[1], f"L{k[2]}", k[3], f"{cb[k]:.3f}", f"{ca[k]:.3f}",
                             f"{ca[k] - cb[k]:+.3f}"])
    lines.append(table(["seed", "split", "rule", "L", "which", "fixed", "fresh", "change"], rows) if rows else "none")
    lines += ["", "== the test-object splits with fresh vectors against the training-object splits of the same region "
                  "(the same distribution of object vectors, other episodes): accuracy pooled over the cells"]
    twin = {s: next((t for t, spec in cfg["eval"]["splits"].items()
                     if spec["region"] == cfg["eval"]["splits"][s]["region"] and spec["k"] == "train"
                     and spec["items"] in pairs[0][1]["meta"]["config"]["reeval"]["resample_sets_before"]), None)
            for s in changed}
    rows = []
    for b, a, cb, ca in pairs:
        for s in changed:
            if twin[s] is None:
                continue
            for rule in sorted({k[1] for k in ca}):
                x = [v for k, v in ca.items() if k[0] == s and k[1] == rule]
                y = [v for k, v in ca.items() if k[0] == twin[s] and k[1] == rule]
                rows.append([str(b["seed"]), rule, s, f"{np.mean(x):.3f}", twin[s], f"{np.mean(y):.3f}",
                             f"{np.mean(x) - np.mean(y):+.3f}"])
    lines.append(table(["seed", "rule", "split", "mean", "twin split", "mean", "difference"], rows) if rows else "none")
    text = "\n".join(lines)
    (out / "v3_m3_reeval_report.txt").write_text(text + "\n")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", default=None, help="run directory of scripts/v3_m3_check.py")
    ap.add_argument("--overfit", nargs="*", default=[], help="run directories of scripts/v3_m3_overfit.py")
    ap.add_argument("--variants", nargs="*", default=[], help="overfit runs of the variants (seed 0), the final "
                                                               "setting included")
    ap.add_argument("--grad-paths", default=None, help="run directory of scripts/v3_m3_grad_paths.py")
    ap.add_argument("--runs", nargs="*", default=[], help="run directories of scripts/v3_m3_train.py")
    ap.add_argument("--anneal", nargs="*", default=[], help="annealing runs (scripts/v3_m3_train.py --anneal-from) "
                                                             "of the runs given by --runs, paired by seed")
    ap.add_argument("--reeval", nargs="*", default=[], help="re-evaluations (scripts/v3_m3_reeval.py) of the runs "
                                                             "given by --runs, paired by seed")
    ap.add_argument("--window", type=int, default=100, help="running mean of the training curves")
    ap.add_argument("--out", default=None, help="default: <first run>/figures")
    args = ap.parse_args()
    first = (args.check or (args.overfit[0] if args.overfit else None) or (args.runs[0] if args.runs else None)
             or (args.variants[0] if args.variants else None) or args.grad_paths)
    if first is None:
        ap.error("nothing to plot")
    out = Path(args.out) if args.out else Path(first) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if args.check or args.overfit:
        plot_checks(Path(args.check) if args.check else None, args.overfit, out)
        print(f"wrote {out / 'v3_m3_checks.png'}")
    if args.variants or args.grad_paths:
        plot_variants(args.variants, Path(args.grad_paths) if args.grad_paths else None, out)
        print(f"wrote {out / 'v3_m3_overfit_variants.png'}")
    if args.runs:
        runs = [load_run(r) for r in args.runs]
        plot_training([r for r in runs if r["history"]], out, args.window)
        plot_eval([r for r in runs if r["evals"]], out)
        print(f"wrote {out / 'v3_m3_training.png'}, {out / 'v3_m3_eval.png'}")
        done = [r for r in runs if r["final"]]
        if done:
            plot_final(done, out)
            print(report(done, out))
            print(f"wrote {out / 'v3_m3_final.png'}, {out / 'v3_m3_report.txt'}")
        if args.anneal:
            annealed = [load_run(r) for r in args.anneal]
            if not anneal_pairs(runs, annealed):
                ap.error("--anneal: no seed with a final evaluation both in --runs and in --anneal")
            plot_anneal(runs, annealed, out)
            print(anneal_report(runs, annealed, out))
            print(f"wrote {out / 'v3_m3_anneal.png'}, {out / 'v3_m3_anneal_report.txt'}")
        if args.reeval:
            redone = [load_run(r) for r in args.reeval]
            if not anneal_pairs(runs, redone):
                ap.error("--reeval: no seed with a final evaluation both in --runs and in --reeval")
            plot_reeval(runs, redone, out)
            print(reeval_report(runs, redone, out))
            print(f"wrote {out / 'v3_m3_reeval.png'}, {out / 'v3_m3_reeval_report.txt'}")
    elif args.anneal or args.reeval:
        ap.error("--anneal and --reeval need --runs (the runs they continue or evaluate again)")


if __name__ == "__main__":
    main()
