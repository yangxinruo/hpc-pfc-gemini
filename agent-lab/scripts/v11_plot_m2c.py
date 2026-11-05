"""Figures and a summary table for M2c training runs (reads history.json, evals.json, final_eval.json, the source M2b
runs' final_eval.json and, optionally, results of scripts/v11_m2b_stop_diag.py; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m2c --runs <run dirs> [--stop <stop_diag dir>] \\
        [--m2b-stop <stop_diag dir of the M2b runs>] [--out <dir>]

Writes into --out (default <first run>/figures/):
    m2c_training.png  loss terms, training-batch accuracy, gradient norm and s / step vs step (rolling mean)
    m2c_eval.png      periodic evaluation: accuracy vs step for L in {4, 8, 16, 24}, per rule and split (seed mean)
    m2c_stop_rule.png the stop rule's quantity (weakest (rule, L) on the training split) per seed; A3 for k > 8
    m2c_final.png     final evaluation: accuracy vs L per rule and split (seed mean, seeds as dots; M2b's final for
                      A1, A3 dashed); A3 by k (M2b vs M2c); A2 by the slot of X; A1 and A5 by answer of the replay
    m2c_stop.png      (with --stop) where A1 and A5 first stop at long L over the kept checkpoints; A3 by k on the
                      final checkpoints, M2b (--m2b-stop) vs M2c
    m2c_report.txt    per-seed steps and stop; final accuracy per (rule, split, L), per seed and per D; M2b vs M2c
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, NullFormatter  # noqa: E402

from scripts.v11_plot_m2b import (GRID, MARKERS, MUTED, RAMP4, RESAMPLE_LABEL, SERIES, SPLIT_LABEL,  # noqa: E402
                                  SPLITS, SURFACE, TERM_LABEL, TERMS, TEXT, TEXT_2, _legend, acc_table, load_run,
                                  rolling, style)

RULES = ("A1", "A2", "A3", "A5")
RULE_TITLE = {"A1": "A1 forward replay", "A2": "A2 item after X", "A3": "A3 k-th item", "A5": "A5 backward replay"}
SPLIT_LABEL.update(RESAMPLE_LABEL)     # M2c runs keep the variant resample_items


def source_final(run) -> dict | None:
    """Final evaluation of the M2b run this run started from (run_meta.json's init), if any."""
    meta = json.loads((run["dir"] / "run_meta.json").read_text())
    init = meta.get("init")
    if not init:
        return None
    p = Path(init["checkpoint"]).parent.parent / "final_eval.json"
    return json.loads(p.read_text()) if p.exists() else None


def stop_events(run) -> tuple:
    """(step at which the stop rule's criterion first held `patience` times in a row, step training stopped)."""
    passed = next((ev["step"] for ev in run["evals"] if (ev.get("curriculum") or {}).get("event") == "last_passed"),
                  None)
    return passed, len(run["history"]["step"])


def plot_training(runs, out: Path, window: int):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), facecolor=SURFACE)
    for i, term in enumerate(TERMS):
        ax = axes[0, i]
        for j, run in enumerate(runs):
            x, y = rolling(run["history"][term], window)
            ax.plot(x, y, color=SERIES[j], lw=1.6, label=f"seed {run['seed']}")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        style(ax, "training step", TERM_LABEL[term], f"{TERM_LABEL[term]} (rolling mean, {window} steps)")
    _legend(axes[0, 0])
    ax = axes[1, 0]
    for j, run in enumerate(runs):
        x, y = rolling(run["history"]["episode_acc"], window)
        ax.plot(x, y, color=SERIES[j], lw=1.6, label=f"seed {run['seed']}")
        passed, stop = stop_events(run)
        if passed is not None:
            ax.plot([passed], [0.05], marker="*", ms=13, color=SERIES[j], mec=SURFACE, mew=1.2, zorder=5)
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "training step", "episode accuracy",
          "training-batch accuracy (A1, A2, A3, A5 mixed; star: criterion held)")
    ax = axes[1, 1]
    for j, run in enumerate(runs):
        g = np.asarray(run["history"]["grad_norm"], dtype=float)
        ax.plot(np.arange(len(g)), g, color=SERIES[j], lw=0.6, alpha=0.7, label=f"seed {run['seed']}")
    ax.axhline(1.0, color=MUTED, lw=1, ls="--", label="clip 1.0")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    style(ax, "training step", "|grad| before clipping", "gradient norm per step (spikes: loss spikes)")
    _legend(ax, loc="upper right")
    ax = axes[1, 2]
    for j, run in enumerate(runs):
        x, y = rolling(run["history"]["sec"], window)
        ax.plot(x, y, color=SERIES[j], lw=1.6, label=f"seed {run['seed']}")
    style(ax, "training step", "seconds per step", f"time per training step ({len(runs)} runs in parallel)")
    fig.tight_layout()
    fig.savefig(out / "m2c_training.png", dpi=140)
    plt.close(fig)


def _per_step(runs, split, rule, L):
    per = {}
    for run in runs:
        for ev in run["evals"]:
            a = acc_table(ev["rows"]).get((split, rule, L))
            if a is not None:
                per.setdefault(ev["step"], []).append(a)
    xs = sorted(per)
    return xs, [np.mean(per[s]) for s in xs]


def plot_eval(runs, out: Path, lengths=(4, 8, 16, 24)):
    splits = ("train", "test_region", "test_items")
    fig, axes = plt.subplots(len(RULES), 3, figsize=(15, 3.3 * len(RULES)), facecolor=SURFACE, sharey=True,
                             sharex=True)
    for ri, rule in enumerate(RULES):
        for si, split in enumerate(splits):
            ax = axes[ri, si]
            for li, L in enumerate(lengths):
                xs, ys = _per_step(runs, split, rule, L)
                if xs:
                    ax.plot(xs, ys, color=RAMP4[li], lw=1.6, label=f"L = {L}" + (" (untrained)" if L > 16 else ""))
            ax.axhline(0.9, color=MUTED, lw=1, ls="--")
            ax.set_ylim(-0.02, 1.02)
            style(ax, "training step" if ri == len(RULES) - 1 else "", "episode accuracy" if si == 0 else "",
                  f"{RULE_TITLE[rule]}, {SPLIT_LABEL[split]}")
    _legend(axes[0, 0], loc="lower right")
    fig.suptitle(f"periodic evaluation from the M2b checkpoints on (step 0), mean of {len(runs)} seeds, "
                 "64 episodes per point per seed", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m2c_eval.png", dpi=140)
    plt.close(fig)


def plot_stop_rule(runs, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=SURFACE)
    ax = axes[0]
    for j, run in enumerate(runs):
        steps = [ev["step"] for ev in run["evals"]]
        vals = [ev["curriculum"]["min_acc"] for ev in run["evals"]]
        ax.plot(steps, vals, color=SERIES[j], lw=1.4, marker=MARKERS[j], ms=3.5, label=f"seed {run['seed']}")
        passed, stop = stop_events(run)
        if passed is not None:
            ax.axvline(passed, color=SERIES[j], lw=1, ls=":")
    ax.axhline(0.9, color=MUTED, lw=1, ls="--", label="criterion 0.9 (3 evaluations in a row)")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "training step", "min over (rule, L <= 16)",
          "stop rule: weakest (rule, L), training split (dotted: criterion held)")
    _legend(ax, loc="lower right")
    ax = axes[1]
    for li, L in enumerate((12, 16, 24)):
        xs, ys = _per_step(runs, "k_extrap", "A3", L)
        if xs:
            ax.plot(xs, ys, color=[RAMP4[0], RAMP4[2], RAMP4[3]][li], lw=1.6, marker=MARKERS[li], ms=3.5,
                    label=f"L = {L}")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "training step", "episode accuracy", "A3 with k > 8 (never trained), seed mean")
    _legend(ax, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "m2c_stop_rule.png", dpi=140)
    plt.close(fig)


def _pooled(finals, rule, L, splits, key):
    """Per-episode values of `key` and correctness, pooled over seeds, of rows matching (rule, L, splits)."""
    vals, oks = [], []
    for fe in finals:
        for r in fe["rows"]:
            if r["rule"] == rule and r["L"] == L and r["split"] in splits and key in r:
                vals += r[key]
                oks += r["ok"]
    return np.asarray(vals), np.asarray(oks)


def _pos_acc(finals, rule, L, split="train"):
    right, n = None, 0
    for fe in finals:
        for r in fe["rows"]:
            if r["rule"] == rule and r["L"] == L and r["split"] == split and "pos_correct" in r:
                pc = np.asarray(r["pos_correct"], dtype=float)
                right = pc if right is None else right + pc
                n += r["n"]
    return None if right is None else right / n


def plot_final(runs, out: Path):
    runs = [r for r in runs if r["final"]]
    if not runs:
        return
    tabs = [acc_table(r["final"]["rows"]) for r in runs]
    src = [source_final(r) for r in runs]
    src_tabs = [acc_table(s["rows"]) for s in src if s]
    lengths = sorted({k[2] for t in tabs for k in t})
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), facecolor=SURFACE)
    for ri, rule in enumerate(RULES):
        ax = axes[0, ri]
        for si, split in enumerate(SPLITS):
            xs = [L for L in lengths if all((split, rule, L) in t for t in tabs)]
            if not xs:
                continue
            vals = np.array([[t[(split, rule, L)] for L in xs] for t in tabs])
            ax.plot(xs, vals.mean(axis=0), color=SERIES[si], lw=1.8, marker=MARKERS[si], ms=6, mec=SURFACE,
                    mew=1.5, label=SPLIT_LABEL[split])
            for row in vals:
                ax.scatter(xs, row, color=SERIES[si], s=10, alpha=0.5, zorder=3)
        xs = [L for L in lengths if src_tabs and all(("train", rule, L) in t for t in src_tabs)]
        if xs:
            ax.plot(xs, np.mean([[t[("train", rule, L)] for L in xs] for t in src_tabs], axis=0), color=TEXT_2,
                    lw=1.3, ls="--", label="M2b final, train split")
        ax.axvspan(16.5, 25, color=GRID, alpha=0.5, lw=0)
        ax.text(20.5, 0.03, "beyond training L", color=TEXT_2, fontsize=8.5, ha="center")
        ax.axhline(0.9, color=MUTED, lw=1, ls="--")
        ax.set_xticks(lengths)
        ax.set_ylim(-0.02, 1.02)
        style(ax, "sequence length L", "episode accuracy" if ri == 0 else "", f"{RULE_TITLE[rule]}: final evaluation")
    # one legend for the row, in the empty middle of the A1 panel (the A3 panel has every split)
    handles, labels = axes[0, 2].get_legend_handles_labels()
    axes[0, 0].legend(handles, labels, frameon=False, fontsize=8.5, labelcolor=TEXT_2, loc="center left",
                      bbox_to_anchor=(0.02, 0.45))
    finals = [r["final"] for r in runs]
    # A3 by k, M2b vs M2c (train split k <= 8 and k_extrap pooled)
    ax = axes[1, 0]
    for li, L in enumerate((16, 24)):
        col = [RAMP4[2], RAMP4[3]][li]
        for fs, ls, lab in ((finals, "-", "M2c"), ([s for s in src if s], "--", "M2b")):
            ks, oks = _pooled(fs, "A3", L, ("train", "k_extrap"), "k")
            if len(ks):
                uk = np.unique(ks)
                ax.plot(uk, [oks[ks == k].mean() for k in uk], color=col, lw=1.6, ls=ls,
                        marker=MARKERS[li] if ls == "-" else None, ms=4, label=f"{lab}, L = {L}")
    ax.axvline(8.5, color=MUTED, lw=1, ls=":")
    ax.text(8.3, 0.45, "trained k <= 8", color=TEXT_2, fontsize=8.5, ha="right")
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "k", "episode accuracy", "A3 by k (seeds pooled; dashed: M2b final)")
    _legend(ax, loc="lower left")
    # A2 by the slot of X
    ax = axes[1, 1]
    for li, (L, splits) in enumerate(((16, ("train",)), (24, ("train",)), (16, ("test_items",)))):
        xs, oks = _pooled(finals, "A2", L, splits, "x_slot")
        if len(xs):
            ux = np.unique(xs)
            ax.plot(ux, [oks[xs == x].mean() for x in ux], color=[RAMP4[2], RAMP4[3], SERIES[2]][li], lw=1.6,
                    marker=MARKERS[li], ms=4, label=f"L = {L}, {SPLIT_LABEL[splits[0]]}")
    ax.axvspan(16.5, 24.5, color=GRID, alpha=0.5, lw=0)
    ax.text(20.5, 0.85, "X beyond\ntrained slots", color=TEXT_2, fontsize=8.5, ha="center", va="top")
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "slot of X (L = last object: answer END)", "episode accuracy", "A2 by the position of X (seeds pooled)")
    _legend(ax, loc="center left")
    # replay rules by answer
    ax = axes[1, 2]
    for ri, rule in enumerate(("A1", "A5")):
        for li, L in enumerate((16, 24)):
            pa = _pos_acc(finals, rule, L)
            if pa is not None:
                ax.plot(np.arange(1, len(pa) + 1), pa, color=SERIES[ri], lw=1.6, ls="-" if L == 24 else ":",
                        marker=MARKERS[ri] if L == 24 else None, ms=3.5, label=f"{rule}, L = {L}")
    ax.set_ylim(0.8, 1.005)
    style(ax, "answer of the replay (1 = first; L + 1 = END / BEGIN)", "answer accuracy",
          "A1 and A5 by answer, training split (seeds pooled)")
    _legend(ax, loc="lower left")
    # M2b vs M2c on the old rules, train split
    ax = axes[1, 3]
    top = 0.0
    for ri, rule in enumerate(("A1", "A3")):
        xs = [L for L in lengths if src_tabs and all(("train", rule, L) in t for t in tabs + src_tabs)]
        if not xs:
            continue
        m2c = np.mean([[t[("train", rule, L)] for L in xs] for t in tabs], axis=0)
        m2b = np.mean([[t[("train", rule, L)] for L in xs] for t in src_tabs], axis=0)
        ax.plot(xs, m2c - m2b, color=SERIES[ri * 2], lw=1.8, marker=MARKERS[ri], ms=5, label=rule)
        top = max(top, float(np.abs(m2c - m2b).max()))
    # at least +-0.05, so differences of a few episodes in 600 do not fill the panel
    lim = max(0.05, 1.2 * top)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color=MUTED, lw=1, ls=":")
    ax.set_xticks(lengths)
    style(ax, "sequence length L", "M2c - M2b (episode accuracy)", "old rules after M2c, training split (seed mean)")
    _legend(ax, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "m2c_final.png", dpi=140)
    plt.close(fig)


def plot_stop(stop: dict, m2b_stop: dict | None, out: Path):
    walk = stop.get("walk", [])
    if not walk:
        return
    lengths = sorted({r["L"] for r in walk})
    seeds = sorted({r["seed"] for r in walk})
    fig, axes = plt.subplots(2, len(lengths) if len(lengths) > 1 else 2, figsize=(5 * max(len(lengths), 2), 8.6),
                             facecolor=SURFACE, squeeze=False)
    for ri, rule in enumerate(("A1", "A5")):
        for li, L in enumerate(lengths):
            ax = axes[ri, li]
            for j, seed in enumerate(seeds):
                rs = [r for r in walk if r["rule"] == rule and r["L"] == L and r["seed"] == seed]
                kept = [r for r in rs if r["checkpoint"] != "final.pt"]
                # final.pt repeats the kept checkpoint of its step, if there is one
                steps = {k["step"] for k in kept}
                rs = kept + [r for r in rs if r["checkpoint"] == "final.pt" and r["step"] not in steps]
                if not rs:
                    continue
                xs = [r["step"] for r in rs]
                ax.plot(xs, [r["first_stop_median"] for r in rs], color=SERIES[j], lw=1.5, marker=MARKERS[j], ms=3,
                        label=f"seed {seed}")
                lo = [min(r["first_stop"]) for r in rs]
                ax.fill_between(xs, lo, [max(r["first_stop"]) for r in rs], color=SERIES[j], alpha=0.12, lw=0)
            ax.axhline(L + 1, color=MUTED, lw=1, ls="--")
            ax.text(0, L + 1.3, f"needed: L + 1 = {L + 1}", fontsize=8.5, color=TEXT_2)
            ax.set_ylim(0, L + 6)
            style(ax, "checkpoint step", "moves until the first stop (median, range)" if li == 0 else "",
                  f"{rule}, L = {L}" + (" (untrained L)" if L > 16 else ""))
    _legend(axes[0, 0], loc="lower right")
    fig.suptitle("where PFC first stops over M2c's kept checkpoints (step 0 = the M2b final checkpoint); "
                 f"{walk[0]['n']} episodes per point, D = 0", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m2c_stop.png", dpi=140)
    plt.close(fig)
    a3 = stop.get("a3", [])
    if not a3:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.9), facecolor=SURFACE)
    L = a3[0]["L"]
    for src, ls, lab in ((a3, "-", "M2c final"), ((m2b_stop or {}).get("a3", []), "--", "M2b final")):
        src = [r for r in src if r.get("resample_items")]
        for j, run in enumerate(dict.fromkeys(r["run"] for r in src)):
            rs = sorted((r for r in src if r["run"] == run), key=lambda r: r["k"])
            ax.plot([r["k"] for r in rs], [r["first_stop_median"] for r in rs], color=SERIES[j], lw=1.4, ls=ls,
                    marker="o" if ls == "-" else None, ms=3.5, label=f"{lab}, seed {rs[0]['seed']}")
    ax.plot([0, L], [0, L], color=MUTED, lw=1, ls=":", label="moves = k (correct)")
    ax.axvspan(0.5, 8.5, color=GRID, alpha=0.6, lw=0)
    ax.axhline(L + 1, color=MUTED, lw=1, ls="--")
    ax.text(L, L + 1.4, "END (slot L + 1)", ha="right", fontsize=8.5, color=TEXT_2)
    style(ax, "k", "+x moves until the first stop (median)", f"A3, L = {L}: where PFC stops by k (grey: trained k)")
    ax.legend(frameon=False, fontsize=7.5, labelcolor=TEXT_2, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "m2c_a3_stop.png", dpi=140)
    plt.close(fig)


def report(runs, out: Path):
    lines = []
    for run in runs:
        h = run["history"]
        passed, steps = stop_events(run)
        stop = run["final"]["stop"] if run["final"] else "(running)"
        lines.append(f"seed {run['seed']}: {steps} steps, criterion held at step {passed}, stop {stop}, "
                     f"{np.nansum(h['sec']) / 3600:.2f} h of training steps; {run['dir']}")
    fin = [r for r in runs if r["final"]]
    if fin:
        tabs = [acc_table(r["final"]["rows"]) for r in fin]
        src_tabs = [acc_table(s["rows"]) if s else {} for s in (source_final(r) for r in fin)]
        keys = sorted({k for t in tabs for k in t}, key=lambda k: (k[1], SPLITS.index(k[0]), k[2]))
        lines.append("")
        lines.append(f"final evaluation, episode accuracy (seeds {[r['seed'] for r in fin]}; "
                     f"{fin[0]['config']['eval']['final_n']} episodes per (rule, L, D, split) and seed); "
                     "M2b: the source runs' final evaluation (A1, A3)")
        lines.append(f"{'rule':>5s} {'split':>12s} {'L':>3s}  {'mean':>6s}  {'min':>6s}  per seed             "
                     f"{'M2b':>6s}  by D (mean over seeds)")
        for k in keys:
            vals = [t.get(k) for t in tabs]
            have = [v for v in vals if v is not None]
            old = [t[k] for t in src_tabs if k in t]
            byD = {}
            for r in fin:
                for row in r["final"]["rows"]:
                    if (row["split"], row["rule"], row["L"]) == k:
                        byD.setdefault(row["D"], []).append(row["acc"])
            lines.append(f"{k[1]:>5s} {k[0]:>12s} {k[2]:3d}  {np.mean(have):6.3f}  {np.min(have):6.3f}  "
                         + " ".join(f"{v:.3f}" if v is not None else "  -  " for v in vals).ljust(20)
                         + (f"  {np.mean(old):6.3f}" if old else f"  {'-':>6s}")
                         + "  " + "  ".join(f"D{D} {np.mean(a):.3f}" for D, a in sorted(byD.items())))
    (out / "m2c_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--stop", default=None, help="stop_diag run dir of the M2c runs")
    ap.add_argument("--m2b-stop", default=None, help="stop_diag run dir with the M2b runs' A3 (final.pt)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--window", type=int, default=200, help="rolling-mean window (training steps)")
    args = ap.parse_args()
    runs = sorted([load_run(Path(d)) for d in args.runs], key=lambda r: r["seed"])
    out = Path(args.out) if args.out else runs[0]["dir"] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot_training(runs, out, args.window)
    plot_eval(runs, out)
    plot_stop_rule(runs, out)
    plot_final(runs, out)
    if args.stop:
        stop = json.loads((Path(args.stop) / "results.json").read_text())
        m2b = json.loads((Path(args.m2b_stop) / "results.json").read_text()) if args.m2b_stop else None
        plot_stop(stop, m2b, out)
    report(runs, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
