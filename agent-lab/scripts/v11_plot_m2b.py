"""Figures and a summary table for M2b training runs (reads history.json, evals.json, final_eval.json; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m2b --runs <run dir> [<run dir> ...] --out <dir>

Writes into --out (default <first run>/figures/):
    m2b_training.png     loss terms and training-batch accuracy vs step (rolling mean), curriculum level, s / step
    m2b_curriculum.png   the trained lengths vs step; the curriculum's quantity (min training-split accuracy) per eval
    m2b_eval.png         periodic evaluation: accuracy vs step for L in {4, 8, 16, 24}, per rule and split (seed mean)
    m2b_final.png        final evaluation: accuracy vs L per split (seed mean, seeds as dots); A3 accuracy vs k
    m2b_report.txt       per-seed stop and widening steps; final accuracy per (rule, L, split) and per D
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

# Reference palette (dataviz skill), as in scripts/v11_plot_m2a.py. Categorical slots 1-5 validated (light; contrast
# WARN for slots 3-5 -> legends and markers on every series); the ordinal blue ramp (steps 250, 400, 550, 700) for L.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
RAMP4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
TEXT, TEXT_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
SPLITS = ("train", "test_region", "test_items", "test_both", "k_extrap")
SPLIT_LABEL = {"train": "train (region, objects, k <= 8)", "test_region": "test region", "test_items": "test objects",
               "test_both": "test region + objects", "k_extrap": "k > 8 (A3)"}
# runs with the variant resample_items: train, test_region and k_extrap use fresh object embeddings every episode,
# the test-object splits the fixed E's rows 80-99 (never shown in training)
RESAMPLE_LABEL = {"train": "train (region, fresh objects, k <= 8)", "test_region": "test region (fresh objects)",
                  "test_items": "fixed E, objects 80-99", "test_both": "test region + fixed E 80-99"}
MARKERS = ["o", "s", "^", "D", "v"]
TERMS = ("answer", "cmd", "cue")
TERM_LABEL = {"answer": "answer CE", "cmd": "command CE (aux)", "cue": "cue CE (aux)"}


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


def _legend(ax, **kw):
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT_2, **kw)


def rolling(x, w):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        w = max(1, len(x))
    c = np.nancumsum(np.insert(np.nan_to_num(x), 0, 0.0))
    n = np.cumsum(np.insert(~np.isnan(x), 0, 0))
    out = (c[w:] - c[:-w]) / np.maximum(n[w:] - n[:-w], 1)
    return np.arange(w - 1, len(x)), out


def load_run(d: Path) -> dict:
    meta = json.loads((d / "run_meta.json").read_text())
    run = {"dir": d, "seed": int(meta["seed"]), "config": meta["config"],
           "history": json.loads((d / "history.json").read_text()),
           "evals": json.loads((d / "evals.json").read_text())}
    fe = d / "final_eval.json"
    run["final"] = json.loads(fe.read_text()) if fe.exists() else None
    return run


def acc_table(rows) -> dict:
    tot = {}
    for r in rows:
        t = tot.setdefault((r["split"], r["rule"], r["L"]), [0, 0])
        t[0] += r["correct"]
        t[1] += r["n"]
    return {k: c / n for k, (c, n) in tot.items()}


def widen_steps(run) -> list[tuple]:
    out = []
    for ev in run["evals"]:
        c = ev.get("curriculum") or {}
        if c.get("event"):
            out.append((ev["step"], c["event"], max(ev["lengths"])))
    return out


def max_len_per_step(run):
    levels = run["config"]["curriculum"]["levels"]
    maxL = [max(L for lv in levels[:i + 1] for L in lv) for i in range(len(levels))]
    return np.asarray(run["history"]["step"]), np.asarray([maxL[int(lv)] for lv in run["history"]["level"]])


def plot_training(runs, out: Path, window: int = 200):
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
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "training step", "episode accuracy", "training-batch accuracy (current level's mix)")
    ax = axes[1, 1]
    for j, run in enumerate(runs):
        x, y = max_len_per_step(run)
        ax.step(x, y, where="post", color=SERIES[j], lw=1.8, label=f"seed {run['seed']}")
    ax.set_yticks([4, 6, 8, 12, 16])
    style(ax, "training step", "longest L in training", "curriculum")
    _legend(ax, loc="lower right")
    ax = axes[1, 2]
    for j, run in enumerate(runs):
        x, y = rolling(run["history"]["sec"], window)
        ax.plot(x, y, color=SERIES[j], lw=1.6, label=f"seed {run['seed']}")
    style(ax, "training step", "seconds per step", "time per training step (3 runs in parallel)")
    fig.tight_layout()
    fig.savefig(out / "m2b_training.png", dpi=140)
    plt.close(fig)


def plot_curriculum(runs, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=SURFACE)
    ax = axes[0]
    for j, run in enumerate(runs):
        x, y = max_len_per_step(run)
        ax.step(x, y, where="post", color=SERIES[j], lw=1.8, label=f"seed {run['seed']}")
        for s, ev, _ in widen_steps(run):
            if ev == "last_passed":
                ax.plot([s], [16], marker="*", ms=14, color=SERIES[j], mec=SURFACE, mew=1.2, zorder=5)
    ax.set_yticks([4, 6, 8, 12, 16])
    style(ax, "training step", "longest L in training", "trained lengths (star: L <= 16 passed; then 3000 more steps)")
    _legend(ax, loc="lower right")
    ax = axes[1]
    for j, run in enumerate(runs):
        steps = [ev["step"] for ev in run["evals"]]
        vals = [ev["curriculum"]["min_acc"] for ev in run["evals"]]
        ax.plot(steps, vals, color=SERIES[j], lw=1.4, marker=MARKERS[j], ms=3.5, label=f"seed {run['seed']}")
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.text(0.98, 0.8, "dashed: criterion 0.9 (3 evaluations in a row)", transform=ax.transAxes, color=TEXT_2,
            fontsize=8.5, ha="right", va="top")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "training step", "min over current (rule, L)", "curriculum check: weakest trained condition, training split")
    _legend(ax, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "m2b_curriculum.png", dpi=140)
    plt.close(fig)


def plot_eval(runs, out: Path, lengths=(4, 8, 16, 24)):
    splits = ("train", "test_region", "test_items")
    rules = ("A1", "A3")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), facecolor=SURFACE, sharey=True)
    for ri, rule in enumerate(rules):
        for si, split in enumerate(splits):
            ax = axes[ri, si]
            for li, L in enumerate(lengths):
                per_step = {}
                for run in runs:
                    for ev in run["evals"]:
                        a = acc_table(ev["rows"]).get((split, rule, L))
                        if a is not None:
                            per_step.setdefault(ev["step"], []).append(a)
                if not per_step:
                    continue
                xs = sorted(per_step)
                ax.plot(xs, [np.mean(per_step[s]) for s in xs], color=RAMP4[li], lw=1.6, label=f"L = {L}")
            ax.axhline(0.9, color=MUTED, lw=1, ls="--")
            ax.set_ylim(-0.02, 1.02)
            style(ax, "training step", "episode accuracy" if si == 0 else "", f"{rule}, {SPLIT_LABEL[split]}")
    _legend(axes[0, 0], loc="lower right")
    fig.suptitle(f"periodic evaluation (mean of {len(runs)} seeds; 64 episodes per point per seed)", color=TEXT,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m2b_eval.png", dpi=140)
    plt.close(fig)


def plot_final(runs, out: Path):
    runs = [r for r in runs if r["final"]]
    if not runs:
        return
    tabs = [acc_table(r["final"]["rows"]) for r in runs]
    lengths = sorted({k[2] for t in tabs for k in t})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURFACE)
    for ri, rule in enumerate(("A1", "A3")):
        ax = axes[ri]
        for si, split in enumerate(SPLITS):
            xs = [L for L in lengths if all((split, rule, L) in t for t in tabs)]
            if not xs:
                continue
            vals = np.array([[t[(split, rule, L)] for L in xs] for t in tabs])
            ax.plot(xs, vals.mean(axis=0), color=SERIES[si], lw=1.8, marker=MARKERS[si], ms=6, mec=SURFACE,
                    mew=1.5, label=SPLIT_LABEL[split])
            for row in vals:
                ax.scatter(xs, row, color=SERIES[si], s=10, alpha=0.5, zorder=3)
        ax.axvspan(16.5, 25, color=GRID, alpha=0.5, lw=0)
        ax.text(20.5, 0.03, "beyond training L", color=TEXT_2, fontsize=8.5, ha="center")
        ax.axhline(0.9, color=MUTED, lw=1, ls="--")
        ax.set_xticks(lengths)
        ax.set_ylim(-0.02, 1.02)
        style(ax, "sequence length L", "episode accuracy", f"{rule}: final evaluation")
    # one legend for both panels, in the empty middle of the A1 panel (the A3 panel has every split)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[0].legend(handles, labels, frameon=False, fontsize=8.5, labelcolor=TEXT_2, loc="center left",
                   bbox_to_anchor=(0.02, 0.5))
    # A3 accuracy vs k at the long lengths, train split (k <= 8) and k_extrap (k > 8) pooled
    ax = axes[2]
    for li, L in enumerate((12, 16, 24)):
        ks, oks = [], []
        for run in runs:
            for r in run["final"]["rows"]:
                if r["rule"] == "A3" and r["L"] == L and r["split"] in ("train", "k_extrap") and "k" in r:
                    ks += r["k"]
                    oks += r["ok"]
        if not ks:
            continue
        ks, oks = np.asarray(ks), np.asarray(oks)
        uk = np.unique(ks)
        ax.plot(uk, [oks[ks == k].mean() for k in uk], color=[RAMP4[0], RAMP4[2], RAMP4[3]][li], lw=1.6,
                marker=MARKERS[li], ms=4.5, label=f"L = {L}")
    ax.axvline(8.5, color=MUTED, lw=1, ls=":")
    ax.text(8.3, 0.45, "trained k <= 8", color=TEXT_2, fontsize=8.5, ha="right")
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "k", "episode accuracy", "A3 by k (training region and objects, seeds pooled)")
    _legend(ax, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "m2b_final.png", dpi=140)
    plt.close(fig)


def report(runs, out: Path):
    lines = []
    for run in runs:
        h = run["history"]
        steps = len(h["step"])
        stop = run["final"]["stop"] if run["final"] else "(running)"
        lines.append(f"seed {run['seed']}: {steps} steps, stop {stop}, {np.nansum(h['sec']) / 3600:.2f} h of training "
                     f"steps; {run['dir']}")
        for s, ev, L in widen_steps(run):
            lines.append(f"    step {s:6d}: {ev} (level up to L {L})")
    fin = [r for r in runs if r["final"]]
    if fin:
        tabs = [acc_table(r["final"]["rows"]) for r in fin]
        keys = sorted({k for t in tabs for k in t}, key=lambda k: (k[1], SPLITS.index(k[0]), k[2]))
        lines.append("")
        lines.append(f"final evaluation, episode accuracy (seeds {[r['seed'] for r in fin]}; "
                     f"{fin[0]['config']['eval']['final_n']} episodes per (rule, L, D, split) and seed)")
        lines.append(f"{'rule':>5s} {'split':>12s} {'L':>3s}  {'mean':>6s}  per seed            "
                     f"by D (mean over seeds)")
        for k in keys:
            vals = [t.get(k) for t in tabs]
            byD = {}
            for r in fin:
                for row in r["final"]["rows"]:
                    if (row["split"], row["rule"], row["L"]) == k:
                        byD.setdefault(row["D"], []).append(row["acc"])
            lines.append(f"{k[1]:>5s} {k[0]:>12s} {k[2]:3d}  {np.mean([v for v in vals if v is not None]):6.3f}  "
                         + " ".join(f"{v:.3f}" if v is not None else "  -  " for v in vals).ljust(20)
                         + "  " + "  ".join(f"D{D} {np.mean(a):.3f}" for D, a in sorted(byD.items())))
    (out / "m2b_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--window", type=int, default=200, help="rolling-mean window (training steps)")
    args = ap.parse_args()
    runs = sorted([load_run(Path(d)) for d in args.runs], key=lambda r: r["seed"])
    if runs[0]["config"]["train"].get("resample_items"):
        SPLIT_LABEL.update(RESAMPLE_LABEL)
    out = Path(args.out) if args.out else runs[0]["dir"] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot_training(runs, out, args.window)
    plot_curriculum(runs, out)
    plot_eval(runs, out)
    plot_final(runs, out)
    report(runs, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
