"""Figures of scripts/v11_m2b_stop_diag.py (no simulation): when trained PFCs stop walking.

    a1_stop_over_training.png  A1 at L = 24 over one run's checkpoints (--timeline-run and its reruns): the stop
                               margin by query step while only L <= 4 is trained and as longer L enter training,
                               where PFC stops, and the run's periodic A1 / A3 accuracy
    a3_stop_by_k.png           A3 at L = 24 from final checkpoints: the stop margin by k (first run) and the moves
                               until the first stop vs k (every run)
    a1_controls.png            A1 at L = 16 and 24 over training, the timeline run vs --controls (periodic
                               evaluation), and the controls' stop margin at their final checkpoint

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m2b_stop --results <stop_diag run dir> --timeline-run <run dir> \\
        [--controls <run dirs>] [--out <dir>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hpcpfc_lab.tasks.stop_diag import run_family  # noqa: E402
from scripts.v11_plot_m2b import (GRID, MUTED, SERIES, SURFACE, TEXT_2, acc_table, load_run,  # noqa: E402
                                  style, widen_steps)

# sequential ramps (dataviz reference palette): blue by training step, orange for k beyond the trained range
BLUES = ["#c3dcf8", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
ORANGES = ["#e8a27f", "#eb6834", "#b8461a", "#6e2508"]
L_A1 = 24


def _legend(ax, **kw):
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT_2, **kw)


def _margin_axes(ax, title, L):
    ax.axhline(0, color=MUTED, lw=1, ls=":")
    ax.axvline(L + 2, color=MUTED, lw=1, ls="--")
    ax.text(L + 1.6, 6, "END is read\n(q = L + 2)", ha="right", va="bottom", fontsize=8.5, color=TEXT_2)
    ax.set_ylim(-22, 16)
    style(ax, "query step q", "logit(stay) - logit(+x), median", title + "; walks while < 0")


def run_label(run) -> str:
    """Short name of a training run: its rules, and whether L is widened or stays at the first level."""
    rules = run["config"]["train"]["rules"]
    levels = run["config"]["curriculum"]["levels"]
    fixed = f"L <= {max(levels[0])} only" if len(levels) == 1 else "L curriculum"
    return f"{' + '.join(rules)}, {fixed}"


def _label(r, with_L=True):
    return f"step {r['step']}" + (f" (trained L <= {r['trained_L']})" if with_L else "")


def plot_a1_timeline(a1, timeline, out: Path):
    fam = run_family(timeline["config"], timeline["seed"])
    rows = sorted([r for r in a1 if r["family"] == fam and r["L"] == L_A1], key=lambda r: r["step"])
    if not rows:
        print("no A1 rows of the timeline run's family; skipping a1_stop_over_training.png")
        return
    first = min(r["trained_L"] for r in rows)
    early = [r for r in rows if r["trained_L"] == first][-5:]
    later = early[-1:] + [r for r in rows if r["trained_L"] > first][-4:]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4), facecolor=SURFACE)
    axes = axes.ravel()
    for ax, group, title, with_L in ((axes[0], early, f"learn, then lose (trained L <= {first} throughout)", False),
                                     (axes[1], later, "relearn as longer L enter training", True)):
        for i, r in enumerate(group):
            m = r["margin_median"]
            ax.plot(np.arange(len(m)), m, color=BLUES[i], lw=2, label=_label(r, with_L))
        _margin_axes(ax, title, L_A1)
        _legend(ax, loc="upper left")
    ax = axes[2]
    jitter = np.random.default_rng(0)
    for r in rows:
        mv = np.asarray(r["first_stop"])
        ax.scatter(r["step"] + jitter.uniform(-60, 60, len(mv)), mv, s=9, color=SERIES[0], alpha=0.35, lw=0)
        ax.plot([r["step"]], [np.median(mv)], marker="o", ms=7, color=SERIES[0], mec=SURFACE, mew=1.5, zorder=3)
    levels = timeline["config"]["curriculum"]["levels"]
    steps = [0] + [s for s, ev, _ in widen_steps(timeline) if ev == "widen"]
    needed = [max(L for lv in levels[:i + 1] for L in lv) + 1 for i in range(len(steps))]
    end = max(r["step"] for r in rows) + 250
    ax.step(steps + [end], needed + needed[-1:], where="post", color=SERIES[1], lw=1.6,
            label="moves needed at the longest trained L")
    ax.axhline(L_A1 + 1, color=MUTED, lw=1, ls="--", label=f"moves needed at L = {L_A1}")
    ax.set_ylim(0, L_A1 + 3)
    style(ax, "training step", f"+x moves until the first stop (A1, L = {L_A1})",
          "where PFC stops (dots: episodes; circle: median)")
    _legend(ax, loc="lower right")
    ax = axes[3]
    conds = [("A1", 24, "o"), ("A1", 16, "s")]
    if "A3" in timeline["config"]["train"]["rules"]:
        conds += [("A3", 4, "^"), ("A3", 8, "D")]
    for i, (rule, L, mk) in enumerate(conds):
        pts = [(ev["step"], acc_table(ev["rows"]).get(("train", rule, L))) for ev in timeline["evals"]]
        pts = [(s, a) for s, a in pts if a is not None and s <= end]
        ax.plot(*zip(*pts), color=SERIES[i], lw=1.5, marker=mk, ms=3.5, label=f"{rule}, L = {L}")
    for s in steps[1:]:
        ax.axvline(s, color=MUTED, lw=0.8, ls=":")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "training step", "episode accuracy (periodic evaluation)",
          "same run, training split (dotted: a longer L enters training)")
    _legend(ax, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "a1_stop_over_training.png", dpi=140)
    plt.close(fig)


def plot_a3(a3, out: Path, show=(2, 5, 8, 10, 12, 14, 18)):
    if not a3:
        return
    runs = list(dict.fromkeys(r["run"] for r in a3))
    L = a3[0]["L"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), facecolor=SURFACE)
    ax = axes[0]
    first = {r["k"]: r for r in a3 if r["run"] == runs[0]}
    n_tr = sum(k <= 8 for k in show)
    cols = BLUES[-n_tr:] + ORANGES
    for i, k in enumerate(show):
        if k in first:
            m = first[k]["margin_median"]
            ax.plot(np.arange(len(m)), m, color=cols[i], lw=2, label=f"k = {k}" + (" (trained)" if k <= 8 else ""))
    ax.axhline(0, color=MUTED, lw=1, ls=":")
    ax.set_ylim(-33, 24)
    v0 = "resample_items" if first[min(first)]["resample_items"] else "mask_unseen_items"
    style(ax, "query step q", "logit(stay) - logit(+x), median",
          f"A3, L = {L}, {v0} seed {first[min(first)]['seed']}: stop margin by k (walks while < 0)")
    _legend(ax, loc="upper center", ncol=4)
    ax = axes[1]
    variant = {run: "resample_items" if next(r for r in a3 if r["run"] == run)["resample_items"]
               else "mask_unseen_items" for run in runs}
    count = {v: list(variant.values()).count(v) for v in set(variant.values())}
    seen = set()
    for run in runs:
        rs = sorted((r for r in a3 if r["run"] == run), key=lambda r: r["k"])
        v = variant[run]
        lab = None if v in seen else f"{v} ({count[v]} seeds)"
        seen.add(v)
        ax.plot([r["k"] for r in rs], [r["first_stop_median"] for r in rs], color=SERIES[v == "resample_items"],
                lw=1.4, marker="o", ms=3.5, alpha=0.85, label=lab)
    ax.plot([0, L], [0, L], color=MUTED, lw=1, ls=":", label="moves = k (correct)")
    ax.axvspan(0.5, 8.5, color=GRID, alpha=0.6, lw=0)
    ax.text(4.5, L + 2, "trained k", ha="center", fontsize=8.5, color=TEXT_2)
    ax.axhline(L + 1, color=MUTED, lw=1, ls="--")
    ax.text(L, L + 1.4, "END (slot L + 1)", ha="right", fontsize=8.5, color=TEXT_2)
    t_max = max(max(r["first_stop"]) for r in a3)
    ax.text(L, t_max + 0.6, f"{t_max} = walks on every remaining step (never stops)", ha="right", fontsize=8.5,
            color=TEXT_2, va="bottom")
    ax.set_ylim(0, t_max + 3)
    style(ax, "k", "+x moves until the first stop (median)", f"A3, L = {L}: moves vs k, final checkpoints")
    _legend(ax, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "a3_stop_by_k.png", dpi=140)
    plt.close(fig)


def plot_controls(a1, timeline, controls, out: Path):
    if not controls:
        return
    runs = [(run_label(r), r) for r in [timeline] + controls]
    end = max(c["evals"][-1]["step"] for _, c in runs[1:]) + 250
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), facecolor=SURFACE)
    for ai, L in enumerate((L_A1, 16)):
        ax = axes[ai]
        for i, (name, run) in enumerate(runs):
            pts = [(ev["step"], acc_table(ev["rows"]).get(("train", "A1", L))) for ev in run["evals"]]
            pts = [(s, a) for s, a in pts if a is not None and s <= end]
            ax.plot(*zip(*pts), color=SERIES[i], lw=1.5, marker="os^D"[i % 4], ms=3.5, label=name)
        ax.set_ylim(-0.02, 1.02)
        style(ax, "training step", "episode accuracy (periodic evaluation)",
              f"A1, L = {L}, training split, seed {timeline['seed']}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.34, 1.0), ncol=len(runs), frameon=False,
               fontsize=9, labelcolor=TEXT_2)
    ax = axes[2]
    for i, (name, run) in enumerate(runs[1:], start=1):
        fam = run_family(run["config"], run["seed"])
        rs = [r for r in a1 if r["family"] == fam and r["L"] == L_A1 and r["checkpoint"] == "final.pt"]
        for r in rs:
            m = r["margin_median"]
            ax.plot(np.arange(len(m)), m, color=SERIES[i], lw=2, label=f"{name}, step {r['step']}")
    fam = run_family(timeline["config"], timeline["seed"])
    ref = sorted((r for r in a1 if r["family"] == fam and r["L"] == L_A1
                  and r["trained_L"] == max(timeline["config"]["curriculum"]["levels"][0])), key=lambda r: r["step"])
    if ref:
        r = ref[-1]
        ax.plot(np.arange(len(r["margin_median"])), r["margin_median"], color=SERIES[0], lw=2,
                label=f"{runs[0][0]}, step {r['step']} (trained L <= {r['trained_L']})")
    _margin_axes(ax, f"A1, L = {L_A1}: stop margin", L_A1)
    _legend(ax, loc="upper left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "a1_controls.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="run directory of scripts/v11_m2b_stop_diag.py")
    ap.add_argument("--timeline-run", required=True)
    ap.add_argument("--controls", nargs="*", default=[])
    ap.add_argument("--out", default=None, help="default: <results>/figures")
    args = ap.parse_args()
    res = json.loads((Path(args.results) / "results.json").read_text())
    out = Path(args.out) if args.out else Path(args.results) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    timeline = load_run(Path(args.timeline_run))
    plot_a1_timeline(res["a1"], timeline, out)
    plot_a3(res["a3"], out)
    plot_controls(res["a1"], timeline, [load_run(Path(c)) for c in args.controls], out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
