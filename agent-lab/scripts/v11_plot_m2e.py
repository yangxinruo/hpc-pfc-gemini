"""Figures and a summary table for M2e training runs (A4 by REINFORCE on top of M2c; reads history.json, evals.json,
final_eval.json and the source M2c runs' final_eval.json; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m2e --runs <run dirs> [--out <dir>] [--window 100]

Writes into --out (default <first run>/figures/):
    m2e_training.png  A4's batch reward, command / cue entropy on A4, the answer and auxiliary losses, gradient norm
                      (rolling means)
    m2e_eval.png      periodic evaluation: accuracy vs step for L in {4, 8, 16, 24}, per rule (A4 first) and split
    m2e_a4_steps.png  periodic evaluation, A4 only: what PFC does (strategy fractions, steps used, jumps) vs step,
                      training and test region
    m2e_final.png     final evaluation: A4 accuracy vs L per split; A4 steps used vs L and vs the slot distance of
                      X and Y; A4 strategies per L; the other rules' final accuracy minus M2c's
    m2e_report.txt    per-seed steps and stop; final accuracy per (rule, split, L); A4 by strategy, steps
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter  # noqa: E402

from scripts.v11_plot_m2b import (MARKERS, MUTED, RAMP4, RESAMPLE_LABEL, SERIES, SPLIT_LABEL, SURFACE,  # noqa: E402
                                  TEXT_2, acc_table, load_run, rolling, style)
from hpcpfc_lab.paths import runs_root  # noqa: E402

RULES = ("A4", "A1", "A2", "A3", "A5")
OLD_RULES = ("A1", "A2", "A3", "A5")
RULE_TITLE = {"A1": "A1 forward replay", "A2": "A2 item after X", "A3": "A3 k-th item", "A4": "A4 X or Y first",
              "A5": "A5 backward replay"}
STRATEGIES = ("compare", "scan_x", "scan_y", "scan_begin", "other")       # tasks.reinforce.STRATEGIES
# per-episode records (final evaluation) also split "other" into episodes without any jump and the rest
DETAIL = ("compare", "scan_x", "scan_y", "scan_begin", "no_jump", "other")
DETAIL_COLOR = SERIES[:5] + [MUTED]        # "other" in the muted neutral
DETAIL_MARKER = MARKERS[:5] + ["P"]
STRATEGY_LABEL = {"compare": "compare (jump to X and to Y)", "scan_x": "scan from X (+x)",
                  "scan_y": "scan from Y (+x)", "scan_begin": "scan from BEGIN (+x)",
                  "no_jump": "no jump (PFC's own memory)", "other": "other"}
SPLIT_LABEL.update(RESAMPLE_LABEL)
FINAL_SPLITS = ("train", "test_region", "test_items", "test_both")


def source_final(run) -> dict | None:
    """Final evaluation of the M2c run this run started from, looked up by name under $HPC_PFC_RUNS/lab (so runs
    copied back from another machine find it too), else at the recorded checkpoint path."""
    init = json.loads((run["dir"] / "run_meta.json").read_text()).get("init")
    if not init:
        return None
    for p in (runs_root() / "lab" / init["source_run"] / "final_eval.json",
              Path(init["checkpoint"]).parent.parent / "final_eval.json"):
        if p.exists():
            return json.loads(p.read_text())
    return None


def _legend(ax, fontsize=8.5, **kw):
    ax.legend(frameon=False, fontsize=fontsize, labelcolor=TEXT_2, **kw)


def stop_info(run) -> tuple:
    """(step at which the criterion first held `patience` times in a row or None, steps trained, stop reason)."""
    passed = next((ev["step"] for ev in run["evals"] if (ev.get("curriculum") or {}).get("event") == "last_passed"),
                  None)
    stop = (run["final"] or {}).get("stop")
    return passed, len(run["history"]["step"]), stop


def _log_y(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_training(runs, out: Path, window: int):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), facecolor=SURFACE)
    ax = axes[0, 0]
    for j, run in enumerate(runs):
        x, y = rolling(run["history"]["rl_reward"], window)
        ax.plot(x, y, color=SERIES[j], lw=1.6, label=f"seed {run['seed']}")
        passed, _, _ = stop_info(run)
        if passed is not None:
            ax.plot([passed], [0.05], marker="*", ms=13, color=SERIES[j], mec=SURFACE, mew=1.2, zorder=5)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":", label="chance")
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "training step", "reward (answer right)", f"A4 reward, sampled (rolling {window}; star: criterion)")
    _legend(ax, loc="lower right")
    ax = axes[0, 1]
    for j, run in enumerate(runs):
        for key, ls in (("entropy_cmd", "-"), ("entropy_cue", "--")):
            x, y = rolling(run["history"][key], window)
            ax.plot(x, y, color=SERIES[j], lw=1.4, ls=ls,
                    label=f"seed {run['seed']} {'command' if key == 'entropy_cmd' else 'cue (where it matters)'}")
    style(ax, "training step", "entropy (nats, mean over query steps)", "A4 entropy of PFC's choices")
    _legend(ax, ncol=2, fontsize=7.5)
    ax = axes[0, 2]
    for j, run in enumerate(runs):
        x, y = rolling(run["history"]["answer"], window)
        ax.plot(x, y, color=SERIES[j], lw=1.6, label=f"seed {run['seed']}")
    _log_y(ax)
    style(ax, "training step", "answer CE", f"answer CE, all rules (rolling {window})")
    for i, (term, label) in enumerate((("cmd", "command CE (aux, A1 A2 A3 A5)"), ("cue", "cue CE (aux)"))):
        ax = axes[1, i]
        for j, run in enumerate(runs):
            x, y = rolling(run["history"][term], window)
            ax.plot(x, y, color=SERIES[j], lw=1.6, label=f"seed {run['seed']}")
        _log_y(ax)
        style(ax, "training step", label, f"{label} (rolling {window})")
    ax = axes[1, 2]
    for j, run in enumerate(runs):
        g = np.asarray(run["history"]["grad_norm"], dtype=float)
        ax.plot(np.arange(len(g)), g, color=SERIES[j], lw=0.6, alpha=0.7, label=f"seed {run['seed']}")
    ax.axhline(1.0, color=MUTED, lw=1, ls="--", label="clip 1.0")
    _log_y(ax)
    style(ax, "training step", "|grad| before clipping", "gradient norm per step")
    _legend(ax, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "m2e_training.png", dpi=140)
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
    fig, axes = plt.subplots(len(RULES), 3, figsize=(15, 3.1 * len(RULES)), facecolor=SURFACE, sharey=True,
                             sharex=True)
    for ri, rule in enumerate(RULES):
        for si, split in enumerate(splits):
            ax = axes[ri, si]
            for li, L in enumerate(lengths):
                xs, ys = _per_step(runs, split, rule, L)
                if xs:
                    ax.plot(xs, ys, color=RAMP4[li], lw=1.6, marker=MARKERS[li], ms=3, label=f"L = {L}")
            ax.axhline(0.9, color=MUTED, lw=1, ls="--")
            if rule == "A4":
                ax.axhline(0.5, color=MUTED, lw=1, ls=":")
            ax.set_ylim(-0.02, 1.02)
            style(ax, "training step" if ri == len(RULES) - 1 else "", "episode accuracy" if si == 0 else "",
                  f"{RULE_TITLE[rule]}: {SPLIT_LABEL[split]}")
    _legend(axes[0, 0], loc="lower right")
    fig.suptitle(f"periodic evaluation (mean of {len(runs)} seeds; dotted: A4 chance)", color=TEXT_2, x=0.01,
                 ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "m2e_eval.png", dpi=140)
    plt.close(fig)


def _a4_summary(ev, split, L=None) -> dict | None:
    """Pooled A4 trajectory summary of one evaluation (over D, and over L if L is None)."""
    rows = [r for r in ev["rows"] if r["rule"] == "A4" and r["split"] == split and (L is None or r["L"] == L)
            and "a4" in r]
    if not rows:
        return None
    n = sum(r["a4"]["n"] for r in rows)
    mean = lambda k: sum(r["a4"][k] * r["a4"]["n"] for r in rows) / n
    return {"n": n, **{k: mean(k) for k in ("mean_n_jumps", "mean_last_active", "mean_n_plus_x")},
            "strategy": {s: sum(r["a4"]["strategy"][s] * r["a4"]["n"] for r in rows) / n for s in STRATEGIES}}


def plot_a4_steps(runs, out: Path, lengths=(4, 8, 16, 24)):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), facecolor=SURFACE, sharex=True)
    for si, split in enumerate(("train", "test_region")):
        ax = axes[si, 0]
        for k, s in enumerate(STRATEGIES):
            per = {}
            for run in runs:
                for ev in run["evals"]:
                    sm = _a4_summary(ev, split)
                    if sm:
                        per.setdefault(ev["step"], []).append(sm["strategy"][s])
            xs = sorted(per)
            ax.plot(xs, [np.mean(per[x]) for x in xs], color=SERIES[k], lw=1.6, marker=MARKERS[k], ms=3,
                    label=STRATEGY_LABEL[s])
        ax.set_ylim(-0.02, 1.02)
        style(ax, "training step" if si else "", "fraction of episodes",
              f"A4 strategies, {SPLIT_LABEL[split]} (all L)")
        for col, key, label in ((1, "mean_last_active", "query steps PFC uses"), (2, "mean_n_jumps", "jumps")):
            ax = axes[si, col]
            for li, L in enumerate(lengths):
                per = {}
                for run in runs:
                    for ev in run["evals"]:
                        sm = _a4_summary(ev, split, L)
                        if sm:
                            per.setdefault(ev["step"], []).append(sm[key])
                xs = sorted(per)
                ax.plot(xs, [np.mean(per[x]) for x in xs], color=RAMP4[li], lw=1.6, marker=MARKERS[li], ms=3,
                        label=f"L = {L} (T_q = {L + 7})")
            style(ax, "training step" if si else "", label, f"A4 {label}, {SPLIT_LABEL[split]}")
    _legend(axes[0, 0], fontsize=7.5)
    _legend(axes[0, 1], fontsize=7.5)
    fig.suptitle(f"A4 in the periodic evaluations, greedy choices (mean of {len(runs)} seeds)", color=TEXT_2, x=0.01,
                 ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "m2e_a4_steps.png", dpi=140)
    plt.close(fig)


def _final_acc(finals, rule, L, split):
    accs = [acc_table(f["rows"]).get((split, rule, L)) for f in finals]
    return [a for a in accs if a is not None]


def _a4_episodes(finals, split, L=None) -> dict:
    """Per-episode A4 records of the final evaluations pooled over seeds and D (and L if None)."""
    out = {k: [] for k in ("L", "x_slot", "y_slot", "ok", "last_active", "n_jumps", "strategy")}
    for f in finals:
        for r in f["rows"]:
            if r["rule"] != "A4" or r["split"] != split or (L is not None and r["L"] != L) or "traj" not in r:
                continue
            out["L"] += [r["L"]] * len(r["ok"])
            for k in ("x_slot", "y_slot", "ok"):
                out[k] += r[k]
            for k in ("last_active", "n_jumps", "strategy"):
                out[k] += r["traj"][k]
    e = {k: np.asarray(v) for k, v in out.items()}
    if len(e["strategy"]):          # index into DETAIL: "other" without any jump becomes "no_jump"
        name = np.asarray(STRATEGIES)[e["strategy"]]
        name = np.where((name == "other") & (e["n_jumps"] == 0), "no_jump", name)
        e["strategy"] = np.array([DETAIL.index(n) for n in name])
    return e


def plot_final(runs, out: Path):
    finals = [r["final"] for r in runs if r["final"]]
    lengths = sorted({r["L"] for f in finals for r in f["rows"] if r["rule"] == "A4"})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), facecolor=SURFACE)
    ax = axes[0, 0]
    for si, split in enumerate(FINAL_SPLITS):
        Ls = [L for L in lengths if _final_acc(finals, "A4", L, split)]
        ax.plot(Ls, [np.mean(_final_acc(finals, "A4", L, split)) for L in Ls], color=SERIES[si], lw=1.8,
                marker=MARKERS[si], ms=5, label=SPLIT_LABEL[split])
        for L in Ls:
            a = _final_acc(finals, "A4", L, split)
            ax.scatter([L] * len(a), a, s=10, color=SERIES[si], alpha=0.5, zorder=3)
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, [str(L) for L in lengths])
    ax.set_ylim(-0.02, 1.02)
    style(ax, "L", "episode accuracy", f"A4 final accuracy (seed mean, seeds as dots; L = 24 untrained)")
    _legend(ax, loc="lower left", fontsize=7.5)

    ax = axes[0, 1]
    for si, split in enumerate(("train", "test_region")):
        for k, s in enumerate(DETAIL):
            fr = []
            for L in lengths:
                e = _a4_episodes(finals, split, L)
                fr.append(np.mean(e["strategy"] == k) if len(e["strategy"]) else np.nan)
            ax.plot(lengths, fr, color=DETAIL_COLOR[k], lw=1.6, ls="-" if si == 0 else "--", marker=DETAIL_MARKER[k], ms=4,
                    label=f"{STRATEGY_LABEL[s]}" if si == 0 else None)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, [str(L) for L in lengths])
    ax.set_ylim(-0.02, 1.02)
    style(ax, "L", "fraction of episodes", "A4 strategies (solid: training region, dashed: test region)")
    _legend(ax, fontsize=7.5)

    ax = axes[0, 2]
    for si, split in enumerate(("train", "test_region")):
        e = _a4_episodes(finals, split)
        if not len(e["L"]):
            continue
        Ls = sorted(set(e["L"].tolist()))
        ax.plot(Ls, [e["last_active"][e["L"] == L].mean() for L in Ls], color=SERIES[si], lw=1.8,
                marker=MARKERS[si], ms=5, label=f"{SPLIT_LABEL[split]}")
    ax.plot(lengths, [L + 7 for L in lengths], color=MUTED, lw=1, ls=":", label="T_q = L + 7 (all query steps)")
    ax.plot(lengths, [3] * len(lengths), color=MUTED, lw=1, ls="--", label="compare oracle (3)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, [str(L) for L in lengths])
    style(ax, "L", "query steps PFC uses", "A4 steps used vs L")
    _legend(ax, fontsize=7.5)

    ax = axes[1, 0]
    e = _a4_episodes(finals, "train", 16)
    if len(e["L"]):
        d = e["y_slot"] - e["x_slot"]
        ds = np.arange(d.min(), d.max() + 1)
        for k, s in enumerate(DETAIL):
            m = e["strategy"] == k
            if m.sum() < 20:
                continue
            xs = [x for x in ds if (m & (d == x)).sum() >= 5]
            ax.plot(xs, [e["last_active"][m & (d == x)].mean() for x in xs], color=DETAIL_COLOR[k], lw=1.4,
                    marker=DETAIL_MARKER[k], ms=3, label=f"{STRATEGY_LABEL[s]} ({m.mean():.2f})")
    ax.axvline(0, color=MUTED, lw=1)
    style(ax, "slot of Y - slot of X  (> 0: X first)", "query steps PFC uses",
          "A4 steps vs the order distance (training region, L = 16)")
    _legend(ax, fontsize=7.5)

    ax = axes[1, 1]
    for si, split in enumerate(("train", "test_region")):
        e = _a4_episodes(finals, split)
        if not len(e["L"]):
            continue
        accs = [e["ok"][e["strategy"] == k].mean() if (e["strategy"] == k).sum() >= 20 else np.nan
                for k in range(len(DETAIL))]
        x = np.arange(len(DETAIL)) + (si - 0.5) * 0.36
        ax.bar(x, accs, width=0.34, color=SERIES[si], label=SPLIT_LABEL[split])
    ax.set_xticks(np.arange(len(DETAIL)), [d.replace('_', ' ') for d in DETAIL], fontsize=8)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    ax.set_ylim(0, 1.02)
    style(ax, "strategy", "accuracy", "A4 accuracy by strategy (>= 20 episodes; all L)")
    _legend(ax, loc="upper left", fontsize=7.5)

    ax = axes[1, 2]
    for ri, rule in enumerate(OLD_RULES):
        diffs = []
        for run in runs:
            src = source_final(run)
            if not run["final"] or not src:
                continue
            a, b = acc_table(run["final"]["rows"]), acc_table(src["rows"])
            diffs.append([a.get(("train", rule, L), np.nan) - b.get(("train", rule, L), np.nan) for L in lengths])
        if diffs:
            ax.plot(lengths, np.nanmean(diffs, axis=0), color=SERIES[ri], lw=1.6, marker=MARKERS[ri], ms=4,
                    label=RULE_TITLE[rule])
    ax.axhline(0, color=MUTED, lw=1)
    lim = max(0.02, max((abs(v) for line in ax.get_lines() for v in line.get_ydata() if np.isfinite(v)),
                        default=0.02) * 1.2)
    ax.set_ylim(-lim, lim)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, [str(L) for L in lengths])
    style(ax, "L", "M2e - M2c (episode accuracy)", "other rules, training split: M2e final minus M2c final")
    _legend(ax, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "m2e_final.png", dpi=140)
    plt.close(fig)


def report(runs, out: Path):
    lines = []
    for run in runs:
        passed, steps, stop = stop_info(run)
        sec = np.nanmean(run["history"]["sec"]) if run["history"]["sec"] else float("nan")
        lines.append(f"seed {run['seed']}: {run['dir'].name}: criterion held at {passed}, trained {steps} steps, "
                     f"stop {stop}, {sec:.2f} s / step")
    finals = [r["final"] for r in runs if r["final"]]
    if finals:
        lengths = sorted({r["L"] for f in finals for r in f["rows"]})
        lines.append("")
        lines.append("final accuracy, seed mean (min over seeds) per L")
        for rule in RULES:
            for split in ("train", "test_region", "test_items", "test_both", "k_extrap"):
                cells = []
                for L in lengths:
                    a = _final_acc(finals, rule, L, split)
                    cells.append(f"{np.mean(a):.3f} ({min(a):.3f})" if a else "-")
                if any(c != "-" for c in cells):
                    lines.append(f"  {rule} {split:12s} " + "  ".join(f"L{L}: {c}" for L, c in zip(lengths, cells)))
        lines.append("")
        for split in ("train", "test_region", "test_items", "test_both"):
            e = _a4_episodes(finals, split)
            if not len(e["L"]):
                continue
            parts = []
            for k, s in enumerate(DETAIL):
                m = e["strategy"] == k
                if m.any():
                    parts.append(f"{s} {m.mean():.3f} (acc {e['ok'][m].mean():.3f}, steps {e['last_active'][m].mean():.1f})")
            lines.append(f"A4 {split}: {len(e['L'])} episodes; " + "; ".join(parts))
    (out / "m2e_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--window", type=int, default=100)
    args = ap.parse_args()
    runs = [load_run(Path(d)) for d in args.runs]
    out = Path(args.out) if args.out else Path(args.runs[0]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot_training(runs, out, args.window)
    plot_eval(runs, out)
    plot_a4_steps(runs, out)
    if any(r["final"] for r in runs):
        plot_final(runs, out)
    report(runs, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
