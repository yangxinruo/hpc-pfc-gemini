"""Stage C, working-memory variant: figures (no simulation here).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_wm_plot --out <dir> \
        --evals "v3-M3, cue every step=<reeval run>,<reeval run>,<reeval run>" \
                "v3-M3, cue first step only=<run>,<run>,<run>" \
        [--diag <run dir of scripts/v3_wm_diag.py>] [--split train]

--evals: one series per argument, "label=run,run,...": runs with a final_eval.json (scripts/v3_m3_train.py,
scripts/v3_m3_reeval.py); one run per seed. Figure acc_by_L.png: strict accuracy on the split per rule and L (all
delays pooled), seeds as dots, their mean as the line.
--diag: figures from scripts/v3_wm_diag.py's diag.json (every run and cue setting in it; the series are
"<run label> / cue <setting>"):
    on_track.png    fraction of episodes still on the controller's track vs steps since the cue, per rule
                    (training lengths and L = 12 pooled; seeds pooled)
    deviations.png  kind of the first deviation per rule and cue setting (fraction of all episodes)
--labels: names for the diag runs, "run name=label" (default: the run directory's name).
--curves: one series per argument, "label=run,run,...": training runs of scripts/v3_m3_train.py (their evals.json; an
annealing run holds its source run's evaluations too). Figure learning.png: the periodic evaluation's accuracy on the
training split, averaged over the training lengths, per rule, against the training step; one line per run.
A series label may start with "N:" (N = 1 .. 6) to fix its palette slot, so a condition keeps its colour across
figures (default: the order of the arguments).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hpcpfc_lab.tasks.route import RULES
from hpcpfc_lab.tasks.route_cue_diag import KINDS, survival

# reference palette (dataviz skill), categorical slots in fixed order; validated light (adjacent pairs)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
KIND_COLORS = dict(zip(KINDS[1:], SERIES))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def acc_by_L(rows: list[dict], split: str) -> dict:
    """{rule: {L: acc}} over all delays of the split."""
    tot = {}
    for r in rows:
        if r["split"] != split:
            continue
        n, c = tot.setdefault((r["rule"], r["L"]), [0, 0])
        tot[(r["rule"], r["L"])] = [n + r["n"], c + r["correct"]]
    out = {}
    for (rule, L), (n, c) in tot.items():
        out.setdefault(rule, {})[L] = c / n
    return out


def slot_label(s: str, default: int) -> tuple[int, str]:
    """("N:label" or "label") -> (palette index, label)."""
    head, _, rest = s.partition(":")
    if rest and head.isdigit() and 1 <= int(head) <= len(SERIES):
        return int(head) - 1, rest
    return default, s


def parse_series(args: list[str]) -> list[tuple[int, str, list[Path]]]:
    out = []
    for i, s in enumerate(args):
        label, runs = s.split("=", 1)
        si, label = slot_label(label, i)
        out.append((si, label, [Path(r).expanduser() for r in runs.split(",")]))
    return out


def plot_curves(series, out: Path, lengths=(2, 3, 4, 6, 8)):
    fig, axes = plt.subplots(1, len(RULES), figsize=(2.4 * len(RULES), 2.8), sharey=True)
    for si, label, runs in series:
        for ri, run in enumerate(runs):
            evals = json.loads((run / "evals.json").read_text())
            steps, acc = [], {rule: [] for rule in RULES}
            for ev in evals:
                tot = {}
                for r in ev["rows"]:
                    if r["split"] == "train" and r["L"] in lengths:
                        n, c = tot.get(r["rule"], (0, 0))
                        tot[r["rule"]] = (n + r["n"], c + r["correct"])
                steps.append(ev["step"])
                for rule in RULES:
                    n, c = tot.get(rule, (0, 0))
                    acc[rule].append(c / n if n else np.nan)
            for ax, rule in zip(axes, RULES):
                ax.plot(np.array(steps) / 1000, acc[rule], color=SERIES[si], lw=1.2, alpha=0.85,
                        label=label if (rule == RULES[0] and ri == 0) else None)
    for ax, rule in zip(axes, RULES):
        style(ax)
        ax.set_title(rule, color=INK, fontsize=10)
        ax.set_xlabel("training step (thousands)", color=INK2, fontsize=8)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel(f"accuracy, train split, L {lengths[0]}-{lengths[-1]}", color=INK2, fontsize=8)
    fig.legend(loc="upper center", ncol=len(series), frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_acc(series: list[tuple[int, str, list[Path]]], split: str, out: Path):
    fig, axes = plt.subplots(1, len(RULES), figsize=(2.4 * len(RULES), 2.8), sharey=True)
    for si, label, runs in series:
        per_seed = [acc_by_L(json.loads((r / "final_eval.json").read_text())["rows"], split) for r in runs]
        for ax, rule in zip(axes, RULES):
            Ls = sorted(per_seed[0][rule])
            vals = np.array([[s[rule][L] for L in Ls] for s in per_seed])
            x = np.arange(len(Ls)) + (si - 1.5) * 0.06
            for v in vals:
                ax.scatter(x, v, s=10, color=SERIES[si], alpha=0.45, lw=0, marker=MARKERS[si])
            ax.plot(x, vals.mean(axis=0), color=SERIES[si], lw=2, marker=MARKERS[si], ms=4,
                    label=label if rule == RULES[0] else None)
            ax.set_xticks(np.arange(len(Ls)), [str(L) for L in Ls])
    for ax, rule in zip(axes, RULES):
        style(ax)
        ax.set_title(rule, color=INK, fontsize=10)
        ax.set_xlabel("L (12 untrained)", color=INK2, fontsize=8)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel(f"strict accuracy ({split} split)", color=INK2, fontsize=8)
    fig.legend(loc="upper center", ncol=len(series), frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def diag_series(diag: dict, names: dict) -> dict:
    """{series label: {rule: per-episode dict of lists, every L and seed concatenated}}."""
    out = {}
    for r in diag["runs"]:
        name = names.get(r["run"], r["run"])
        for tag, res in r["cue"].items():
            lab = f"{name}, cue " + ("on every query step" if tag == "none" else
                                     "on the first query step only" if tag == "1" else f"on the first {tag} query steps")
            d = out.setdefault(lab, {})
            for rule in RULES:
                e = d.setdefault(rule, {"since_cue": [], "kind": [], "correct": []})
                for L, v in res[rule].items():
                    for k in e:
                        e[k].extend(v[k])
    return out


def group_by_label(diag: dict, names: dict) -> dict:
    return diag_series(diag, {r["run"]: names.get(r["run"], names.get("*", "model")) for r in diag["runs"]})


def plot_on_track(ser: dict, out: Path, horizon: int = 110):
    fig, axes = plt.subplots(1, len(RULES), figsize=(2.4 * len(RULES), 2.8), sharey=True)
    for si, (label, d) in enumerate(ser.items()):
        for ax, rule in zip(axes, RULES):
            s = survival(np.array(d[rule]["since_cue"]), horizon)
            ax.plot(np.arange(horizon + 1), s, color=SERIES[si], lw=2, label=label if rule == RULES[0] else None)
    for ax, rule in zip(axes, RULES):
        style(ax)
        ax.set_title(rule, color=INK, fontsize=10)
        ax.set_xlabel("steps since the cue", color=INK2, fontsize=8)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("episodes still on the track", color=INK2, fontsize=8)
    fig.legend(loc="upper center", ncol=2 if len(ser) == 4 else min(len(ser), 3), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_kinds(ser: dict, out: Path):
    labels = list(ser)
    fig, axes = plt.subplots(1, len(RULES), figsize=(2.4 * len(RULES), 3.2), sharey=True)
    for ax, rule in zip(axes, RULES):
        bottom = np.zeros(len(labels))
        for kind in KINDS[1:]:
            frac = np.array([np.mean(np.array(ser[l][rule]["kind"]) == kind) for l in labels])
            ax.bar(np.arange(len(labels)), frac, bottom=bottom, color=KIND_COLORS[kind], width=0.7,
                   edgecolor="white", lw=1.0, label=kind if rule == RULES[0] else None)
            bottom += frac
        style(ax)
        ax.set_title(rule, color=INK, fontsize=10)
        ax.set_xticks(np.arange(len(labels)), [f"({i + 1})" for i in range(len(labels))])
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel("episodes off the track, by first deviation", color=INK2, fontsize=8)
    fig.legend(loc="upper center", ncol=len(KINDS) - 1, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.01, "   ".join(f"({i + 1}) {l}" for i, l in enumerate(labels)), ha="center", fontsize=7,
             color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory for the figures")
    ap.add_argument("--evals", nargs="*", default=[], help='"label=run,run,..." per series')
    ap.add_argument("--split", default="train")
    ap.add_argument("--diag", nargs="*", default=[], help="run directories of scripts/v3_wm_diag.py")
    ap.add_argument("--labels", nargs="*", default=[], help='"run name=label" for the diag runs ("*=label": all)')
    ap.add_argument("--curves", nargs="*", default=[], help='"label=run,run,..." per series (training runs)')
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if args.evals:
        plot_acc(parse_series(args.evals), args.split, out / "acc_by_L.png")
    if args.curves:
        plot_curves(parse_series(args.curves), out / "learning.png")
    if args.diag:
        names = dict(s.split("=", 1) for s in args.labels)
        ser = {}
        for d in args.diag:
            ser.update(group_by_label(json.loads((Path(d).expanduser() / "diag.json").read_text()), names))
        plot_on_track(ser, out / "on_track.png")
        plot_kinds(ser, out / "deviations.png")
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
