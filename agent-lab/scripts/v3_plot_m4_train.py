"""Figures of the v3-M4 training runs (scripts/v3_m4_train.py). Plotting only: reads run directories, also of runs
that are still going (their evals.json is rewritten at every checkpoint).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_m4_train --runs <run dirs ...> [--ceiling <run of v3_m4_ceiling>] [--out <dir>]

Writes <first run>/figures/ (or --out):
    v3_m4_train.png    the periodic evaluations against the training step, one line per run, coloured by setting
                       (the run's tag without its seed): rows B1, B3, B4 and the six old rules; columns: the
                       training region, the training region's harder questions (B1: "me" on an empty site; B3, B4:
                       the questions that are not a shortcut), the test region. With --ceiling: grey lines for what
                       needs no r (the most frequent answer; the shortcut), from that run's baselines
    v3_m4_train.txt    per run: the last periodic evaluation and, when the run has finished, the final evaluation,
                       per rule pooled over the trained L
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from hpcpfc_lab.report import table  # noqa: E402
from scripts.v3_plot_m3 import AQUA, BLUE, INK, INK2, MUTED, ORANGE, VIOLET  # noqa: E402

NEW = ("B1", "B3", "B4")
HARD = {"B1": ("correct_empty", "n_empty", "'me' on an empty site"),
        "B3": ("correct_plain", "n_plain", "questions that are not a shortcut"),
        "B4": ("correct_plain", "n_plain", "questions that are not a shortcut")}
RULE_TITLE = {"B1": "B1: where is X from me", "B3": "B3: is X or Y nearer", "B4": "B4: which side of Y is X"}
SETTING_COLOR = [BLUE, AQUA, ORANGE, VIOLET]
SETTING_NAME = {"v3_m4_x32_all": "repeating r (x32), B1 + B3 + B4", "v3_m4_x32_b1": "repeating r (x32), B1 alone",
                "v3_m4_learned_all": "learned P_r (control), B1 + B3 + B4"}


def load_run(path) -> dict:
    d = Path(path)
    meta = json.loads((d / "run_meta.json").read_text())
    evals = json.loads((d / "evals.json").read_text()) if (d / "evals.json").exists() else []
    final = json.loads((d / "final_eval.json").read_text()) if (d / "final_eval.json").exists() else None
    setting = re.sub(r"^\d{8}-\d{6}_", "", re.sub(r"_s\d+$", "", d.name))
    cfg = meta["config"]
    return {"dir": d, "seed": int(meta["seed"]), "setting": setting, "rules": cfg["train"]["rules"],
            "lengths": cfg["train"]["lengths"], "evals": evals, "final": final}


def pooled(rows, rule, split, lengths, num="correct", den="n"):
    """Sum of num over sum of den for a rule (or several) on a split over the trained L; None without episodes."""
    rules = (rule,) if isinstance(rule, str) else tuple(rule)
    use = [r for r in rows if r["rule"] in rules and r["split"] == split and r["L"] in lengths and r.get(den)]
    n = sum(r[den] for r in use)
    return sum(r[num] for r in use) / n if n else None


def lowest(rows, rules, split, lengths):
    vals = [pooled(rows, r, split, lengths) for r in rules]
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


def series(run, fn):
    pts = [(e["step"], fn(e["rows"])) for e in run["evals"]]
    pts = [(s, v) for s, v in pts if v is not None]
    return [s for s, _ in pts], [v for _, v in pts]


def plot_training(runs: list, base: dict | None, out: Path):
    settings = list(dict.fromkeys(r["setting"] for r in runs))
    color = {s: SETTING_COLOR[i % len(SETTING_COLOR)] for i, s in enumerate(settings)}
    fig, axes = plt.subplots(4, 3, figsize=(13.5, 11.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.9, bottom=0.085, hspace=0.34, wspace=0.07)
    cols = (("train", None, "training region"), ("train", "hard", "training region: the harder questions"),
            ("test_region", None, "test region"))
    for i, rule in enumerate(NEW):
        for j, (split, kind, col_title) in enumerate(cols):
            ax = axes[i, j]
            for run in runs:
                if rule not in run["rules"]:
                    continue
                num, den = (HARD[rule][0], HARD[rule][1]) if kind else ("correct", "n")
                xs, ys = series(run, lambda rows: pooled(rows, rule, split, run["lengths"], num, den))
                ax.plot(xs, ys, color=color[run["setting"]], lw=1.5, alpha=0.9)
            if base and rule in base and kind is None:
                b = base[rule]["test" if split == "test_region" else "train"]
                for key, name in (("majority", "most frequent answer"), ("route_order", "later on the route = nearer"),
                                  ("heading", "stored heading")):
                    if key in b:
                        ax.axhline(b[key], color=MUTED, lw=1.0, zorder=1)
                        ax.text(0.995, b[key] + 0.012, f"no r: {name} {b[key]:.2f}", transform=ax.get_yaxis_transform(),
                                fontsize=7, color=INK2, ha="right", va="bottom")
            title = RULE_TITLE[rule] if j == 0 else ""
            sub = col_title if kind is None else f"training region, {HARD[rule][2]}"
            ax.set_title(f"{title}\n{sub}" if title else f"\n{sub}", fontsize=9)
    for j, split in ((0, "train"), (2, "test_region")):
        ax = axes[3, j]
        for run in runs:
            old = [r for r in run["rules"] if r not in NEW]
            xs, ys = series(run, lambda rows: lowest(rows, old, split, run["lengths"]))
            ax.plot(xs, ys, color=color[run["setting"]], lw=1.5, alpha=0.9)
        ax.set_title(("The six old rules: the lowest of them\n" if j == 0 else "\n")
                     + ("training region" if split == "train" else "test region"), fontsize=9)
    axes[3, 1].axis("off")
    axes[3, 1].legend(handles=[Line2D([], [], color=color[s], lw=2, label=SETTING_NAME.get(s, s)) for s in settings],
                      loc="center", fontsize=9, title="one line per seed", title_fontsize=8.5)
    for ax in axes.ravel():
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    for ax in list(axes[3, (0, 2)]) + [axes[2, 1]]:
        ax.set_xlabel("training step")
        ax.tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("episodes right")
    done = sum(r["final"] is not None for r in runs)
    fig.suptitle(f"v3-M4: B1, B3, B4 added to the trained PFC of v3-M3; periodic evaluations (PFC's own run), pooled "
                 f"over L {runs[0]['lengths']}", x=0.01, ha="left", fontsize=10.5, fontweight="bold", y=0.985)
    fig.text(0.01, 0.955, f"{len(runs)} runs, {done} finished. Each point: {64} episodes per (rule, L) and region.",
             fontsize=8.2, color=INK2)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "v3_m4_train.png", dpi=150)
    plt.close(fig)


def report(runs: list) -> str:
    out = []
    for kind in ("last periodic evaluation", "final evaluation"):
        body = []
        for run in runs:
            if kind.startswith("final"):
                if run["final"] is None:
                    continue
                rows, step = run["final"]["rows"], f"{run['final']['step']} ({run['final']['stop']})"
            else:
                if not run["evals"]:
                    continue
                rows, step = run["evals"][-1]["rows"], str(run["evals"][-1]["step"])
            old = [r for r in run["rules"] if r not in NEW]
            f = lambda v: "-" if v is None else f"{v:.3f}"
            for split in ("train", "test_region"):
                cells = [run["setting"], str(run["seed"]), step, split, f(lowest(rows, old, split, run["lengths"]))]
                for rule in NEW:
                    cells.append(f(pooled(rows, rule, split, run["lengths"])) if rule in run["rules"] else "-")
                    cells.append(f(pooled(rows, rule, split, run["lengths"], HARD[rule][0], HARD[rule][1]))
                                 if rule in run["rules"] else "-")
                body.append(cells)
        if body:
            out += [f"== {kind}: strict episode accuracy pooled over the trained L; 'old' = the lowest of the six old "
                    f"rules; 'empty' = 'me' on an empty site; 'plain' = questions that are not a shortcut",
                    table(["setting", "seed", "step", "split", "old", "B1", "B1 empty", "B3", "B3 plain", "B4",
                           "B4 plain"], body), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run directories of scripts/v3_m4_train.py")
    ap.add_argument("--ceiling", default=None, help="run of scripts/v3_m4_ceiling.py: its no-r baselines are drawn")
    ap.add_argument("--out", default=None, help="default: <first run>/figures")
    args = ap.parse_args()
    runs = [load_run(p) for p in args.runs]
    base = json.loads((Path(args.ceiling) / "results.json").read_text())["baselines"] if args.ceiling else None
    out = Path(args.out) if args.out else runs[0]["dir"] / "figures"
    plot_training(runs, base, out)
    text = report(runs)
    (out / "v3_m4_train.txt").write_text(text + "\n")
    print(text)
    print(f"figures: {out}")


if __name__ == "__main__":
    main()
