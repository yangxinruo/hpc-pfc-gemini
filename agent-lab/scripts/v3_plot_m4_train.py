"""Figures of the v3-M4 training runs (scripts/v3_m4_train.py). Plotting only: reads run directories, also of runs
that are still going (their evals.json is rewritten at every checkpoint).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_m4_train --runs <run dirs ...> [--ceiling <run of v3_m4_ceiling>] [--out <dir>]
    .venv/bin/python -m scripts.v3_plot_m4_train --diag <run of v3_m4_train_diag> [--out <dir>]

Writes <first run>/figures/ (or --out):
    v3_m4_train.png    the periodic evaluations against the training step, one line per run, coloured by setting
                       (the run's tag without its seed): rows B1, B3, B4 and the six old rules; columns: the
                       training region, the training region's harder questions (B1: "me" on an empty site; B3, B4:
                       the questions that are not a shortcut), the test region. With --ceiling: grey lines for what
                       needs no r (the most frequent answer; the shortcut), from that run's baselines
    v3_m4_final.png    the final evaluations of the finished runs: a dot per seed, grouped by setting; columns B1,
                       B3, B4 and the lowest of the six old rules; rows: the training region, the test region
    v3_m4_train.txt    per run: the last periodic evaluation and, when the run has finished, the final evaluation,
                       per rule pooled over the trained L
--diag writes <diag run>/figures/ (or --out):
    v3_m4_train_diag.png   per rule, in the training region: top, the wrong episodes per 100 by the kind of run they
                           happened in (the run as scripted and the answer wrong / the answer too early / no answer /
                           other), a bar per run (in brackets: the wrong episodes per 100 in the test region); below,
                           the accuracy of the scripted runs against the question's geometry, a line per run coloured
                           by setting (B1: |dy| and |dx|, each its head; B3: the difference of the two distances, the
                           larger |dy|; B4: the difference of |dx| and |dy|, the distance of X and Y)
    v3_m4_train_diag_test.png   the same for the test region (in brackets: the training region)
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
PINK = "#d6409f"
# a colour and a line style per setting (the colour follows the setting, not its place in the list of runs); the two
# continued runs share a colour and differ by the line style. A setting that is not listed takes the next of OTHER
SETTING_STYLE = {"v3_m4_x32_all": (BLUE, "-"), "v3_m4_x32_b1": (PINK, "-"), "v3_m4_learned_all": (ORANGE, "-"),
                 "v3_m4_x32_all_more": (AQUA, "-"), "v3_m4_x32_all_lr0p1": (AQUA, (0, (4, 2)))}
OTHER = [VIOLET, BLUE, AQUA, ORANGE, PINK]
SETTING_NAME = {"v3_m4_x32_all": "repeating r (x32), B1 + B3 + B4", "v3_m4_x32_b1": "repeating r (x32), B1 alone",
                "v3_m4_learned_all": "learned P_r (control), B1 + B3 + B4",
                "v3_m4_x32_all_more": "x32, all three: continued, same learning rate",
                "v3_m4_x32_all_lr0p1": "x32, all three: continued, learning rate x 0.1"}
SETTING_SHORT = {"v3_m4_x32_all": "x32\nall three", "v3_m4_x32_b1": "x32\nB1 alone",
                 "v3_m4_learned_all": "learned\nall three", "v3_m4_x32_all_more": "continued\nsame lr",
                 "v3_m4_x32_all_lr0p1": "continued\nlr x 0.1"}
LEARNED = 0.98          # the criterion of "learned" (tasks.route_space_train: per (rule, L) on the training split)


def setting_of(name: str) -> str:
    """A run directory's name without its stamp and its seed."""
    return re.sub(r"^\d{8}-\d{6}_", "", re.sub(r"_s\d+$", "", name))


def setting_styles(settings) -> dict:
    """{setting: (colour, line style)} for the settings in the order given (SETTING_STYLE, else the next of OTHER)."""
    settings = list(dict.fromkeys(settings))
    unlisted = [s for s in settings if s not in SETTING_STYLE]
    return {s: SETTING_STYLE.get(s) or (OTHER[unlisted.index(s) % len(OTHER)], "-") for s in settings}


def load_run(path) -> dict:
    d = Path(path)
    meta = json.loads((d / "run_meta.json").read_text())
    evals = json.loads((d / "evals.json").read_text()) if (d / "evals.json").exists() else []
    final = json.loads((d / "final_eval.json").read_text()) if (d / "final_eval.json").exists() else None
    setting = setting_of(d.name)
    cfg = meta["config"]
    start = cfg.get("continue", {}).get("from_step")     # a continued run (scripts/v3_m4_continue.py): its evals.json
    if start is not None:                                # begins with the source run's; those are the source's line
        evals = [e for e in evals if e["step"] >= start]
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
    style = setting_styles(r["setting"] for r in runs)
    settings = list(style)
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
                ax.plot(xs, ys, color=style[run["setting"]][0], ls=style[run["setting"]][1], lw=1.5, alpha=0.9)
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
            ax.plot(xs, ys, color=style[run["setting"]][0], ls=style[run["setting"]][1], lw=1.5, alpha=0.9)
        ax.set_title(("The six old rules: the lowest of them\n" if j == 0 else "\n")
                     + ("training region" if split == "train" else "test region"), fontsize=9)
    axes[3, 1].axis("off")
    axes[3, 1].legend(handles=[Line2D([], [], color=style[s][0], ls=style[s][1], lw=2, label=SETTING_NAME.get(s, s))
                               for s in settings],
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


KIND_STYLE = (("scripted", "run as scripted, answer wrong", BLUE), ("early", "answer too early (a jump left out)", ORANGE),
              ("never", "no answer", VIOLET), ("other", "other (wrong cue, late answer)", AQUA))
DIAG_BY = {"B1": (("ady", "|dy| of X from me (sites); the dy answer"),
                  ("adx", "|dx| of X from me (sites); the dx answer")),
           "B3": (("gap", "difference of the two distances (sites)"),
                  ("reach", "the larger |dy| of X and of Y from me (sites)")),
           "B4": (("margin", "difference of |dx| and |dy| of X from Y (sites)"),
                  ("apart", "distance of X and Y (sites)"))}
REGION_NAME = {"train": "training region", "test": "test region"}


def short_name(name: str) -> str:
    return re.sub(r"^\d{8}-\d{6}_v3_m4_", "", name).replace("_", " ")


def plot_diag(diag: dict, out: Path, region: str = "train"):
    """Bars and lines of one region; the other regions' totals are printed next to the bars."""
    runs = diag["runs"]
    rules = [r for r in NEW if any(region in res["summary"].get(r, {}) for res in runs)]
    style = setting_styles(setting_of(res["name"]) for res in runs)
    n_bars = max(sum(region in res["summary"].get(rule, {}) for res in runs) for rule in rules)
    n_by = max(len(DIAG_BY[rule]) for rule in rules)
    heights = [0.9 + 0.27 * n_bars] + [2.9] * n_by
    fig, axes = plt.subplots(1 + n_by, len(rules), figsize=(4.9 * len(rules), sum(heights) + 2.4), squeeze=False,
                             gridspec_kw={"height_ratios": heights})
    height = sum(heights) + 2.4
    fig.subplots_adjust(left=0.11, right=0.985, top=1 - 1.15 / height, bottom=0.7 / height, hspace=0.36, wspace=0.4)
    for j, rule in enumerate(rules):
        ax, labels, y = axes[0, j], [], 0
        for res in runs:
            per = res["summary"].get(rule, {})
            if region not in per:
                continue
            left = 0.0
            for kind, _, col in KIND_STYLE:
                k = per[region]["kinds"][kind]
                w = 100 * k["share"] * (1 - k["right"]) if k["right"] is not None else 0.0
                ax.barh(y, w, left=left, height=0.62, color=col, edgecolor="#fcfcfa", linewidth=1.2)
                left += w
            rest = ", ".join(f"{REGION_NAME.get(r, r)} {100 * (1 - e['right']):.1f}" for r, e in per.items()
                             if r != region)
            ax.text(left + 0.15, y, f"{left:.1f}" + (f"  ({rest})" if rest else ""), va="center", fontsize=7.5,
                    color=INK2)
            labels.append(short_name(res["name"]))
            y += 1
        ax.set_yticks(range(y))
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlim(0, max(12.0, ax.get_xlim()[1] * 1.6))       # room for the text after the longest bar
        ax.set_xlabel("wrong episodes per 100", fontsize=8.5)
        ax.set_title(RULE_TITLE[rule], fontsize=9.5, loc="left")
        for i in range(n_by):
            ax = axes[1 + i, j]
            if i >= len(DIAG_BY[rule]):
                ax.axis("off")
                continue
            feat, xlabel = DIAG_BY[rule][i]
            ticks, lo = None, 1.0
            for res in runs:
                e = res["summary"].get(rule, {}).get(region)
                if e is None or feat not in e["by"]:        # a breakdown made before the feature existed
                    continue
                rows = [r for r in e["by"][feat] if r["n"] >= 20]
                col, ls = style[setting_of(res["name"])]
                ax.plot([r["value"] for r in rows], [r["right"] for r in rows], marker="o", ms=4.5, lw=1.5,
                        color=col, ls=ls, alpha=0.85)
                lo = min([lo] + [r["right"] for r in rows])
                if ticks is None or len(e["by"][feat]) > len(ticks):
                    ticks = [r["value"] for r in e["by"][feat]]
            if ticks is None:
                ax.axis("off")
                continue
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(t) for t in ticks[:-1]] + [f"{ticks[-1]}+"])
            ax.set_ylim(min(0.78, np.floor((lo - 0.03) * 20) / 20), 1.01)
            ax.set_xlabel(xlabel, fontsize=8.5)
            ax.set_ylabel("right, of the runs as scripted", fontsize=8.5)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=name) for _, name, c in KIND_STYLE],
               loc="upper left", bbox_to_anchor=(0.005, 1 - 0.38 / height), ncol=4, fontsize=8, frameon=False)
    axes[1, 0].legend(handles=[Line2D([], [], color=c, ls=ls, marker="o", ms=4.5, label=SETTING_NAME.get(s, s))
                               for s, (c, ls) in style.items()],
                      loc="lower left", fontsize=7.5, title="one line per run (values with >= 20 episodes)",
                      title_fontsize=7.5)
    fig.suptitle(f"v3-M4: where the trained PFC goes wrong on the new rules, in the {REGION_NAME.get(region, region)} "
                 f"({diag['checkpoint']}; PFC's own run, {diag['n']} fresh episodes per rule, L, delay and region)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold", y=1 - 0.12 / height, va="top")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / ("v3_m4_train_diag.png" if region == "train" else f"v3_m4_train_diag_{region}.png"), dpi=150)
    plt.close(fig)


def plot_final(runs: list, base: dict | None, out: Path) -> bool:
    """The final evaluations of the finished runs; False when no run has one."""
    runs = [r for r in runs if r["final"] is not None]
    if not runs:
        return False
    style = setting_styles(r["setting"] for r in runs)
    settings = list(style)
    panels = [(rule, RULE_TITLE[rule]) for rule in NEW] + [("old", "The six old rules: the lowest of them")]
    fig, axes = plt.subplots(2, len(panels), figsize=(3.7 * len(panels), 7.8), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.055, right=0.99, top=0.83, bottom=0.09, hspace=0.2, wspace=0.07)
    for i, (split, row_name) in enumerate((("train", "training region"), ("test_region", "test region"))):
        lo = LEARNED
        for j, (rule, title) in enumerate(panels):
            ax = axes[i, j]
            for x, s in enumerate(settings):
                vals = []
                for r in sorted((r for r in runs if r["setting"] == s), key=lambda r: r["seed"]):
                    rows = r["final"]["rows"]
                    if rule == "old":
                        v = lowest(rows, [q for q in r["rules"] if q not in NEW], split, r["lengths"])
                    else:
                        v = pooled(rows, rule, split, r["lengths"]) if rule in r["rules"] else None
                    if v is not None:
                        vals.append(v)
                for k, v in enumerate(vals):
                    ax.plot(x + 0.2 * (k - (len(vals) - 1) / 2), v, marker="o", ms=7.5, color=style[s][0],
                            markeredgecolor="#fcfcfb", markeredgewidth=1.2, alpha=0.95, zorder=3)
                if vals:
                    ax.annotate(f"{np.mean(vals):.3f}", (x, max(vals)), xytext=(0, 7), textcoords="offset points",
                                ha="center", fontsize=7.5, color=INK2, zorder=4,     # a patch: no line through it
                                bbox={"boxstyle": "square,pad=0.12", "fc": "#fcfcfb", "ec": "none"})
                    lo = min(lo, min(vals))
            ax.axhline(LEARNED, color=INK2, lw=0.9, ls=(0, (3, 3)), zorder=1)
            ax.set_title(f"{title}\n{row_name}" if i == 0 else row_name, fontsize=9)
        lo = np.floor((lo - 0.025) * 20) / 20
        for j, (rule, _) in enumerate(panels):
            ax = axes[i, j]
            ax.set_ylim(lo, 1.0 + 0.09 * (1.0 - lo))
            b = base[rule]["test" if split == "test_region" else "train"] if base and rule in base else {}
            for key, name in (("majority", "most frequent answer"), ("route_order", "the later one = nearer"),
                              ("heading", "stored heading")):
                if key in b and b[key] > lo:
                    ax.axhline(b[key], color=MUTED, lw=1.0, zorder=1)
                    ax.text(0.01, b[key], f" no r: {name} {b[key]:.2f}", transform=ax.get_yaxis_transform(),
                            fontsize=7, color=INK2, ha="left", va="bottom")      # left: the first setting is the
        axes[i, 0].set_ylabel("episodes right")                                 # main line, well above a baseline
    for ax in axes[1]:
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels([SETTING_SHORT.get(s, s) for s in settings], fontsize=7.5)
        ax.set_xlim(-0.6, len(settings) - 0.4)
    fig.suptitle(f"v3-M4: the final evaluation of each finished run (PFC's own run), pooled over L {runs[0]['lengths']}",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold", y=0.985)
    fig.text(0.01, 0.948, f"{len(runs)} runs; one dot per seed, the number is the mean of the dots. x32: the repeating "
             f"r; learned: the learned P_r (control); continued: seed 0 of 'x32, all three' trained on. Dashed: "
             f"{LEARNED}, the line of 'learned' (asked of every L apart).\nEach dot: 200 episodes per (rule, L, delay); "
             f"the two rows have their own vertical axes.", fontsize=8.2, color=INK2, va="top")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "v3_m4_final.png", dpi=150)
    plt.close(fig)
    return True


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
    ap.add_argument("--runs", nargs="+", default=None, help="run directories of scripts/v3_m4_train.py")
    ap.add_argument("--diag", default=None, help="run of scripts/v3_m4_train_diag.py: the figure of its breakdown")
    ap.add_argument("--ceiling", default=None, help="run of scripts/v3_m4_ceiling.py: its no-r baselines are drawn")
    ap.add_argument("--out", default=None, help="default: <first run>/figures")
    args = ap.parse_args()
    if args.diag:
        out = Path(args.out) if args.out else Path(args.diag) / "figures"
        diag = json.loads((Path(args.diag) / "results.json").read_text())
        regions = {g for res in diag["runs"] for per in res["summary"].values() for g in per}
        for region in ("train", "test"):
            if region in regions:
                plot_diag(diag, out, region)
        print(f"figures: {out}")
    if not args.runs:
        if not args.diag:
            ap.error("give --runs and / or --diag")
        return
    runs = [load_run(p) for p in args.runs]
    base = json.loads((Path(args.ceiling) / "results.json").read_text())["baselines"] if args.ceiling else None
    out = Path(args.out) if args.out else runs[0]["dir"] / "figures"
    plot_training(runs, base, out)
    plot_final(runs, base, out)
    text = report(runs)
    (out / "v3_m4_train.txt").write_text(text + "\n")
    print(text)
    print(f"figures: {out}")


if __name__ == "__main__":
    main()
