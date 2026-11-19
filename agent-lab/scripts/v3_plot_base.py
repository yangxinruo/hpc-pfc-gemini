"""Figures of the baselines without HPC (scripts/v3_base_train.py) next to the main network and PFC alone. Plotting
only: reads run directories.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_base --base <runs of v3_base_train: every variant and seed> \
        --main-long <the main network's re-evaluations on longer routes, one per seed> \
        --alone <runs of v3_alone_train, GRU 128 and 512> --out <directory>

Writes into --out:
    v3_base_by_length.png   strict episode accuracy against L (training region), a panel per rule; one row per size
                            (about 130 thousand trainable parameters: the main network's PFC, PFC alone's GRU 128;
                            about 1.1 million: PFC alone's GRU 512). The main network and the baselines from the
                            evaluation on longer routes (L 2 .. 24, the same episodes), PFC alone from its own final
                            evaluation (L 2 .. 12; the same episodes as the main network's re-evaluation)
    v3_base_by_length_test_region.png   the same on the test region (reported, not part of the conclusion)
    v3_base_curves.png      periodic evaluations: training split, mean over the trained L, against the optimizer step
    v3_base_positions.png   replay rules (A1): the fraction of episodes right at each position of the list
    v3_base_report.txt      the numbers of the figures, the extra counts (replay per answer, B0 item / empty, B2 far,
                            A3 with k > 6), and the episode-by-episode comparison with the main network

Series: the main network in ink, PFC alone in grey (dashed), the three baselines in the first three categorical slots
(validated all-pairs on the figures' surface); every series also has its own marker. The DNC twice on the longer
routes when the runs have final_eval_long_slots16.json (v3_base_train.py --long-slots 16): with the 16 slots it trained
with (solid) and with the 32 of final_eval_long.json (dotted; the CA1 analogy, but on the same episodes the extra slots
alone change its answers). The learning curves show each run once.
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
from scripts.v3_plot_m3 import AQUA, BLUE, GRID, INK, INK2, MUTED, ORANGE, RULE_NAME, pooled  # noqa: E402

FAMILIES = {          # variant prefix -> (label, colour, marker, line style)
    "tf_abs": ("Transformer, sinusoidal positions", BLUE, "s", "-"),
    "tf_rope": ("Transformer, rotary positions", ORANGE, "^", "-"),
    "dnc": ("DNC, 16 slots (as trained)", AQUA, "D", "-"),
}
DNC_32 = ("DNC, 32 slots on the longer routes", AQUA, "d", ":")
MAIN_STYLE = ("main network (PFC GRU 128 + HPC)", INK, "o", "-")
ALONE_STYLE = ("PFC alone", MUTED, "v", "--")
SIZES = (("small", "about 130 thousand trainable parameters", 128), ("large", "about 1.1 million", 512))
TRAINED_MAX = 8


def load(path, final_name: str = "final_eval.json") -> dict:
    d = Path(path)
    read = lambda name: json.loads((d / name).read_text()) if (d / name).exists() else None
    meta = read("run_meta.json")
    return {"dir": d, "meta": meta, "seed": int(meta["seed"]), "evals": read("evals.json"),
            "final": read(final_name), "final_long": read("final_eval_long.json"),
            "final_long16": read("final_eval_long_slots16.json")}


def variant_of(run: dict) -> str:
    return run["meta"]["variant"]


def family_size(variant: str) -> tuple[str, str]:
    fam, size = variant.rsplit("_", 1)
    return fam, size


def by_seed(runs: list, which: str = "final", num="correct", den="n") -> dict:
    out = defaultdict(list)
    for r in runs:
        if r.get(which) is None:
            continue
        for k, a in pooled(r[which]["rows"], num, den).items():
            out[k].append(a)
    return out


def series_for(size: str, base: list, main_long: list, alone: list, width: int) -> list:
    """[(label, colour, marker, line style, runs, which final)] for one row of the figure."""
    out = [(*MAIN_STYLE, main_long, "final")] if main_long else []
    al = [r for r in alone if int(r["meta"]["config"].get("model", {}).get("n_z", 128)) == width]
    if al:
        out.append((f"{ALONE_STYLE[0]} (GRU {width})", *ALONE_STYLE[1:], al, "final"))
    for fam, (label, col, mk, ls) in FAMILIES.items():
        runs = [r for r in base if family_size(variant_of(r)) == (fam, size)]
        if not runs:
            continue
        if fam != "dnc":
            out.append((label, col, mk, ls, runs, "final_long"))
            continue
        if all(r.get("final_long16") is not None for r in runs):
            out.append((label, col, mk, ls, runs, "final_long16"))
        out.append((*DNC_32, runs, "final_long"))
    return out


def legend_handles(rows: list) -> list:
    """One entry per series in a fixed order (main network, PFC alone, the baselines in FAMILIES' order)."""
    present = {label.split(" (GRU")[0] for _, series in rows for label, *_ in series}
    styles = [MAIN_STYLE, ALONE_STYLE] + list(FAMILIES.values()) + [DNC_32]
    return [Line2D([], [], color=col, marker=mk, linestyle=ls, label=label)
            for label, col, mk, ls in styles if label in present]


def plot_by_length(rows: list, out: Path, name: str, split: str, title: str):
    lengths = sorted({k[2] for _, series in rows for *_, runs, which in series for k in by_seed(runs, which)})
    xpos = {L: i for i, L in enumerate(lengths)}
    fig, axes = plt.subplots(len(rows), len(RULES), figsize=(18, 3.4 * len(rows) + 0.6), sharex=True, sharey=True,
                             squeeze=False)
    for i, (row_title, series) in enumerate(rows):
        for j, rule in enumerate(RULES):
            ax = axes[i, j]
            untrained = [L for L in lengths if L > TRAINED_MAX]
            if untrained:
                ax.axvspan(xpos[untrained[0]] - 0.5, len(lengths) - 0.5, color=GRID, alpha=0.6, linewidth=0)
            for label, col, mk, ls, runs, which in series:
                acc = by_seed(runs, which)
                xs = [L for L in lengths if (split, rule, L) in acc]
                for L in xs:
                    ax.plot([xpos[L]] * len(acc[(split, rule, L)]), acc[(split, rule, L)], linestyle="none",
                            marker=mk, markersize=3, color=col, alpha=0.35, markeredgewidth=0)
                ax.plot([xpos[L] for L in xs], [np.mean(acc[(split, rule, L)]) for L in xs], color=col, marker=mk,
                        linestyle=ls, linewidth=1.6, markersize=4.5)
            ax.set_ylim(-0.03, 1.04)
            ax.set_xticks(range(len(lengths)), [str(L) for L in lengths])
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            if i == 0:
                ax.set_title(RULE_NAME[rule])
            if i == len(rows) - 1:
                ax.set_xlabel("route length L")
            if j == 0:
                ax.set_ylabel(f"{row_title}\nepisodes with every answer right")
            if untrained and i == 0 and j == 0:
                ax.text(len(lengths) - 0.55, 0.03, "L not trained", ha="right", va="bottom", fontsize=7.5, color=INK2)
    handles = legend_handles(rows)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(title, x=0.008, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.008, 0.935, "lines: mean over seeds; small marks: the seeds. Fresh object embeddings in every episode. "
             "Main network and baselines: the same episodes (L 2-24); PFC alone: its own final evaluation (L 2-12). "
             "Baselines learn the answers only, from the raw per-step input (no HPC).", fontsize=8.5, color=INK2,
             ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def eval_curve(run: dict, lengths: list, split: str = "train") -> tuple[list, list]:
    xs, ys = [], []
    for ev in run["evals"] or []:
        acc = pooled(ev["rows"])
        vals = [a for (s, rule, L), a in acc.items() if s == split and L in lengths and rule != "B0"]
        if vals:
            xs.append(ev["step"])
            ys.append(float(np.mean(vals)))
    return xs, ys


def plot_curves(rows: list, out: Path):
    fig, axes = plt.subplots(1, len(rows), figsize=(13, 4.2), sharey=True, squeeze=False)
    for i, (row_title, series) in enumerate(rows):
        ax = axes[0, i]
        for label, col, mk, ls, runs, which in series:
            if label == MAIN_STYLE[0] or (label == DNC_32[0] and any(s[0] == FAMILIES["dnc"][0] for s in series)):
                continue
            for k, run in enumerate(runs):
                tl = [int(L) for L in run["meta"]["config"]["train"]["lengths"]]
                xs, ys = eval_curve(run, tl)
                ax.plot(xs, ys, color=col, linestyle=ls, linewidth=1.1, alpha=0.9)
        ax.set_title(row_title)
        ax.set_xlabel("optimizer step")
        ax.set_ylim(-0.03, 1.04)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    axes[0, 0].set_ylabel("training split, trained L, rules but B0\nmean strict accuracy")
    handles = [h for h in legend_handles(rows) if h.get_label() != MAIN_STYLE[0]]
    if any(s[0] == FAMILIES["dnc"][0] for _, series in rows for s in series):      # each run once
        handles = [h for h in handles if h.get_label() != DNC_32[0]]
        for h in handles:
            if h.get_label() == FAMILIES["dnc"][0]:
                h.set_label("DNC")
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle("Learning curves (periodic evaluations; one line per seed)", x=0.008, ha="left", fontsize=12,
                 fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(out / "v3_base_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_positions(rows: list, out: Path, lengths=(4, 8, 16, 24), rule: str = "A1", split: str = "train"):
    fig, axes = plt.subplots(len(rows), len(lengths), figsize=(15, 3.2 * len(rows) + 0.5), sharey=True,
                             squeeze=False)
    drawn = set()
    for i, (row_title, series) in enumerate(rows):
        for j, L in enumerate(lengths):
            ax = axes[i, j]
            for label, col, mk, ls, runs, which in series:
                per = []
                for r in runs:
                    rows_ = [x for x in (r[which] or {}).get("rows", []) if x["split"] == split and x["rule"] == rule
                             and x["L"] == L and "pos_right" in x]
                    if rows_:
                        n = sum(x["n"] for x in rows_)
                        per.append(np.sum([x["pos_right"] for x in rows_], axis=0) / n)
                if per:
                    ax.plot(range(L + 2), np.mean(per, axis=0), color=col, marker=mk, linestyle=ls, markersize=3.5,
                            linewidth=1.3)
                    drawn.add(label.split(" (GRU")[0])
            ax.set_ylim(-0.03, 1.04)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_xticks([0, L + 1], ["BEGIN", "END"])
            if i == 0:
                ax.set_title(f"{RULE_NAME[rule]}, L = {L}" + ("" if L <= TRAINED_MAX else " (not trained)"))
            if j == 0:
                ax.set_ylabel(f"{row_title}\nfraction right at the position")
    handles = [h for h in legend_handles(rows) if h.get_label() in drawn]     # the main network: no per-position counts
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle("Replay: which positions of the list are said right (training region; the main network's evaluation "
                 "has no per-position counts)", x=0.008, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "v3_base_positions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def cell(vals) -> str:
    if not vals:
        return "-"
    return f"{np.mean(vals):.3f}" if len(vals) == 1 else f"{np.mean(vals):.3f} ({np.min(vals):.2f}-{np.max(vals):.2f})"


def report(rows: list, main_long: list, out: Path):
    lines = ["cells: mean over seeds (lowest - highest seed) of the strict episode accuracy; L > 8 not trained", ""]
    for row_title, series in rows:
        lengths = sorted({k[2] for *_, runs, which in series for k in by_seed(runs, which)})
        lines.append(f"=== {row_title}; seeds: " + ", ".join(f"{s[0]}: {sorted(r['seed'] for r in s[4])}"
                                                              for s in series))
        for split in ("train", "test_region"):
            for rule in RULES:
                lines.append(f"{split}, {RULE_NAME[rule]}")
                lines.append(table(["series"] + [f"L{L}" for L in lengths],
                                   [[s[0]] + [cell(by_seed(s[4], s[5]).get((split, rule, L))) for L in lengths]
                                    for s in series]))
                lines.append("")
        extras = [("replay rules: accuracy per single answer", "answers_right", "answers", REPLAY_RULES, "train"),
                  ("B0: the stop site holds an item", "correct_item", "n_item", ("B0",), "train"),
                  ("B0: the stop site is empty", "correct_none", "n_none", ("B0",), "train"),
                  ("B2: the answer is not X's neighbour on the route", "correct_far", "n_far", ("B2",), "train"),
                  ("A3 with k beyond the trained range (k > 6)", "correct", "n", ("A3",), "k_extrap")]
        for name, num, den, rules_, split in extras:
            tab = []
            for s in series:
                a = by_seed(s[4], s[5], num, den)
                for rule in rules_:
                    if any((split, rule, L) in a for L in lengths):
                        tab.append([s[0], rule] + [cell(a.get((split, rule, L))) for L in lengths])
            if tab:
                lines += [f"{name} (split {split}):", table(["series", "rule"] + [f"L{L}" for L in lengths], tab), ""]
        if main_long:
            lines.append("the same episodes one by one (training region, seeds paired, L 2-24): episodes the main "
                         "network gets right and the baseline wrong / the other way round / n")
            by = {r["seed"]: r for r in main_long}
            for label, _, _, _, runs, which in series:
                if not which.startswith("final_long"):
                    continue
                tot = defaultdict(lambda: [0, 0, 0])
                try:
                    for r in runs:
                        if r["seed"] in by and r.get(which):
                            for p in paired(r[which]["rows"], by[r["seed"]]["final"]["rows"]):
                                if p["split"] == "train":
                                    t = tot[(p["rule"], p["L"])]
                                    t[0], t[1], t[2] = t[0] + p["lost"], t[1] + p["gained"], t[2] + p["n"]
                except ValueError as e:
                    lines.append(f"  {label}: not the same episodes ({e})")
                    continue
                Ls = sorted({L for _, L in tot})
                lines.append(label)
                lines.append(table(["rule"] + [f"L{L}" for L in Ls],
                                   [[rule] + ["/".join(map(str, tot[(rule, L)])) if (rule, L) in tot else "-"
                                              for L in Ls] for rule in RULES]))
                lines.append("")
    (out / "v3_base_report.txt").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--main-long", nargs="*", default=[])
    ap.add_argument("--alone", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    base = [load(p) for p in args.base]
    main_long = [load(p) for p in args.main_long]
    alone = [load(p) for p in args.alone]
    rows = [(title, series_for(size, base, main_long, alone, width)) for size, title, width in SIZES]
    rows = [r for r in rows if any(s[5] == "final_long" for s in r[1])]
    plot_by_length(rows, out, "v3_base_by_length.png", "train",
                   "Baselines without HPC against the main network and PFC alone: training region")
    plot_by_length(rows, out, "v3_base_by_length_test_region.png", "test_region",
                   "The same on the test region (reported; not part of the conclusion)")
    plot_curves(rows, out)
    plot_positions(rows, out)
    report(rows, main_long, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
