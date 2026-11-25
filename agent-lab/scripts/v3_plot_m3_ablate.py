"""Figures of the v3-M3 follow-up "PFC's readouts of HPC removed at test time" (scripts/v3_m3_ablate.py). Plotting
only: reads run directories.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_m3_ablate --runs <runs of v3_m3_ablate, one per seed ...> [--out <directory>]

Writes <first run>/figures/ (or --out):
    v3_m3_ablate_summary.png   per removed readout and rule: strict episode accuracy pooled over the trained L and the
                               evaluated splits, mean over the seeds; one table per way of removing (zero, shuffle)
    v3_m3_ablate_by_L.png      the same against L (the untrained L = 12 included), a panel per rule and mode
    v3_m3_ablate_region.png    wrong episodes of A1, A5, A3 in the training region against the test region, per seed,
                               with exit 1 (r) removed: is r, one of the two inputs that vary with the place, behind a
                               seed's errors in the test region
    v3_m3_ablate_report.txt    the same numbers as text
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from hpcpfc_lab.report import table  # noqa: E402
from scripts.v3_plot_m3 import (AQUA, AXIS, BAD, BLUE, INK, INK2, MUTED, ORANGE, RULE_NAME, SURFACE,  # noqa: E402
                                VIOLET, note)

MODES = ("zero", "shuffle")
MODE_NAME = {"zero": "replaced by 0", "shuffle": "replaced by another episode's"}
READOUT_NAME = {"none": "nothing removed", "x_rec": "recalled object (x_rec)", "r": "exit 1 (r)",
                "n": "mismatch (n)", "blank": "blank signal (a_0)", "heading": "headings (v_in, v_out)",
                "all": "all five"}
READOUT_COLOR = {"none": INK, "x_rec": BLUE, "r": ORANGE, "n": AQUA, "blank": VIOLET, "heading": "#b8860b",
                 "all": BAD}
REGION_NAME = {"train": "training region", "test_region": "test region"}
REGION_COLOR = {"train": BLUE, "test_region": ORANGE}
HEAT = LinearSegmentedColormap.from_list("heat", ["#f6d6cf", SURFACE, "#a9cdf5"])       # low, middle, high


def load_run(path) -> dict:
    d = Path(path)
    meta = json.loads((d / "run_meta.json").read_text())
    ab = json.loads((d / "ablation.json").read_text())
    return {"dir": d, "meta": meta, "seed": int(meta["seed"]), "step": ab["step"], "lengths": ab["lengths"],
            "results": ab["results"]}


def key_of(res: dict) -> str:
    """The row a condition belongs to: 'none', one readout, or 'all'."""
    remove = res["remove"]
    return "none" if not remove else remove[0] if len(remove) == 1 else "all"


def condition(run: dict, mode: str, key: str) -> dict | None:
    for res in run["results"].values():
        if key_of(res) == key and (key == "none" or res["mode"] == mode):
            return res
    return None


def acc(res: dict | None, lengths, rule: str | None = None, split: str | None = None, L: int | None = None):
    """Strict accuracy of a condition pooled over the cells that match; None without episodes."""
    if res is None:
        return None
    use = [p for p in res["paired"] if p["L"] in lengths and (rule is None or p["rule"] == rule)
           and (split is None or p["split"] == split) and (L is None or p["L"] == L)]
    n = sum(p["n"] for p in use)
    return sum(p["correct"] for p in use) / n if n else None


def over_seeds(runs: list, mode: str, key: str, lengths=None, **kw) -> list:
    """The accuracy of a condition per seed (acc; lengths None: the trained ones), the seeds without it left out."""
    vals = (acc(condition(r, mode, key), r["lengths"] if lengths is None else lengths, **kw) for r in runs)
    return [v for v in vals if v is not None]


def rules_of(runs: list) -> list:
    return list(runs[0]["meta"]["config"]["train"]["rules"])


def splits_of(runs: list) -> list:
    return list(runs[0]["meta"]["config"]["eval"]["splits"])


def keys_of(runs: list) -> list:
    present = {key_of(res) for r in runs for res in r["results"].values()}
    return [k for k in READOUT_NAME if k in present]


def plot_summary(runs: list, out: Path):
    rules, keys = rules_of(runs), keys_of(runs)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 0.62 * len(keys) + 3.2))
    for ax, mode in zip(axes, MODES):
        grid = np.full((len(keys), len(rules)), np.nan)
        for i, key in enumerate(keys):
            for j, rule in enumerate(rules):
                vals = over_seeds(runs, mode, key, rule=rule)
                if vals:
                    grid[i, j] = np.mean(vals)
                    spread = max(vals) - min(vals)
                    ax.text(j, i - 0.08, f"{grid[i, j]:.3f}" if grid[i, j] >= 0.9 else f"{grid[i, j]:.2f}",
                            ha="center", va="center", fontsize=9.5, color=INK)
                    if spread >= 0.02:
                        ax.text(j, i + 0.27, f"{min(vals):.2f} - {max(vals):.2f}", ha="center", va="center",
                                fontsize=6.8, color=INK2)
        ax.imshow(grid, cmap=HEAT, vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(rules)), [textwrap.fill(RULE_NAME.get(r, r), 11) for r in rules], fontsize=8)
        ax.set_yticks(range(len(keys)), [READOUT_NAME[k] for k in keys])
        ax.tick_params(length=0)
        ax.xaxis.tick_top()
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"Removed readout, {MODE_NAME[mode]}", pad=48)
    seeds = ", ".join(f"seed {r['seed']} step {r['step']}" for r in runs)
    note(axes[0], "Strict episode accuracy pooled over the trained L and the evaluated splits "
                  f"({', '.join(splits_of(runs))}), mean over the seeds; small print: lowest and highest seed where "
                  "they differ by 0.02 or more. Every condition on the same episodes. The trained PFC is evaluated, "
                  "nothing is retrained: a low number says that this PFC relies on the readout.", y=-0.06, width=105)
    fig.suptitle(f"What the trained PFC reads from HPC, removed one block at a time at test time ({seeds})", x=0.01,
                 ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95), w_pad=3.0)
    fig.savefig(out / "v3_m3_ablate_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_by_length(runs: list, out: Path):
    rules, keys = rules_of(runs), keys_of(runs)
    lengths = sorted({p["L"] for r in runs for res in r["results"].values() for p in res["paired"]})
    trained = set(runs[0]["lengths"])
    x = np.arange(len(lengths))
    fig, axes = plt.subplots(len(MODES), len(rules), figsize=(3.3 * len(rules), 3.3 * len(MODES) + 1.2), sharey=True,
                             squeeze=False)
    for i, mode in enumerate(MODES):
        for j, rule in enumerate(rules):
            ax = axes[i, j]
            for key in keys:
                per_seed = np.array([[np.nan if (v := acc(condition(r, mode, key), lengths, rule=rule, L=L)) is None
                                      else v for L in lengths] for r in runs])
                mean = np.nanmean(per_seed, axis=0)
                ax.fill_between(x, np.nanmin(per_seed, axis=0), np.nanmax(per_seed, axis=0),
                                color=READOUT_COLOR[key], alpha=0.12, linewidth=0)
                ax.plot(x, mean, color=READOUT_COLOR[key], marker="o", markersize=4,
                        linewidth=2.2 if key == "none" else 1.5, linestyle="--" if key == "all" else "-",
                        zorder=3 if key == "none" else 2)
            for k, L in enumerate(lengths):
                if L not in trained:
                    ax.axvspan(k - 0.5, k + 0.5, color=AXIS, alpha=0.25, linewidth=0)
            ax.set_xticks(x, [str(L) for L in lengths])
            ax.set_ylim(-0.03, 1.03)
            if i == 0:
                ax.set_title(RULE_NAME.get(rule, rule))
            if i == len(MODES) - 1:
                ax.set_xlabel("L (objects on the route)")
            if j == 0:
                ax.set_ylabel(f"{MODE_NAME[mode]}\nstrict episode accuracy")
    fig.legend(handles=[Line2D([], [], color=READOUT_COLOR[k], marker="o", markersize=4,
                               linestyle="--" if k == "all" else "-", label=READOUT_NAME[k]) for k in keys],
               loc="lower center", ncol=len(keys), bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Accuracy against the number of objects with one readout removed; lines: mean over the seeds, bands: "
                 "lowest to highest seed; grey: L not trained", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out / "v3_m3_ablate_by_L.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


REGION_CONDS = [("none", "zero", "nothing\nremoved"), ("r", "zero", "r = 0"), ("r", "shuffle", "r of another\nepisode"),
                ("n", "zero", "n = 0"), ("n", "shuffle", "n of another\nepisode")]


def wrong(res: dict | None, lengths, rule: str, split: str):
    """(wrong episodes, episodes) of a condition on one rule and split, pooled over `lengths`."""
    use = [] if res is None else [p for p in res["paired"] if p["L"] in lengths and p["rule"] == rule
                                  and p["split"] == split]
    n = sum(p["n"] for p in use)
    return (n - sum(p["correct"] for p in use), n) if n else (None, 0)


def plot_region(runs: list, out: Path, rules=("A1", "A5", "A3")):
    """Exit 1 only: without the mismatch the replay rules fail altogether (plot_summary), so its removal cannot show
    which errors it is behind."""
    rules = [r for r in rules if r in rules_of(runs)]
    regions = [s for s in splits_of(runs) if s in REGION_NAME]
    conds = [c for c in REGION_CONDS if c[0] in ("none", "r")]
    fig, axes = plt.subplots(len(rules), len(runs), figsize=(4.6 * len(runs), 2.9 * len(rules) + 1.3), squeeze=False,
                             sharey="row")
    for i, rule in enumerate(rules):
        top, n_ep = 1, 0
        for j, run in enumerate(runs):
            ax = axes[i, j]
            for c, (key, mode, _) in enumerate(conds):
                for k, region in enumerate(regions):
                    w, n = wrong(condition(run, mode, key), run["lengths"], rule, region)
                    if w is None:
                        continue
                    xpos = c + (k - (len(regions) - 1) / 2) * 0.38
                    ax.bar(xpos, w, 0.36, color=REGION_COLOR[region])
                    ax.text(xpos, w, f"{w}", ha="center", va="bottom", fontsize=8, color=INK2)
                    top, n_ep = max(top, w), n
            ax.set_xticks(range(len(conds)), [name for *_, name in conds], fontsize=8)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{RULE_NAME.get(rule, rule)}, seed {run['seed']}")
            if j == 0:
                ax.set_ylabel(f"wrong episodes (of {n_ep})")
        for ax in axes[i]:
            ax.set_ylim(0, 1.25 * top)
    fig.legend(handles=[Line2D([], [], color=REGION_COLOR[s], linewidth=6, label=REGION_NAME[s]) for s in regions],
               loc="lower center", ncol=len(regions), bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Wrong episodes in the two regions with exit 1 (r) removed; the same episodes in every condition, "
                 "pooled over the trained L, training objects.\nr and the mismatch n are the only inputs of PFC that "
                 "vary with the place; without n the replay rules fail altogether, so only r can be tested this way",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(out / "v3_m3_ablate_region.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(runs: list, out: Path) -> str:
    rules, keys, splits = rules_of(runs), keys_of(runs), splits_of(runs)
    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    lines = ["v3-M3 follow-up, PFC's readouts of HPC removed at test time (scripts/v3_m3_ablate.py); strict episode "
             f"accuracy; trained L {runs[0]['lengths']}; splits {splits}; runs: "
             + ", ".join(f"seed {r['seed']} {r['dir'].name} (step {r['step']})" for r in runs), ""]
    for mode in MODES:
        lines += [f"== {MODE_NAME[mode]}: pooled over the trained L and the splits, mean over the seeds (lowest - "
                  "highest seed)"]
        rows = []
        for key in keys:
            row = [READOUT_NAME[key]]
            for rule in rules + [None]:
                vals = over_seeds(runs, mode, key, rule=rule)
                row.append(f"{np.mean(vals):.3f} ({min(vals):.3f} - {max(vals):.3f})" if vals else "-")
            rows.append(row)
        lines += [table(["removed"] + rules + ["all rules"], rows), ""]
    all_L = sorted({p["L"] for r in runs for res in r["results"].values() for p in res["paired"]})
    for mode in MODES:
        lines += [f"== {MODE_NAME[mode]}: against L, mean over the seeds and the splits"]
        rows = []
        for key in keys:
            for rule in rules:
                vals = [over_seeds(runs, mode, key, rule=rule, L=L, lengths=all_L) for L in all_L]
                rows.append([READOUT_NAME[key], rule] + [fmt(np.mean(v) if v else None) for v in vals])
        lines += [table(["removed", "rule"] + [f"L{L}" for L in all_L], rows), ""]
    lines += ["== per seed, rule and region with r or n removed (pooled over the trained L); 'lost' / 'gained': "
              "episodes right with the intact PFC and wrong now / the reverse"]
    rows = []
    for run in runs:
        for rule in rules:
            for key, mode, name in REGION_CONDS:
                res = condition(run, mode, key)
                if res is None:
                    continue
                row = [str(run["seed"]), rule, name.replace("\n", " ")]
                for s in splits:
                    use = [p for p in res["paired"] if p["L"] in run["lengths"] and p["rule"] == rule and p["split"] == s]
                    n = sum(p["n"] for p in use)
                    row += [fmt(sum(p["correct"] for p in use) / n if n else None),
                            f"{sum(p['lost'] for p in use)} / {sum(p['gained'] for p in use)}"]
                rows.append(row)
    lines.append(table(["seed", "rule", "condition"] + [x for s in splits for x in (s, "lost / gained")], rows))
    text = "\n".join(lines)
    (out / "v3_m3_ablate_report.txt").write_text(text + "\n")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run directories of scripts/v3_m3_ablate.py")
    ap.add_argument("--out", default=None, help="default: <first run>/figures")
    args = ap.parse_args()
    runs = sorted((load_run(r) for r in args.runs), key=lambda r: r["seed"])
    out = Path(args.out) if args.out else runs[0]["dir"] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot_summary(runs, out)
    plot_by_length(runs, out)
    plot_region(runs, out)
    print(report(runs, out))
    print(f"wrote {out / 'v3_m3_ablate_summary.png'}, {out / 'v3_m3_ablate_by_L.png'}, "
          f"{out / 'v3_m3_ablate_region.png'}, {out / 'v3_m3_ablate_report.txt'}")


if __name__ == "__main__":
    main()
