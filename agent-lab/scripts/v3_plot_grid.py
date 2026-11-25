"""Figures of the field grid (not committed; written next to the runs).

    --check <run>   the ceiling check (scripts/v3_grid_check.py): the 4 x 3 grid with each cell's name, the existing
                    rule it is, the splits that hold it out, the lowest ceiling accuracy over every (L, delay, region,
                    seed) and the lowest lenient accuracy of the recovery check
    --runs <run ...> --out <dir>
                    training runs (scripts/v3_grid_train.py), grouped by (split, token):
                    grid_maps.png       each condition's 4 x 3 grid of final accuracy (training half, training
                                        lengths, mean over seeds; held-out cells outlined)
                    heldout_summary.png each held-out cell's final zero-shot accuracy per token mode: on all its
                                        episodes, and on the episodes where no trained cell's script gives the
                                        answer (tasks.route_grid.same_script), per seed
                    heldout_curves.png  each held-out cell's accuracy at the periodic evaluations (zero-shot
                                        during training), per token mode, with the cell trained ("full") as reference
                    breakdown.png       the wrong episodes of each held-out cell by whose script they executed
                                        (its own: jumps right, answer wrong; the cells of its row and column;
                                        another cell; none)
                    lengths.png         held-out cells against L (training half and test half)
                    report.txt          the numbers behind them, per seed

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_grid --check ~/Dev/runs/hpc_pfc/lab/<stamp>_v3_grid_check
    .venv/bin/python -m scripts.v3_plot_grid --runs ~/Dev/runs/hpc_pfc/lab/*_v3_grid_*_s? --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from hpcpfc_lab.tasks.route_grid import (CELL_NAMES, CELLS, DISTANCES, EXISTING, ROWS, SPLITS, cell_of,  # noqa: E402
                                         neighbours, same_script, trained_cells)

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SURFACE = "#fcfcfb"
SPLIT_COLOR = {"main": "#2a78d6", "split2": "#eb6834", "split3": "#1baf7a"}     # categorical slots 1-3
TOKEN_COLOR = {"fields": "#2a78d6", "onehot": "#eb6834", "random": "#1baf7a"}   # categorical slots 1-3
FULL_COLOR = "#8a8984"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f3f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#0d366b"])
CONDITIONS = (("main", "fields"), ("split2", "fields"), ("split3", "fields"), ("full", "fields"), ("main", "onehot"),
              ("main", "random"))
TRAIN_L = (2, 3, 4, 6, 8)
ALIAS = {cell: rule for rule, cell in EXISTING.items()}
ROW_LABEL = {("BEGIN", "fwd"): "BEGIN, forward", ("END", "bwd"): "END, backward", ("X", "fwd"): "X, forward",
             ("X", "bwd"): "X, backward"}
COL_LABEL = {"1": "1 landmark\n(answer where it stops)", "k": "k landmarks\n(answer where it stops)",
             "all": "to the end\n(report every one)"}


def plot_check(run: Path) -> Path:
    res = json.loads((run / "results.json").read_text())
    results = res["results"]
    low, low_rec, n_ep = {}, {}, {}
    for seed_res in results.values():
        for r in seed_res.get("ceiling", {}).get("rows", []):
            low[r["cell"]] = min(low.get(r["cell"], 1.0), r["acc"])
            n_ep[r["cell"]] = n_ep.get(r["cell"], 0) + r["n"]
        for r in seed_res.get("recovery", {}).get("rows", []):
            low_rec[r["cell"]] = min(low_rec.get(r["cell"], 1.0), r["lenient_acc"])
    fig, ax = plt.subplots(figsize=(10.5, 7.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    W, H = 3.0, 1.5
    for c in CELLS:
        x, y = c.col * W, (len(ROWS) - 1 - c.row) * H
        held = [s for s in ("main", "split2", "split3") if c.name in SPLITS[s]]
        edge = SPLIT_COLOR[held[0]] if held else GRID
        ax.add_patch(FancyBboxPatch((x + 0.06, y + 0.06), W - 0.12, H - 0.12, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="white", ec=edge, lw=2.0 if held else 1.0))
        title = c.name + (f"  = {ALIAS[c.name]}" if c.name in ALIAS else "")
        ax.text(x + 0.2, y + H - 0.32, title, fontsize=10.5, color=INK, fontweight="bold", va="center")
        ax.text(x + 0.2, y + H - 0.62, "held out in " + ", ".join(held) if held else "trained in every split",
                fontsize=8.5, color=SPLIT_COLOR[held[0]] if held else MUTED, va="center")
        ax.text(x + 0.2, y + 0.5, f"ceiling {low.get(c.name, float('nan')):.3f}  ({n_ep.get(c.name, 0)} episodes)",
                fontsize=8.5, color=INK2, va="center")
        ax.text(x + 0.2, y + 0.26, f"recovery, lenient {low_rec.get(c.name, float('nan')):.3f}", fontsize=8.5,
                color=INK2, va="center")
    for i, rc in enumerate(ROWS):
        ax.text(-0.1, (len(ROWS) - 1 - i) * H + H / 2, ROW_LABEL[rc], ha="right", va="center", fontsize=10, color=INK)
    for j, d in enumerate(DISTANCES):
        ax.text(j * W + W / 2, len(ROWS) * H + 0.05, COL_LABEL[d], ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xlim(-1.5, 3 * W + 0.05)
    ax.set_ylim(-0.35, len(ROWS) * H + 0.6)
    ax.axis("off")
    ax.text(-1.5, -0.25, "ceiling: lowest episode accuracy of the scripted controller over L 2-12, delays 0/5/20, both "
            "halves and the model seeds;\nrecovery: one random wrong command, lowest over L 2/5/8 and seeds",
            fontsize=7.5, color=MUTED, va="center")
    fig.suptitle("Field grid: 12 cells, the scripted controller through the full step()", fontsize=12, color=INK,
                 x=0.02, ha="left")
    out = run / "figures"
    out.mkdir(exist_ok=True)
    path = out / "grid_ceiling.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


# ---- training runs --------------------------------------------------------------------------------------------------

def load_runs(dirs) -> dict:
    """{(split, token): [{"dir", "seed", "final", "evals"}]} of the runs that have final_eval.json."""
    out = {}
    for d in dirs:
        d = Path(d).expanduser()
        if not (d / "final_eval.json").exists():
            continue
        fe = json.loads((d / "final_eval.json").read_text())
        evals = json.loads((d / "evals.json").read_text()) if (d / "evals.json").exists() else []
        out.setdefault((fe["split"], fe["token"]), []).append({"dir": d, "seed": fe["seed"], "final": fe,
                                                               "evals": evals})
    for v in out.values():
        v.sort(key=lambda r: r["seed"])
    return out


def acc_of(rows, cell, split="train", lengths=TRAIN_L, num="correct") -> float:
    rs = [r for r in rows if r["rule"] == cell and r["split"] == split and r["L"] in lengths]
    n = sum(r["n"] for r in rs)
    return sum(r[num] for r in rs) / n if n else float("nan")


def cond_label(split, token) -> str:
    held = ", ".join(SPLITS[split]) if SPLITS[split] else "none"
    return f"{split}, {token} token (held out: {held})"


def plot_maps(runs: dict, out: Path) -> Path:
    conds = [c for c in CONDITIONS if c in runs]
    n = len(conds)
    cols = 3 if n > 2 else n
    rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(5.0 * cols, 3.9 * rows_), facecolor=SURFACE, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (split, token) in zip(axes.flat, conds):
        rs = runs[(split, token)]
        accs = np.array([[acc_of(r["final"]["rows"], c.name) for c in CELLS] for r in rs])     # (seeds, 12)
        mean = accs.mean(axis=0)
        grid = np.full((len(ROWS), len(DISTANCES)), np.nan)
        for c, m in zip(CELLS, mean):
            grid[c.row, c.col] = m
        ax.axis("on")
        ax.imshow(grid, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for c, m, lo, hi in zip(CELLS, mean, accs.min(axis=0), accs.max(axis=0)):
            tc = "white" if m > 0.6 else INK
            ax.text(c.col, c.row - 0.12, c.name, ha="center", va="center", fontsize=8, color=tc)
            ax.text(c.col, c.row + 0.16, f"{m:.2f}" + (f"  ({lo:.2f}-{hi:.2f})" if len(rs) > 1 else ""),
                    ha="center", va="center", fontsize=8.5, color=tc, fontweight="bold")
            if c.name in SPLITS[split]:
                ax.add_patch(plt.Rectangle((c.col - 0.47, c.row - 0.45), 0.94, 0.9, fill=False,
                                           ec=SPLIT_COLOR[split], lw=2.5))
        ax.set_xticks(range(3), ["1", "k", "all"])
        ax.set_yticks(range(4), [f"{s} {'+' if d == 'fwd' else '-'}" for s, d in ROWS])
        ax.tick_params(length=0, labelsize=9, colors=INK2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{split}, {token} ({len(rs)} seed{'s' if len(rs) > 1 else ''})", fontsize=10, color=INK, loc="left")
    fig.suptitle("Final accuracy per cell: training half, L 2-8, mean over seeds (range); outlined = held out, "
                 "never trained", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / "grid_maps.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def curve(ev_list, cell, lengths=TRAIN_L):
    steps, accs = [], []
    for ev in ev_list:
        a = acc_of(ev["rows"], cell, lengths=lengths)
        if np.isfinite(a):
            steps.append(ev["step"])
            accs.append(a)
    return np.array(steps), np.array(accs)


def plot_curves(runs: dict, out: Path) -> Path:
    held = [(s, c) for s in ("main", "split2", "split3") for c in SPLITS[s] if (s, "fields") in runs]
    if not held:
        return None
    fig, axes = plt.subplots(int(np.ceil(len(held) / 3)), 3, figsize=(14, 3.2 * int(np.ceil(len(held) / 3))),
                             facecolor=SURFACE, squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, (split, cell) in zip(axes.flat, held):
        ax.set_visible(True)
        ax.set_facecolor(SURFACE)
        for token in ("fields", "onehot", "random"):
            for i, r in enumerate(runs.get((split, token), [])):
                st, a = curve(r["evals"], cell)
                ax.plot(st, a, color=TOKEN_COLOR[token], lw=1.4 if token == "fields" else 1.1, alpha=0.9,
                        label=f"{token} token, held out" if i == 0 else None)
        for i, r in enumerate(runs.get(("full", "fields"), [])):
            st, a = curve(r["evals"], cell)
            ax.plot(st, a, color=FULL_COLOR, lw=1.0, ls="--", label="fields, cell trained (full)" if i == 0 else None)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{cell}  (held out in {split})", fontsize=10, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(labelsize=8, colors=INK2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("training step", fontsize=8.5, color=INK2)
        ax.set_ylabel("accuracy (L 2-8)", fontsize=8.5, color=INK2)
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="upper right", fontsize=8.5, frameon=False, ncol=4)
    fig.suptitle("Held-out cells during training (periodic evaluations, training half; one line per seed)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out / "heldout_curves.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def breakdown_of(rs: list, cell, split="train", lengths=TRAIN_L) -> dict:
    """Over the seeds: n episodes, n wrong, and the wrong ones by whose script they follow ({cell or 'none': count});
    an episode that follows several cells' scripts counts for each."""
    tot, n, wrong = {}, 0, 0
    for r in rs:
        for row in r["final"]["rows"]:
            if row["rule"] == cell and row["split"] == split and row["L"] in lengths:
                n += row["n"]
                wrong += row["n"] - row["correct"]
                for k, v in row.get("follow_wrong", {}).items():
                    tot[k] = tot.get(k, 0) + v
    return {"n": n, "wrong": wrong, "follow": tot}


def held_out_accs(r: dict, cell, half="train", lengths=TRAIN_L) -> dict:
    """One run's final zero-shot accuracy of a held-out cell over its kept episodes: "all"; "new", over the episodes
    where no trained cell of the run's split makes the same jumps (same_script); "shared", the fraction of the others."""
    split = r["final"]["split"]
    trained = trained_cells(split)
    c = cell_of(cell)
    ok_all, ok_new, n_shared = [], [], 0
    for row in r["final"]["rows"]:
        if row["rule"] != cell or row["split"] != half or row["L"] not in lengths:
            continue
        ok = np.asarray(row["ok"])
        xs = np.asarray(row["x"]) if c.shown else np.zeros(len(ok), dtype=int)
        ks = np.asarray(row["k"]) if c.dist == "k" else np.zeros(len(ok), dtype=int)
        shared = np.array([bool(same_script(cell, row["L"], x, k, trained)) for x, k in zip(xs, ks)], dtype=bool)
        ok_all.append(ok)
        ok_new.append(ok[~shared])
        n_shared += int(shared.sum())
    ok_all, ok_new = np.concatenate(ok_all), np.concatenate(ok_new)
    return {"all": float(ok_all.mean()), "new": float(ok_new.mean()) if len(ok_new) else float("nan"),
            "shared": n_shared / len(ok_all)}


def plot_summary(runs: dict, out: Path) -> Path:
    items = [(s, t, c) for s, t in CONDITIONS if (s, t) in runs and s != "full" for c in SPLITS[s]]
    items.sort(key=lambda it: (("main", "split2", "split3").index(it[0]), SPLITS[it[0]].index(it[2]),
                               ("fields", "onehot", "random").index(it[1])))
    if not items:
        return None
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(items) + 1.9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    labels, prev = [], None
    for i, (split, token, cell) in enumerate(items):
        accs = [held_out_accs(r, cell) for r in runs[(split, token)]]
        col = TOKEN_COLOR[token]
        new = np.array([a["new"] for a in accs])
        ax.scatter(new, np.full(len(new), i), s=18, color=col, alpha=0.55, lw=0, zorder=3)
        ax.scatter([np.nanmean(new)], [i], s=70, color=col, zorder=4, edgecolor=SURFACE, lw=1.5,
                   )
        ax.scatter([np.mean([a["all"] for a in accs])], [i], s=70, facecolor="none", edgecolor=col, lw=1.4,
                   marker="D", zorder=4)
        sh = np.mean([a["shared"] for a in accs])
        ax.text(1.03, i, f"{np.nanmean(new):.2f} / {np.mean([a['all'] for a in accs]):.2f}" +
                (f"   ({sh:.0%} answered by a trained script)" if sh > 0 else ""),
                va="center", fontsize=8, color=INK2)
        if prev is not None and prev != (split, cell):
            ax.axhline(i - 0.5, color=GRID, lw=0.8)
        prev = (split, cell)
        labels.append(f"{cell}  ({split}, {token})")
    ax.set_yticks(range(len(items)), labels)
    for t, lab in zip(ax.get_yticklabels(), items):
        t.set_color(TOKEN_COLOR[lab[1]] if lab[1] != "fields" else INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("zero-shot accuracy (training half, L 2-8, final evaluation)", fontsize=9, color=INK2)
    ax.tick_params(labelsize=8.5, colors=INK2, length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], ls="", marker="o", ms=8, color=INK2),
               Line2D([], [], ls="", marker="D", ms=7, mfc="none", mec=INK2)],
              ["episodes no trained cell's script answers (mean; small dots: seeds)", "all episodes (mean)"],
              loc="upper left", bbox_to_anchor=(0.0, -0.09), ncol=2, fontsize=8, frameon=False)
    ax.set_title("Held-out cells: zero-shot accuracy by token (blue fields, orange one-hot, green random code)",
                 fontsize=11, color=INK, loc="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = out / "heldout_summary.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_breakdown(runs: dict, out: Path) -> Path:
    items = [(s, t, c) for s, t in CONDITIONS if (s, t) in runs and s != "full" for c in SPLITS[s]]
    if not items:
        return None
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(items) + 1.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    kinds = ["self", "row", "col", "other", "none"]
    kind_color = {"self": "#1baf7a", "row": "#2a78d6", "col": "#eb6834", "other": "#8a8984", "none": "#d6d5d0"}
    kind_label = {"self": "follows its own script (jumps right, answer wrong)",
                  "row": "follows a cell of its row (the distance field ignored)",
                  "col": "follows a cell of its column (start or direction ignored)",
                  "other": "follows another cell", "none": "follows no cell's script"}
    labels = []
    for i, (split, token, cell) in enumerate(items):
        b = breakdown_of(runs[(split, token)], cell)
        nb = neighbours(cell)
        f = b["follow"]
        # shares of the wrong episodes (an episode that follows several scripts counts for each, then rescaled)
        parts = {"self": f.get(cell, 0), "row": sum(f.get(c, 0) for c in nb["row"]),
                 "col": sum(f.get(c, 0) for c in nb["col"]),
                 "other": sum(v for c, v in f.items() if c not in nb["row"] + nb["col"] + ("none", cell)),
                 "none": f.get("none", 0)}
        scale = sum(parts.values())
        x = 0.0
        for k in kinds:
            w = (parts[k] / scale if scale else 0.0) * (b["wrong"] / b["n"] if b["n"] else 0.0)
            ax.barh(i, w, left=x, color=kind_color[k], height=0.62, edgecolor=SURFACE, lw=1,
                    label=kind_label[k] if i == 0 else None)
            x += w
        top = sorted(((v, c) for c, v in f.items() if c not in ("none", cell) and v >= 0.01 * max(b["wrong"], 1)),
                     reverse=True)[:2]
        note = ", ".join(f"{c} {v / max(b['wrong'], 1):.0%}" for v, c in top)
        ax.text(x + 0.01, i, f"error {b['wrong'] / max(b['n'], 1):.2f}" + (f"; most often {note}" if note else ""),
                va="center", fontsize=8, color=INK2)
        labels.append(f"{cell}  ({split}, {token})")
    ax.set_yticks(range(len(items)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.45)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("fraction of the held-out cell's episodes (training half, L 2-8, all seeds)", fontsize=9,
                  color=INK2)
    ax.tick_params(labelsize=8.5, colors=INK2, length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower left", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.01, 0.0))
    ax.set_title("Wrong episodes of the held-out cells, by whose script the executed jumps follow", fontsize=11,
                 color=INK, loc="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = out / "breakdown.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_lengths(runs: dict, out: Path) -> Path:
    items = [(s, c) for s in ("main", "split2", "split3") for c in SPLITS[s] if (s, "fields") in runs]
    if not items:
        return None
    Ls = sorted({r["L"] for rs in runs.values() for r0 in rs for r in r0["final"]["rows"]})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=SURFACE, sharey=True)
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#52514e"]
    for ax, half in zip(axes, ("train", "test_region")):
        ax.set_facecolor(SURFACE)
        for j, (split, cell) in enumerate(items):
            ys = [np.mean([acc_of(r["final"]["rows"], cell, half, (L,)) for r in runs[(split, "fields")]]) for L in Ls]
            ax.plot(Ls, ys, marker="o", ms=4, lw=1.5, color=pal[j % len(pal)], label=f"{cell} ({split})")
        ax.set_title(f"{'training' if half == 'train' else 'test'} half", fontsize=10, color=INK, loc="left")
        ax.set_xticks(Ls)
        ax.set_xlabel("L (12 never trained)", fontsize=9, color=INK2)
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(labelsize=8.5, colors=INK2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("zero-shot accuracy (fields token, mean over seeds)", fontsize=9, color=INK2)
    axes[1].legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Held-out cells against the route length", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out / "lengths.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def report_runs(runs: dict) -> list[str]:
    lines = ["accuracy on the training half, L 2-8 (strict), per seed; * = held out"]
    for (split, token) in [c for c in CONDITIONS if c in runs]:
        rs = runs[(split, token)]
        lines.append(f"\n== {cond_label(split, token)}; runs " + ", ".join(r["dir"].name for r in rs))
        lines.append(f"  steps: " + ", ".join(f"s{r['seed']} {r['final']['step']} ({r['final']['stop']})" for r in rs))
        for cell in CELL_NAMES:
            vals = [acc_of(r["final"]["rows"], cell) for r in rs]
            mark = "*" if cell in SPLITS[split] else " "
            lines.append(f"  {cell:>10s}{mark} " + "  ".join(f"{v:.3f}" for v in vals) + f"   mean {np.mean(vals):.3f}")
        for cell in SPLITS[split]:
            accs = [held_out_accs(r, cell) for r in rs]
            lines.append(f"  {cell} zero-shot: all episodes " + "  ".join(f"{a['all']:.3f}" for a in accs) +
                         "; episodes no trained cell's script answers " + "  ".join(f"{a['new']:.3f}" for a in accs) +
                         f" (the others {np.mean([a['shared'] for a in accs]):.0%})")
            b = breakdown_of(rs, cell)
            top = sorted(((v, c) for c, v in b["follow"].items()), reverse=True)
            lines.append(f"  {cell} wrong {b['wrong']} / {b['n']}; follow: " + ", ".join(f"{c} {v}" for v, c in top))
    return lines


def plot_runs(dirs, out: Path) -> list:
    runs = load_runs(dirs)
    out.mkdir(parents=True, exist_ok=True)
    paths = [plot_maps(runs, out), plot_summary(runs, out), plot_curves(runs, out), plot_breakdown(runs, out),
             plot_lengths(runs, out)]
    (out / "report.txt").write_text("\n".join(report_runs(runs)) + "\n")
    return [p for p in paths if p is not None] + [out / "report.txt"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=Path, default=None)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.check:
        print(plot_check(args.check.expanduser()))
    if args.runs:
        if args.out is None:
            ap.error("--runs needs --out")
        for p in plot_runs(args.runs, args.out.expanduser()):
            print(p)


if __name__ == "__main__":
    main()
