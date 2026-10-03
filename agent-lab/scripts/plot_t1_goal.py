"""Figures for scripts/t1_goal.py runs (reads summary.json and outputs_seed*.npz; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_t1_goal --run-dirs <1D run dir> <2D run dir> \
        [--t0-run-dirs <T0 1D run dir> <T0 2D run dir>]

Writes into <first run dir>/figures/ (or --out):
    t1_goal_v1.png   variant 1 "jump by content". (a) recall right and answer right (full readback) vs cue
                     noise f, 1D solid / 2D dashed, T0's noisy-cue recall of the same environment size as
                     reference (if --t0-run-dirs); (b, c) the jump's mismatch ||e||^2 / Ns per query (full
                     readback), right vs wrong recalls, with 4 f; (d) AUC of detecting a wrong recall from the
                     mismatch estimate vs readback rank; (e) answer accuracy vs readback rank, recall right as
                     a reference (answers above it are right despite a wrong recall)
    t1_goal_v2.png   variant 2 "walk until it matches". (a) 1D example: mismatch estimate along one walk
                     (largest k) for several readbacks, theta and the target step; (b, c) exact: P(stop exactly
                     at the target) vs k by readback rank, prediction p_v2_right dashed; (d) never-stored
                     target: share of walks that stop (falsely) by rank; (e, f) target noise f: P(right) over
                     all k vs f, prediction dashed; (g, h) imagined-velocity noise q: P(right) vs k (full
                     readback), prediction P(first reaching the target at step k) dashed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-3, the blue ordinal ramp for ordered levels
# (readback rank, f, q), text and surface tokens. The full readback is not a rank: it gets slot 2.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TEXT, TEXT_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a9a8a2", "#e4e3df", "#fcfcfb"
BLUE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
             "#104281", "#0d366b"]
DIM_STYLE = {1: "-", 2: "--"}
DIM_MARK = {1: "o", 2: "s"}


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=9.5, color=TEXT)


def labels(ax, x, y, size=8.5):
    ax.set_xlabel(x, color=TEXT_2, fontsize=size)
    ax.set_ylabel(y, color=TEXT_2, fontsize=size)


def legend(ax, handles=None, **kw):
    kw = {"fontsize": 7.5, "frameon": False, "labelcolor": TEXT, **kw}
    return ax.legend(handles=handles, **kw) if handles else ax.legend(**kw)


def ordinal(levels):
    """Ordinal blue steps, lighter for smaller levels."""
    steps = np.linspace(1, len(BLUE_RAMP) - 1, len(levels)).round().astype(int)
    return {lv: BLUE_RAMP[i] for lv, i in zip(levels, steps)}


def load(run_dir: Path):
    summary = json.loads((run_dir / "summary.json").read_text())
    arrays = {s: np.load(run_dir / f"outputs_seed{s}.npz") for s in summary["seeds"]}
    return summary, arrays


def rows(summary: dict, variant: str, name: str) -> list[dict]:
    return [next(c for c in summary["per_seed"][str(s)][variant] if c["name"] == name) for s in summary["seeds"]]


def first(summary: dict) -> dict:
    return summary["per_seed"][str(summary["seeds"][0])]


def rank_x(names: list[str], ranks: dict) -> dict:
    """x positions for readbacks: log2(rank); 'full' one and a half octaves past the largest rank."""
    r_max = max(r for r in ranks.values() if r is not None)
    return {nm: (np.log2(ranks[nm]) if ranks[nm] is not None else np.log2(r_max) + 1.5) for nm in names}


def by_rank(names: list[str], ranks: dict) -> list[str]:
    """Readbacks in x order: ranks ascending, then 'full'."""
    x = rank_x(names, ranks)
    return sorted(names, key=lambda nm: x[nm])


def rank_axis(ax, names, ranks):
    x = rank_x(names, ranks)
    ax.set_xticks([x[nm] for nm in names])
    ax.set_xticklabels([str(ranks[nm]) if ranks[nm] is not None else "full" for nm in names])


def mean_sd(vals):
    a = np.array([np.nan if v is None else v for v in vals], dtype=float)
    return np.nanmean(a), np.nanstd(a)


def t0_recall(t0_dirs: list[Path], dim: int, env_size: int):
    """T0's noisy-cue position recall (mean over seeds) at the same environment size, or None."""
    for d in t0_dirs:
        s = json.loads((d / "summary.json").read_text())
        if s["config"]["hpc"]["dim"] != dim:
            continue
        per_f = {}
        for seed in s["seeds"]:
            for env in s["per_seed"][str(seed)]["envs"]:
                if env.get("size") == env_size and "noisy_cue" in env:
                    for r in env["noisy_cue"]:
                        per_f.setdefault(r["flip"], []).append(r["full_pos_acc"])
        if per_f:
            fs = sorted(per_f)
            return np.array(fs), np.array([np.mean(per_f[f]) for f in fs])
    return None


# --- variant 1 ------------------------------------------------------------------------------------

def plot_v1(runs: dict, t0_dirs: list[Path], out: Path):
    fig = plt.figure(figsize=(15, 8.4))
    gs = fig.add_gridspec(2, 6, hspace=0.42, wspace=0.9)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])]
    for ax in axes:
        style(ax)

    # (a) recall and answer vs f
    ax = axes[0]
    for dim, (summary, _) in runs.items():
        conds = [c for c in first(summary)["variant1"] if c["f"] is not None]
        fs = np.array([c["f"] for c in conds])
        for key, color, lab in (("recall_ok", BLUE, "recall right"), ("acc", ORANGE, "answer right (full)")):
            ms = [mean_sd([r[key] if key == "recall_ok" else r[key]["full"] for r in rows(summary, "variant1", c["name"])])
                  for c in conds]
            ax.errorbar(fs, [m for m, _ in ms], yerr=[s for _, s in ms], color=color, ls=DIM_STYLE[dim], lw=2,
                        marker=DIM_MARK[dim], ms=5, capsize=2, label=f"{lab}, {dim}D")
        ref = t0_recall(t0_dirs, dim, summary["config"]["t1"]["env_size"])
        if ref is not None:
            ax.plot(ref[0], ref[1], ls="none", marker=DIM_MARK[dim], ms=9, mfc="none", mec=TEXT_2, mew=1.2,
                    label=f"T0 noisy-cue recall, {dim}D")
    ax.set_ylim(-0.03, 1.05)
    labels(ax, "cue noise f (fraction of X's bits flipped)", "share of queries")
    legend(ax, loc="lower left")
    title(ax, "(a) recall by pattern completion, and the answer")

    # (b, c) jump mismatch, right vs wrong recall (full readback)
    rng = np.random.default_rng(0)
    for ax, dim in zip(axes[1:3], (1, 2)):
        if dim not in runs:
            ax.set_visible(False)
            continue
        summary, arrays = runs[dim]
        conds = [c for c in first(summary)["variant1"] if c["f"] is not None]
        i_full = first(summary)["readbacks"].index("full")
        for c in conds:
            key = "v1/" + c["name"].replace("=", "")
            mm = np.concatenate([arrays[s][f"{key}/mismatch"][i_full] for s in summary["seeds"]])
            ok = np.concatenate([arrays[s][f"{key}/recall_ok"] for s in summary["seeds"]])
            for sel, color, n_max in ((ok, BLUE, 400), (~ok, ORANGE, 400)):
                v = mm[sel]
                if v.size > n_max:
                    v = rng.choice(v, n_max, replace=False)
                jit = rng.uniform(-0.025, 0.025, v.size)
                ax.scatter(c["f"] + jit + (0.03 if color == ORANGE else -0.03), v, s=6, color=color, alpha=0.35,
                           linewidths=0)
        fl = np.linspace(0, 0.42, 50)
        ax.plot(fl, 4 * fl, color=TEXT_2, lw=1, ls=":")
        ax.text(0.41, 4 * 0.41 - 0.12, "4f", fontsize=8, color=TEXT_2, ha="right", va="top")
        ax.set_ylim(-0.08, 3.0)
        labels(ax, "cue noise f", "jump mismatch ||e||² / Ns")
        legend(ax, [Line2D([], [], ls="none", marker="o", ms=5, color=BLUE, label="recall right"),
                    Line2D([], [], ls="none", marker="o", ms=5, color=ORANGE, label="recall wrong")],
               loc="upper left")
        title(ax, f"({'b' if dim == 1 else 'c'}) {dim}D: mismatch at the jump (full; ≤ 400 per group)")

    # (d) AUC vs rank; (e) answer accuracy vs rank
    s_any = next(iter(runs.values()))[0]
    ranks = first(s_any)["ranks"]
    names = by_rank(first(s_any)["readbacks"], ranks)
    x = rank_x(names, ranks)
    fs_all = [c["f"] for c in first(s_any)["variant1"] if c["f"]]
    fcol = ordinal(fs_all)
    for dim, (summary, _) in runs.items():
        for f in fs_all:
            name = f"f={f:g}"
            rs = rows(summary, "variant1", name)
            if all(r["n_recall_wrong"] < 5 for r in rs):
                continue
            auc = [mean_sd([r["auc_detect_wrong"][nm] for r in rs])[0] for nm in names]
            axes[3].plot([x[nm] for nm in names], auc, color=fcol[f], ls=DIM_STYLE[dim], marker=DIM_MARK[dim], ms=4,
                         lw=1.8, label=f"f = {f:g}, {dim}D")
            acc = [mean_sd([r["acc"][nm] for r in rs])[0] for nm in names]
            axes[4].plot([x[nm] for nm in names], acc, color=fcol[f], ls=DIM_STYLE[dim], marker=DIM_MARK[dim], ms=4,
                         lw=1.8, label=f"f = {f:g}, {dim}D")
            rec = mean_sd([r["recall_ok"] for r in rs])[0]
            axes[4].plot([x[names[0]], x["full"]], [rec, rec], color=fcol[f], ls=":", lw=1)
    for ax in axes[3:]:
        rank_axis(ax, names, ranks)
    axes[3].axhline(0.5, color=TEXT_2, lw=1, ls=":")
    axes[3].set_ylim(0.4, 1.02)
    labels(axes[3], "readback rank", "AUC (wrong recall has larger mismatch)")
    legend(axes[3], loc="lower right", ncol=2)
    title(axes[3], "(d) detecting a wrong recall from the readback (f with ≥ 5 wrong recalls per seed)")
    labels(axes[4], "readback rank", "answer right")
    legend(axes[4], loc="center", ncol=2)
    title(axes[4], "(e) answer accuracy by readback; dotted = recall right (same f),\n"
                   "     the gap above it = answers right despite a wrong recall")

    fig.suptitle("T1 second form, variant 1 'jump by content' (hand-set PFC; mean over seeds)", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    fig.savefig(out / "t1_goal_v1.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# --- variant 2 ------------------------------------------------------------------------------------

def k_axis(ax, ks, dim):
    if dim == 1:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
    labels(ax, "k (steps to the target)", "P(stops exactly at the target)")


def plot_v2(runs: dict, out: Path):
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.6), gridspec_kw={"hspace": 0.4, "wspace": 0.28})
    axes = axes.ravel()
    for ax in axes:
        style(ax)
    s_any = next(iter(runs.values()))[0]
    ranks = first(s_any)["ranks"]
    names = by_rank(first(s_any)["readbacks"], ranks)
    low = [nm for nm in names if nm != "full"]
    rcol = {**ordinal(low), "full": ORANGE}
    rb_label = lambda nm: "full readback" if nm == "full" else f"rank {ranks[nm]}"
    handles = [Line2D([], [], color=rcol[nm], marker="o", ms=5, lw=1.2, ls="--", label=rb_label(nm)) for nm in names]
    handles += [Line2D([], [], color=TEXT_2, ls="none", marker="o", ms=5, label="dots: simulated"),
                Line2D([], [], color=TEXT_2, ls="--", lw=1.2, label="dashed: predicted")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=len(handles), fontsize=8,
               frameon=False, labelcolor=TEXT, handlelength=2.2, columnspacing=1.4)
    theta = first(s_any)["theta"]

    # (a) example trace
    ax = axes[0]
    dim = 1 if 1 in runs else 2
    summary, arrays = runs[dim]
    a = arrays[summary["seeds"][0]]
    order = first(summary)["readbacks"]          # row order of the stored arrays
    tr = a["v2/exact/example_trace"]
    ex = int(a["v2/exact/example_index"])
    k_ex = int(a["queries/k"][ex])
    show = [nm for nm in ("r1", "r8", "r32", "full") if nm in names]
    for nm in show:
        y = tr[order.index(nm)]
        stop = int(a["v2/exact/stop_t"][order.index(nm), ex])
        n_t = stop if stop > 0 else int(np.sum(~np.isnan(y)))           # a readback walks until it stops
        t = np.arange(1, n_t + 1)
        ax.plot(t, y[:n_t], color=rcol[nm], lw=1.6 if nm == "full" else 0.9, zorder=3 if nm == "full" else 2)
        if stop > 0:
            ax.plot([stop], [y[stop - 1]], marker="v", ms=8, color=rcol[nm], mec=SURFACE, mew=1, zorder=4)
    ax.axhline(theta, color=TEXT_2, lw=1, ls="--")
    ax.text(1, theta + 0.05, f"θ = {theta:g}", fontsize=8, color=TEXT_2)
    ax.axvline(k_ex, color=TEXT_2, lw=1, ls=":")
    ax.text(k_ex, 3.9, "target ", fontsize=8, color=TEXT_2, va="top", ha="right")
    ax.set_xlim(0, k_ex + 3)
    ax.set_ylim(-0.1, 4.0)
    labels(ax, "imagined step t", "mismatch estimate from the readback")
    title(ax, f"(a) {dim}D, one walk (k = {k_ex}; {', '.join(rb_label(nm) for nm in show)});\n"
              "     ▼ = where each readback stops")

    # (b, c) exact: P(right) vs k by rank, with prediction
    for ax, dim in zip(axes[1:3], (1, 2)):
        if dim not in runs:
            ax.set_visible(False)
            continue
        summary, _ = runs[dim]
        ks = first(summary)["k_values"]
        rs = rows(summary, "variant2", "exact")
        for nm in names:
            sim = [mean_sd([r["by_k"][i]["right"][nm] for r in rs])[0] for i in range(len(ks))]
            pred = rs[0]["pred_right"][nm]
            ax.plot(ks, pred, color=rcol[nm], lw=1.2, ls="--")
            ax.plot(ks, sim, color=rcol[nm], ls="none", marker="o", ms=4)
        k_axis(ax, ks, dim)
        ax.set_ylim(-0.03, 1.05)
        title(ax, f"({'b' if dim == 1 else 'c'}) {dim}D, exact target, by readback")

    # (d) never-stored target: false stops by rank
    ax = axes[3]
    x = rank_x(names, ranks)
    for dim, (summary, _) in runs.items():
        rs = rows(summary, "variant2", "novel_target")
        for key, color, lab in (("false_in_env", BLUE, "stops in the environment"),
                                ("false_out_env", AQUA, "stops outside")):
            v = [mean_sd([r["total"][key][nm] for r in rs])[0] for nm in names]
            ax.plot([x[nm] for nm in names], v, color=color, ls=DIM_STYLE[dim], marker=DIM_MARK[dim], ms=4, lw=1.8,
                    label=f"{lab}, {dim}D")
    rank_axis(ax, names, ranks)
    ax.set_ylim(-0.03, 1.05)
    labels(ax, "readback rank", "share of walks")
    legend(ax, loc="upper right")
    title(ax, "(d) control: a never-stored target (every stop is false)")

    # (e, f) target noise f
    for ax, dim in zip(axes[4:6], (1, 2)):
        if dim not in runs:
            ax.set_visible(False)
            continue
        summary, _ = runs[dim]
        conds = [c for c in first(summary)["variant2"] if c["f"] is not None and c["q"] is None]
        fs = [c["f"] for c in conds]
        for nm in [n for n in ("r1", "r4", "r16", "r64", "full") if n in names]:
            sim = [mean_sd([r["total"]["right"][nm] for r in rows(summary, "variant2", c["name"])])[0] for c in conds]
            pred = [np.mean(c["pred_right"][nm]) for c in conds]
            ax.plot(fs, pred, color=rcol[nm], lw=1.2, ls="--")
            ax.plot(fs, sim, color=rcol[nm], ls="none", marker="o", ms=5)
        ax.axvline(theta / 4, color=TEXT_2, lw=1, ls=":")
        ax.text(theta / 4, 1.02, " f = θ/4", fontsize=8, color=TEXT_2, va="top")
        ax.set_ylim(-0.03, 1.05)
        labels(ax, "target noise f", "P(stops exactly at the target), all k")
        title(ax, f"({'e' if dim == 1 else 'f'}) {dim}D, target noise (ranks 1, 4, 16, 64 and full)")

    # (g, h) velocity noise q
    for ax, dim in zip(axes[6:8], (1, 2)):
        if dim not in runs:
            ax.set_visible(False)
            continue
        summary, _ = runs[dim]
        ks = first(summary)["k_values"]
        conds = [c for c in first(summary)["variant2"] if c["q"] is not None]
        qcol = ordinal([c["q"] for c in conds])
        for c in conds:
            rs = rows(summary, "variant2", c["name"])
            ms = [mean_sd([r["by_k"][i]["right"]["full"] for r in rs]) for i in range(len(ks))]
            ax.plot(ks, c["pred_right"]["full"], color=qcol[c["q"]], lw=1.2, ls="--")
            ax.errorbar(ks, [m for m, _ in ms], yerr=[s for _, s in ms], color=qcol[c["q"]], ls="none", marker="o",
                        ms=4, capsize=2, label=f"q = {c['q']:g}")
        k_axis(ax, ks, dim)
        ax.set_ylim(-0.03, 1.05)
        legend(ax, loc="lower left")
        title(ax, f"({'g' if dim == 1 else 'h'}) {dim}D, imagined-velocity noise (full readback)")

    fig.suptitle("T1 second form, variant 2 'walk until it matches' (hand-set PFC; mean over seeds; "
                 "bars = sd over seeds)", x=0.01, y=0.995, ha="left", fontsize=11, color=TEXT)
    fig.savefig(out / "t1_goal_v2.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", nargs="+", required=True, type=Path, help="t1_goal run directories (1D and / or 2D)")
    ap.add_argument("--t0-run-dirs", nargs="*", default=[], type=Path, help="T0 runs for the noisy-cue reference")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    runs = {}
    for d in args.run_dirs:
        summary, arrays = load(d)
        runs[summary["config"]["hpc"]["dim"]] = (summary, arrays)
    runs = dict(sorted(runs.items()))
    out = args.out or args.run_dirs[0] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot_v1(runs, args.t0_run_dirs, out)
    plot_v2(runs, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
