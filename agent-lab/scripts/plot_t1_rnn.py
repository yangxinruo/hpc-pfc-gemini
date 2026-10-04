"""Figures for scripts/t1_rnn_train.py runs (reads summary.json, outputs.npz, train_log.jsonl; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_t1_rnn --run-dirs <run dir> [<run dir> ...] [--out DIR]

With one run directory (figures go to <run dir>/figures/):
    t1_rnn_training.png   (a) training losses (velocity, answer) vs optimizer step; (b) validation
                          accuracy: teacher-forced answer, closed-loop answer, closed-loop per-step action
    t1_rnn_test.png       test set, new placements. (a) accuracy vs k: closed loop, teacher forcing, the two
                          cuts, the hand-set ceiling and chance; (b) closed-loop counting by k: share of trials
                          that stop at k, too early, too late, or make another move; (c) imagined-velocity noise:
                          closed-loop accuracy vs k next to P(net extra moves = 0) (dashed, the hand-set
                          prediction); (d) closed-loop walks: displacement along d vs step for a few trials per k
With several run directories (a sweep; figures go to --out, default <first run dir>/../figures/):
    t1_rnn_rank.png       by readback rank (x; "full" at the right), mean over seeds (bars = sd), one row per
                          room: closed-loop accuracy; accuracy when the walk ended at the destination (reading
                          the item); share of walks that ended at the destination (counting). Series: learned V,
                          learned V with its own readback learning rate (train.lr_readback), fixed random V
    t1_rnn_curves.png     validation closed-loop accuracy vs step, mean over seeds, one line per rank (light to
                          dark = low to high rank, full in orange); rows: rooms, columns: the series above
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.plot_t1_handset import (AQUA, BLUE, BLUE_RAMP, GRID, MUTED, ORANGE, SURFACE, TEXT, TEXT_2,  # noqa: E402
                                     axis_labels, q_colors, style, title)


def load_run(run_dir: Path) -> dict:
    run = {"dir": run_dir, "summary": json.loads((run_dir / "summary.json").read_text())}
    run["arrays"] = np.load(run_dir / "outputs.npz")
    run["log"] = [json.loads(l) for l in (run_dir / "train_log.jsonl").read_text().splitlines()]
    return run


def cond(summary: dict, name: str) -> dict:
    return next(c for c in summary["conditions"] if c["name"] == name)


def legend(ax, **kw):
    if not ax.get_legend_handles_labels()[0]:
        return None
    return ax.legend(frameon=False, fontsize=7.5, labelcolor=TEXT, **kw)


# --- one run -------------------------------------------------------------------------------------

def plot_training(run: dict, out: Path):
    log = run["log"]
    step = [e["step"] for e in log]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax in axes:
        style(ax)
    ax = axes[0]
    ax.plot(step, [e["train"]["velocity"] for e in log], color=BLUE, lw=2, label="velocity (per step)")
    ax.plot(step, [e["train"]["answer"] for e in log], color=ORANGE, lw=2, label="answer")
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy (training batches)")
    axis_labels(ax)
    legend(ax)
    title(ax, "(a) training loss (teacher forcing)")
    ax = axes[1]
    ax.plot(step, [e["val"]["teacher"]["acc"] for e in log], color=ORANGE, lw=2, label="answer, teacher forcing")
    ax.plot(step, [e["val"]["closed"]["acc"] for e in log], color=BLUE, lw=2, label="answer, closed loop")
    ax.plot(step, [e["val"]["closed"]["step_acc"] for e in log], color=AQUA, lw=2, label="action per step, closed loop")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("accuracy (validation placements)")
    axis_labels(ax)
    legend(ax, loc="lower right")
    title(ax, "(b) validation")
    s = run["summary"]
    fig.suptitle(_run_label(s), x=0.01, ha="left", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "t1_rnn_training.png", dpi=150, facecolor="white")
    plt.close(fig)


def _run_label(s: dict) -> str:
    c = s["config"]
    return (f"{c['hpc']['dim']}D room {c['t1']['env_size']}, K = {c['task']['n_items']}, {c['pfc']['cell']} "
            f"H = {c['pfc']['hidden']}, readback {s['readback']}, seed {s['seed']}")


def _displacement(run: dict) -> np.ndarray:
    """Closed-loop displacement along d after each step, (T + 1, n), from the recorded flat addresses."""
    s, a = run["summary"], run["arrays"]
    c = s["config"]
    dim, side = c["hpc"]["dim"], math.prod(c["hpc"]["periods"])
    flat = a["closed/path_flat"].astype(np.int64)
    pos = flat[..., None] if dim == 1 else np.stack([flat // side, flat % side], axis=-1)
    start = a["test/start"].reshape(-1, dim)
    d = a["test/direction"].reshape(-1, dim)
    rel = (pos - start[None] + side // 2) % side - side // 2
    return np.einsum("tnd,nd->tn", rel, d)


def plot_test(run: dict, out: Path):
    s, a = run["summary"], run["arrays"]
    ks = np.array([r["k"] for r in cond(s, "closed")["by_k"]])
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    for ax in axes:
        style(ax)

    ax = axes[0]
    ax.axhline(1.0, color=MUTED, lw=1.2, ls="--")
    ax.text(ks[0], 0.985, "hand-set ceiling", va="top", fontsize=7.5, color=TEXT_2)
    ax.axhline(s["chance"], color=MUTED, lw=1.2, ls=":")
    for name, color, lab in (("teacher", ORANGE, "teacher forcing"), ("closed", BLUE, "closed loop"),
                             ("cut_readback", AQUA, "closed, readback cut"),
                             ("cut_velocity", TEXT_2, "closed, velocity cut")):
        ax.plot(ks, [r["acc"] for r in cond(s, name)["by_k"]], "o-", color=color, lw=2, ms=4, label=lab)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("k (steps)")
    ax.set_ylabel("answer accuracy")
    axis_labels(ax)
    legend(ax, loc="center right")
    title(ax, "(a) test accuracy (new placements)")

    ax = axes[1]
    k_all, ce, other = a["test/k"], a["closed/count_err"], a["closed/n_other"] > 0
    parts = [("stops at k", ~other & (ce == 0), BLUE), ("too early", ~other & (ce < 0), BLUE_RAMP[0]),
             ("too late", ~other & (ce > 0), ORANGE), ("other move", other, MUTED)]
    bottom = np.zeros(len(ks))
    for lab, mask, color in parts:
        frac = np.array([mask[k_all == k].mean() for k in ks])
        ax.bar(ks, frac, bottom=bottom, color=color, width=0.8, label=lab, edgecolor=SURFACE, linewidth=1)
        bottom += frac
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("k (steps)")
    ax.set_ylabel("share of trials")
    axis_labels(ax)
    legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, handlelength=1.2, columnspacing=1.0)
    title(ax, "(b) closed loop: where PFC stops")

    ax = axes[2]
    noisy = [c for c in s["conditions"] if c["q"] is not None]
    colors = q_colors([c["q"] for c in noisy])
    for c in noisy:
        ax.plot(ks, [r["acc"] for r in c["by_k"]], "o-", color=colors[c["q"]], lw=2, ms=3.5, label=f"q = {c['q']:g}")
        ax.plot(ks, [r["p_zero"] for r in c["by_k"]], "--", color=colors[c["q"]], lw=1.2)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("k (steps)")
    ax.set_ylabel("answer accuracy (closed loop)")
    axis_labels(ax)
    legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, handlelength=1.2, columnspacing=1.0)
    title(ax, "(c) imagined-velocity noise (dashed: prediction)")

    ax = axes[3]
    disp = _displacement(run)
    T = disp.shape[0] - 1
    show = [k for k in (ks[0], ks[len(ks) // 3], ks[2 * len(ks) // 3], ks[-1])]
    kc = dict(zip(show, [BLUE_RAMP[2], BLUE_RAMP[4], BLUE_RAMP[7], BLUE_RAMP[9]]))
    for k in show:
        idx = np.flatnonzero(k_all == k)[:12]
        jitter = np.linspace(-0.12, 0.12, len(idx))
        for j, dj in zip(idx, jitter):
            ax.plot(np.arange(T + 1), disp[:, j] + dj, color=kc[k], lw=1, alpha=0.7)
        ax.plot([0, k, T], [0, k, k], color=kc[k], lw=1.2, ls="--")
        ax.text(T + 0.3, k, f"k = {k}", va="center", fontsize=7.5, color=TEXT)
    ax.set_xlim(0, T + 2.5)
    ax.set_xlabel("step t")
    ax.set_ylabel("displacement along d")
    axis_labels(ax)
    title(ax, "(d) closed-loop walks (dashed: correct)")

    fig.suptitle(_run_label(s), x=0.01, ha="left", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "t1_rnn_test.png", dpi=150, facecolor="white")
    plt.close(fig)


# --- a sweep -------------------------------------------------------------------------------------

def _rank_of(s: dict) -> tuple[float, str]:
    r = s["config"]["pfc"]["readback_rank"]
    return (math.inf if r is None else r), s["config"]["pfc"]["readback_v"]


def _family(s: dict) -> str:
    """Series of a run: "random V", or "learned V" with the readback learning rate when it differs from lr."""
    rank, v = _rank_of(s)
    if rank != math.inf and v == "random":
        return "random V"
    tr = s["config"]["train"]
    lr_rb = s["config"].get("resolved", {}).get("lr_readback") or tr.get("lr_readback") or tr.get("lr_readback_v")
    return "learned V" if not lr_rb or lr_rb == tr["lr"] else f"learned V, readback lr {lr_rb:g}"


FAMILY_STYLE = {"learned V": (BLUE, "-"), "random V": (AQUA, "--")}


def _family_style(fam: str):
    return FAMILY_STYLE.get(fam, (ORANGE, "-"))


def plot_rank(runs: list[dict], out: Path):
    """Rows: rooms (1D, 2D); columns: closed-loop accuracy, accuracy | walk ended at destination, walk ended
    at destination. Series: learned V (lr), learned V (readback lr), random V; full readback as a square."""
    groups = defaultdict(list)                          # (dim, family, rank) -> summaries
    for run in runs:
        s = run["summary"]
        groups[(s["config"]["hpc"]["dim"], _family(s), _rank_of(s)[0])].append(s)
    dims = sorted({k[0] for k in groups})
    fams = sorted({k[1] for k in groups}, key=lambda f: (f != "learned V", f == "random V", f))
    finite = sorted({k[2] for k in groups if k[2] != math.inf})
    xpos = {r: i for i, r in enumerate(finite)}
    xpos[math.inf] = len(finite) + 0.5
    metrics = [("acc", "closed-loop accuracy"), ("acc_given_addr_ok", "accuracy | walk ended at destination"),
               ("addr_ok", "walk ended at destination")]
    fig, axes = plt.subplots(len(dims), 3, figsize=(15, 3.9 * len(dims)), squeeze=False)
    for row, dim in zip(axes, dims):
        for j, (ax, (key, ttl)) in enumerate(zip(row, metrics)):
            style(ax)
            for f_i, fam in enumerate(fams):
                color, ls = _family_style(fam)
                ranks = sorted(r for (d, f, r) in groups if d == dim and f == fam)
                if not ranks:
                    continue
                vals = [[cond(s, "closed")["overall"][key] or 0.0 for s in groups[(dim, fam, r)]] for r in ranks]
                m, sd = np.array([np.mean(v) for v in vals]), np.array([np.std(v) for v in vals])
                dx = 0.08 * (f_i - (len(fams) - 1) / 2)
                fin = [i for i, r in enumerate(ranks) if r != math.inf]
                ax.errorbar([xpos[ranks[i]] + dx for i in fin], m[fin], yerr=sd[fin], color=color, ls=ls, lw=2,
                            marker="o", ms=4, capsize=2, label=fam)
                if math.inf in ranks:
                    i = ranks.index(math.inf)
                    ax.errorbar([xpos[math.inf] + dx], [m[i]], yerr=[sd[i]], color=color, marker="s", ms=6,
                                capsize=2, ls="none")
            ax.set_xticks(list(xpos.values()), [str(r) for r in finite] + ["full"])
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel("readback rank r")
            ax.set_ylabel(key.replace("_", " "))
            axis_labels(ax)
            title(ax, f"({'abcdef'[3 * dims.index(dim) + j]}) {dim}D: {ttl}")
        legend(row[0], loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "t1_rnn_rank.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_curves(runs: list[dict], out: Path):
    """Validation closed-loop accuracy vs step, mean over seeds; rows: rooms, columns: series (as plot_rank)."""
    dims = sorted({r["summary"]["config"]["hpc"]["dim"] for r in runs})
    fams = sorted({_family(r["summary"]) for r in runs}, key=lambda f: (f != "learned V", f == "random V", f))
    fig, axes = plt.subplots(len(dims), len(fams), figsize=(6 * len(fams), 3.8 * len(dims)), squeeze=False)
    ranks = sorted({_rank_of(r["summary"])[0] for r in runs} - {math.inf})
    ramp = np.linspace(0, len(BLUE_RAMP) - 1, len(ranks)).round().astype(int)
    color = {r: BLUE_RAMP[i] for r, i in zip(ranks, ramp)}
    color[math.inf] = ORANGE
    for row, dim in zip(axes, dims):
        for ax, fam in zip(row, fams):
            style(ax)
            curves = defaultdict(list)
            for run in runs:
                s = run["summary"]
                if s["config"]["hpc"]["dim"] != dim or _family(s) != fam:
                    continue
                curves[_rank_of(s)[0]].append(([e["step"] for e in run["log"]], [e["val"]["closed"]["acc"] for e in run["log"]]))
            for rank in sorted(curves):
                steps = curves[rank][0][0]
                m = np.mean([c[1] for c in curves[rank]], axis=0)
                ax.plot(steps, m, color=color[rank], lw=2, label="full" if rank == math.inf else f"r = {rank}")
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel("optimizer step")
            ax.set_ylabel("validation accuracy, closed loop")
            axis_labels(ax)
            legend(ax, loc="lower right", ncol=2)
            title(ax, f"{dim}D, {fam} (mean over seeds)")
    fig.tight_layout()
    fig.savefig(out / "t1_rnn_curves.png", dpi=150, facecolor="white")
    plt.close(fig)


def _sort_key(name: str):
    if name == "full":
        return (1, 0, "")
    r, v = name[1:].split("_")
    return (0, int(r), v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runs = [load_run(Path(d)) for d in args.run_dirs]
    if len(runs) == 1:
        out = Path(args.out) if args.out else runs[0]["dir"] / "figures"
        out.mkdir(parents=True, exist_ok=True)
        plot_training(runs[0], out)
        plot_test(runs[0], out)
    else:
        out = Path(args.out) if args.out else runs[0]["dir"].parent / "figures"
        out.mkdir(parents=True, exist_ok=True)
        plot_rank(runs, out)
        plot_curves(runs, out)
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
