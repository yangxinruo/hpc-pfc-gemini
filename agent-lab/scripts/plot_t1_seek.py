"""Figures for T1 variant 2 with a trained PFC (reads summary.json / outputs.npz / train_log.jsonl; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_t1_seek --check-dirs <1D check dir> [<2D check dir>] [--out DIR]
    .venv/bin/python -m scripts.plot_t1_seek --run-dirs <run dir>                       # one trained model
    .venv/bin/python -m scripts.plot_t1_seek --run-dirs <sweep dir>/*_s[0-9] [...] --out DIR   # a sweep

No-training check (scripts/t1_seek_check.py; figures go to <first check dir>/figures/):
    t1_seek_check.png     one row per room, mean over seeds. (a) the hand-set rule with random V of rank r:
                          P(stop exactly at the target) vs k, simulated (solid) and p_v2_right (dashed); (b) content
                          ceiling (full readback, s~ = X projected on the top r_c principal directions of the
                          vocabulary): P(right) for present goals and for absent goals vs r_c; (c) the same:
                          ||e||^2 / Ns at the target and at the positions passed before it (median, min-max band)
                          and theta; (d) velocity noise: P(right) vs k, simulated and p_first_hit_at_k (dashed)
One run (figures go to <run dir>/figures/):
    t1_seek_training.png  (a) training losses (velocity, content) vs step; (b) validation, closed loop: accuracy for
                          present and absent goals, and teacher-forced share of trials with every action right
    t1_seek_test.png      test set, new placements. (a) accuracy vs k for present goals: closed loop and each cut,
                          absent goals at the right; (b) closed-loop outcomes of present goals by k (stacked);
                          (c) velocity noise: accuracy vs k next to p_first_hit_at_k (dashed); (d) teacher-forced
                          ||e||^2 / Ns at the target vs before it (histograms)
A sweep (figures go to --out, default <first run dir>/../figures/; with --check-dirs the hand-set threshold rule
with random V is drawn for comparison):
    t1_seek_rank.png      by readback rank or content rank (whichever differs between the runs; "full" at the
                          right), mean over seeds (bars = sd), one row per room: closed-loop accuracy for present
                          goals, for absent goals, and with the content cut. Color: learned / random V; solid
                          circles: variant 2A, dashed triangles: variant 2B
    t1_seek_curves.png    validation closed-loop accuracy vs step, mean over seeds, one line per rank
Groups of runs to compare (--group LABEL DIR [DIR ...], repeated; figures go to --out):
    t1_seek_compare.png   one row per room, mean over seeds (band = sd): (a) validation closed-loop accuracy;
                          (b) training velocity loss; (c) training content loss, vs optimizer step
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

from scripts.plot_t1_handset import (AQUA, BLUE, BLUE_RAMP, MUTED, ORANGE, TEXT, TEXT_2, axis_labels,  # noqa: E402
                                     q_colors, style, title)

OUTCOMES = ("right", "target_wrong_count", "false_in_env", "false_out_env", "not_found")
OUTCOME_LABEL = {"right": "right", "target_wrong_count": "target, wrong count", "false_in_env": "false stop in env",
                 "false_out_env": "false stop outside", "not_found": "not found"}
OUTCOME_COLOR = {"right": BLUE, "target_wrong_count": AQUA, "false_in_env": ORANGE, "false_out_env": "#f4a27f",
                 "not_found": MUTED}


def legend(ax, **kw):
    if not ax.get_legend_handles_labels()[0]:
        return None
    return ax.legend(frameon=False, fontsize=7.5, labelcolor=TEXT, **kw)


def rank_colors(keys):
    """Ordinal blue steps for finite ranks (lighter = lower); full in orange."""
    finite = sorted(k for k in keys if k != math.inf)
    steps = np.linspace(1, len(BLUE_RAMP) - 1, max(len(finite), 1)).round().astype(int)
    c = {k: BLUE_RAMP[i] for k, i in zip(finite, steps)}
    c[math.inf] = ORANGE
    return c


# --- no-training check ---------------------------------------------------------------------------

def plot_check(check_dirs: list[Path], out: Path):
    sums = [json.loads((d / "summary.json").read_text()) for d in check_dirs]
    fig, axes = plt.subplots(len(sums), 4, figsize=(19, 3.9 * len(sums)), squeeze=False)
    for row, (ax_row, s) in enumerate(zip(axes, sums)):
        seeds = [str(x) for x in s["seeds"]]
        per = [s["per_seed"][x] for x in seeds]
        dim = s["config"]["hpc"]["dim"]
        ks = np.array(per[0]["k_values"])
        tag = lambda j: f"({'abcdefgh'[4 * row + j]}) {dim}D"

        ax = ax_row[0]
        style(ax)
        names = [n for n in per[0]["readbacks"] if n != "full"]
        rk = {n: per[0]["by_readback"][n]["rank"] for n in names}
        col = rank_colors(rk.values())
        for n in names:
            sim = np.mean([[r["right"] for r in p["by_readback"][n]["by_k"]] for p in per], axis=0)
            pred = per[0]["by_readback"][n]["pred_right"]
            ax.plot(ks, sim, color=col[rk[n]], lw=2, marker="o", ms=3.5, label=f"r = {rk[n]}")
            ax.plot(ks, pred, color=col[rk[n]], lw=1.2, ls="--")
        full = np.mean([[r["right"] for r in p["by_readback"]["full"]["by_k"]] for p in per], axis=0)
        ax.plot(ks, full, color=ORANGE, lw=2, marker="s", ms=3.5, label="full")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("k (steps to the target)")
        ax.set_ylabel("P(stop exactly at the target)")
        axis_labels(ax)
        legend(ax, loc="lower left", ncol=2)
        title(ax, f"{tag(0)}: hand-set rule, random V (dashed: p_v2_right)")

        ax = ax_row[1]
        style(ax)
        rcs = [int(k) for k in per[0]["content"]]
        x = np.arange(len(rcs))
        for part, key, color, lab in (("present", "right", BLUE, "present goals: stop right"),
                                      ("absent", "not_found", AQUA, "absent goals: never stop")):
            v = np.array([[p["content"][str(rc)][part][key] for rc in rcs] for p in per])
            ax.errorbar(x, v.mean(0), yerr=v.std(0), color=color, lw=2, marker="o", ms=4, capsize=2, label=lab)
        ax.set_xticks(x, [str(r) for r in rcs])
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("content rank r_c (s~ = X on the top r_c principal directions)")
        ax.set_ylabel("accuracy, full readback")
        axis_labels(ax)
        legend(ax, loc="lower right")
        title(ax, f"{tag(1)}: content ceiling")

        ax = ax_row[2]
        style(ax)
        for key, color, lab in (("target", BLUE, "at the target"), ("before_target", ORANGE, "positions before it")):
            q = np.array([per[0]["content"][str(rc)]["e_mse"][key] for rc in rcs])
            ax.fill_between(x, q[:, 0], q[:, 2], color=color, alpha=0.18, lw=0)
            ax.plot(x, q[:, 1], color=color, lw=2, marker="o", ms=4, label=lab)
        theta = per[0]["theta"]
        ax.axhline(theta, color=TEXT_2, lw=1, ls=":")
        ax.text(x[-1], theta + 0.04, f"theta = {theta:g}", ha="right", fontsize=7.5, color=TEXT_2)
        ax.set_xticks(x, [str(r) for r in rcs])
        ax.set_xlabel("content rank r_c")
        ax.set_ylabel("||e||^2 / Ns (median, min-max; seed 0)")
        axis_labels(ax)
        legend(ax, loc="upper right")
        title(ax, f"{tag(2)}: CA1 mismatch with a rank-limited s~")

        ax = ax_row[3]
        style(ax)
        qs = list(per[0]["noise"])
        qc = q_colors(qs)
        for qk in qs:
            sim = np.mean([[r["right"] for r in p["noise"][qk]["by_k"]] for p in per], axis=0)
            ax.plot(ks, sim, color=qc[qk], lw=2, marker="o", ms=3.5, label=f"q = {qk}")
            ax.plot(ks, per[0]["noise"][qk]["pred_right"], color=qc[qk], lw=1.2, ls="--")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("k")
        ax.set_ylabel("P(stop exactly at the target)")
        axis_labels(ax)
        legend(ax, loc="lower left")
        title(ax, f"{tag(3)}: velocity noise, full (dashed: first passage)")
    fig.tight_layout()
    fig.savefig(out / "t1_seek_check.png", dpi=150, facecolor="white")
    plt.close(fig)


# --- one run -------------------------------------------------------------------------------------

def load_run(run_dir: Path) -> dict:
    run = {"dir": run_dir, "summary": json.loads((run_dir / "summary.json").read_text())}
    run["arrays"] = np.load(run_dir / "outputs.npz")
    run["log"] = [json.loads(l) for l in (run_dir / "train_log.jsonl").read_text().splitlines()]
    return run


def cond(summary: dict, name: str) -> dict:
    return next(c for c in summary["conditions"] if c["name"] == name)


def _run_label(s: dict) -> str:
    c = s["config"]
    variant = "2A" if s.get("content_source", "state") == "state" else "2B"
    return (f"{c['hpc']['dim']}D, variant {variant}, readback {s['readback']}, content {s['content']}, seed {s['seed']}; "
            f"{c['train']['n_steps']} steps")


def plot_training(run: dict, out: Path):
    log, s = run["log"], run["summary"]
    steps = [e["step"] for e in log]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    style(ax)
    ax.plot(steps, [e["train"]["velocity"] for e in log], color=BLUE, lw=2, label="velocity (cross-entropy)")
    ax.plot(steps, [e["train"]["content"] for e in log], color=ORANGE, lw=2, label="content (||s~ - X||^2 / Ns)")
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("training loss")
    axis_labels(ax)
    legend(ax, loc="upper right")
    title(ax, "(a) training losses")
    ax = axes[1]
    style(ax)
    ax.plot(steps, [e["val"]["closed"]["acc_present"] for e in log], color=BLUE, lw=2, label="closed, present goals")
    if log[0]["val"]["closed"].get("acc_absent") is not None:
        ax.plot(steps, [e["val"]["closed"]["acc_absent"] for e in log], color=AQUA, lw=2, ls="--",
                label="closed, absent goals")
    ax.plot(steps, [e["val"]["teacher"]["seq_ok"] for e in log], color=MUTED, lw=1.5, label="teacher, all actions right")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("validation")
    axis_labels(ax)
    legend(ax, loc="lower right")
    title(ax, "(b) validation (new placements)")
    fig.suptitle(_run_label(s), x=0.01, ha="left", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "t1_seek_training.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_test(run: dict, out: Path):
    s, a = run["summary"], run["arrays"]
    closed = cond(s, "closed")
    ks = np.array([r["k"] for r in closed["by_k"]])
    fig, axes = plt.subplots(1, 4, figsize=(19, 3.9))

    ax = axes[0]
    style(ax)
    series = [("closed", "closed loop", BLUE, "-"), ("cut_content", "cut content (x = 0)", ORANGE, "-"),
              ("cut_readback", "cut readback", AQUA, "--"), ("cut_velocity", "cut velocity", MUTED, ":")]
    for name, lab, color, ls in series:
        c = cond(s, name)
        ax.plot(ks, [r["acc"] for r in c["by_k"]], color=color, lw=2, ls=ls, marker="o", ms=3, label=lab)
        if c["absent"]:
            ax.plot([ks[-1] + 2], [c["absent"]["acc"]], color=color, marker="s", ms=6, ls="none")
    ax.axvline(ks[-1] + 1, color=MUTED, lw=0.8)
    ax.set_xticks(list(ks[::max(1, len(ks) // 8)]) + [ks[-1] + 2],
                  [str(k) for k in ks[::max(1, len(ks) // 8)]] + ["absent"])
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("k (present goals) | absent goals")
    ax.set_ylabel("accuracy")
    axis_labels(ax)
    legend(ax, loc="center left")
    title(ax, "(a) accuracy by condition")

    ax = axes[1]
    style(ax)
    bottom = np.zeros(len(ks))
    for o in OUTCOMES:
        v = np.array([r[o] for r in closed["by_k"]])
        if not v.any():
            continue
        ax.bar(ks, v, bottom=bottom, color=OUTCOME_COLOR[o], width=0.8, edgecolor="white", linewidth=1,
               label=OUTCOME_LABEL[o])
        bottom += v
    ax.set_ylim(0, 1.3)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xlabel("k")
    ax.set_ylabel("share of present-goal trials")
    axis_labels(ax)
    legend(ax, loc="upper center", ncol=3)
    title(ax, "(b) closed-loop outcomes")

    ax = axes[2]
    style(ax)
    noisy = [c for c in s["conditions"] if c["q"] is not None]
    qc = q_colors([c["q"] for c in noisy])
    for c in noisy:
        ax.plot(ks, [r["acc"] for r in c["by_k"]], color=qc[c["q"]], lw=2, marker="o", ms=3, label=c["name"])
        ax.plot(ks, [r["pred_right"] for r in c["by_k"]], color=qc[c["q"]], lw=1.2, ls="--")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("k")
    ax.set_ylabel("accuracy, present goals")
    axis_labels(ax)
    legend(ax, loc="lower left")
    title(ax, "(c) velocity noise (dashed: first passage)")

    ax = axes[3]
    style(ax)
    e = a["teacher/e_mse"]
    k_all, pres = a["test/k"], a["test/present"]
    cols = np.flatnonzero(pres)
    at = e[k_all[cols], cols]
    before = np.concatenate([e[1:k_all[j], j] for j in cols])
    bins = np.linspace(0, max(2.5, float(before.max()) * 1.02), 80)
    ax.hist(before, bins=bins, color=ORANGE, alpha=0.75, density=True, label="positions before the target")
    ax.hist(at, bins=bins, color=BLUE, alpha=0.75, density=True, label="at the target")
    ax.set_xlabel("||e||^2 / Ns (teacher forcing)")
    ax.set_ylabel("density")
    axis_labels(ax)
    legend(ax, loc="upper left")
    title(ax, "(d) CA1 mismatch with the learned s~")

    fig.suptitle(_run_label(s), x=0.01, ha="left", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "t1_seek_test.png", dpi=150, facecolor="white")
    plt.close(fig)


# --- a sweep -------------------------------------------------------------------------------------

def _rank(r):
    return math.inf if r is None else r


def _axis(runs: list[dict]) -> str:
    """The rank on the x axis: "readback" when the readback rank differs between the runs (the content rank may
    then differ between variants), else "content"."""
    rs = {_rank(r["summary"]["config"]["pfc"]["readback_rank"]) for r in runs}
    return "readback" if len(rs) > 1 else "content"


def _family(s: dict, axis: str) -> str:
    p = s["config"]["pfc"]
    fam = "variant 2B" if p.get("content_source") == "goal" else "variant 2A"
    if axis == "readback":
        fam += ", random V" if p["readback_rank"] is not None and p["readback_v"] == "random" else ", learned V"
    return fam                  # the full readback (no V, a square at "full") joins the learned-V series


def _family_style(fam: str) -> tuple[str, str, str]:
    """(color, line style, marker): color = the readback's V (learned blue, random aqua; on the content axis 2A
    blue, 2B orange), line and marker = the variant (2A solid circles, 2B dashed triangles)."""
    b = "variant 2B" in fam
    if "random V" in fam:
        color = AQUA
    elif "learned V" in fam:
        color = BLUE
    else:
        color = ORANGE if b else BLUE
    return color, ("--" if b else "-"), ("^" if b else "o")


def plot_rank(runs: list[dict], out: Path, checks: list[dict] | None = None):
    """checks: summaries of t1_seek_check runs; on the readback axis their hand-set threshold rule with random V
    is drawn in the first two columns (present goals: stop right; absent goals: never stop)."""
    axis = _axis(runs)
    key = "content_rank" if axis == "content" else "readback_rank"
    groups = defaultdict(list)
    for run in runs:
        s = run["summary"]
        groups[(s["config"]["hpc"]["dim"], _family(s, axis), _rank(s["config"]["pfc"][key]))].append(s)
    dims = sorted({k[0] for k in groups})
    fams = sorted({k[1] for k in groups})
    finite = sorted({k[2] for k in groups if k[2] != math.inf})
    xpos = {r: i for i, r in enumerate(finite)}
    xpos[math.inf] = len(finite) + 0.5
    metrics = [(("closed", "present"), "closed loop, present goals"), (("closed", "absent"), "closed loop, absent goals"),
               (("cut_content", "present"), "content cut, present goals")]
    fig, axes = plt.subplots(len(dims), 3, figsize=(15, 3.9 * len(dims)), squeeze=False)
    for row, dim in zip(axes, dims):
        for j, (ax, ((cname, part), ttl)) in enumerate(zip(row, metrics)):
            style(ax)
            for f_i, fam in enumerate(fams):
                color, ls, mk = _family_style(fam)
                ranks = sorted(r for (d, f, r) in groups if d == dim and f == fam)
                if not ranks:
                    continue
                vals = [[(cond(s, cname)[part] or {}).get("acc", np.nan) for s in groups[(dim, fam, r)]] for r in ranks]
                m, sd = np.array([np.mean(v) for v in vals]), np.array([np.std(v) for v in vals])
                dx = 0.08 * (f_i - (len(fams) - 1) / 2)
                fin = [i for i, r in enumerate(ranks) if r != math.inf]
                ax.errorbar([xpos[ranks[i]] + dx for i in fin], m[fin], yerr=sd[fin], color=color, ls=ls, lw=2,
                            marker=mk, ms=4.5, capsize=2, label=fam)
                if math.inf in ranks:
                    i = ranks.index(math.inf)
                    ax.errorbar([xpos[math.inf] + dx], [m[i]], yerr=[sd[i]], color=color, marker="s", ms=6,
                                capsize=2, ls="none")
            chk = [c for c in (checks or []) if c["config"]["hpc"]["dim"] == dim]
            if axis == "readback" and chk and j < 2:
                per = [chk[0]["per_seed"][str(x)] for x in chk[0]["seeds"]]
                names = [n for n in per[0]["readbacks"] if n != "full" and per[0]["by_readback"][n]["rank"] in xpos]
                part_c, key_c = ("present", "right") if j == 0 else ("absent", "not_found")
                hv = [np.mean([p["by_readback"][n][part_c][key_c] for p in per]) for n in names]
                ax.plot([xpos[per[0]["by_readback"][n]["rank"]] for n in names], hv, color=MUTED, lw=1.5, ls=":",
                        marker="x", ms=4, label="hand-set threshold rule, random V")
            ax.set_xticks(list(xpos.values()), [str(r) for r in finite] + ["full"])
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel(f"{'content' if axis == 'content' else 'readback'} rank")
            ax.set_ylabel("accuracy")
            axis_labels(ax)
            title(ax, f"({'abcdef'[3 * dims.index(dim) + j]}) {dim}D: {ttl}")
        legend(row[0], loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "t1_seek_rank.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_curves(runs: list[dict], out: Path):
    axis = _axis(runs)
    key = "content_rank" if axis == "content" else "readback_rank"
    dims = sorted({r["summary"]["config"]["hpc"]["dim"] for r in runs})
    fams = sorted({_family(r["summary"], axis) for r in runs})
    fig, axes = plt.subplots(len(dims), len(fams), figsize=(6 * len(fams), 3.8 * len(dims)), squeeze=False)
    color = rank_colors({_rank(r["summary"]["config"]["pfc"][key]) for r in runs})
    for row, dim in zip(axes, dims):
        for ax, fam in zip(row, fams):
            style(ax)
            curves = defaultdict(list)
            for run in runs:
                s = run["summary"]
                if s["config"]["hpc"]["dim"] != dim or _family(s, axis) != fam:
                    continue
                curves[_rank(s["config"]["pfc"][key])].append(
                    ([e["step"] for e in run["log"]], [e["val"]["closed"]["acc"] for e in run["log"]]))
            for rank in sorted(curves):
                steps = curves[rank][0][0]
                m = np.mean([c[1] for c in curves[rank]], axis=0)
                ax.plot(steps, m, color=color[rank], lw=2, label="full" if rank == math.inf else f"r = {rank}")
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel("optimizer step")
            ax.set_ylabel("validation accuracy, closed loop")
            axis_labels(ax)
            legend(ax, loc="lower right", ncol=2)
            title(ax, f"{dim}D, {fam} ({axis} rank; mean over seeds)")
    fig.tight_layout()
    fig.savefig(out / "t1_seek_curves.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_compare(groups: list[tuple[str, list[dict]]], out: Path):
    dims = sorted({r["summary"]["config"]["hpc"]["dim"] for _, runs in groups for r in runs})
    colors = [BLUE, ORANGE, AQUA, MUTED]
    panels = [(lambda e: e["val"]["closed"]["acc"], "validation accuracy, closed loop", False),
              (lambda e: e["train"]["velocity"], "training velocity loss", True),
              (lambda e: e["train"]["content"], "training content loss", False)]
    fig, axes = plt.subplots(len(dims), 3, figsize=(15, 3.7 * len(dims)), squeeze=False)
    for row, dim in zip(axes, dims):
        for j, (ax, (fn, ylab, logy)) in enumerate(zip(row, panels)):
            style(ax)
            for (label, runs), color in zip(groups, colors):
                logs = [r["log"] for r in runs if r["summary"]["config"]["hpc"]["dim"] == dim]
                if not logs:
                    continue
                steps = [e["step"] for e in logs[0]]
                v = np.array([[fn(e) for e in log] for log in logs])
                m, sd = v.mean(0), v.std(0)
                ax.fill_between(steps, m - sd, m + sd, color=color, alpha=0.18, lw=0)
                ax.plot(steps, m, color=color, lw=2, label=f"{label} (n = {len(logs)})")
            if logy:
                ax.set_yscale("log")
            elif j == 0:
                ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel("optimizer step")
            ax.set_ylabel(ylab)
            axis_labels(ax)
            title(ax, f"({'abcdef'[3 * dims.index(dim) + j]}) {dim}D: {ylab}")
        legend(row[0], loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "t1_seek_compare.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-dirs", nargs="+", default=None)
    ap.add_argument("--run-dirs", nargs="+", default=None)
    ap.add_argument("--group", nargs="+", action="append", default=None, metavar=("LABEL", "DIR"),
                    help="a labelled group of run directories to compare (repeat for each group)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.group:
        if not args.out:
            ap.error("--group needs --out")
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        plot_compare([(g[0], [load_run(Path(d)) for d in g[1:]]) for g in args.group], out)
    elif args.check_dirs and not args.run_dirs:
        dirs = [Path(d) for d in args.check_dirs]
        out = Path(args.out) if args.out else dirs[0] / "figures"
        out.mkdir(parents=True, exist_ok=True)
        plot_check(dirs, out)
    elif args.run_dirs:
        runs = [load_run(Path(d)) for d in args.run_dirs]
        if len(runs) == 1:
            out = Path(args.out) if args.out else runs[0]["dir"] / "figures"
            out.mkdir(parents=True, exist_ok=True)
            plot_training(runs[0], out)
            plot_test(runs[0], out)
        else:
            out = Path(args.out) if args.out else runs[0]["dir"].parent / "figures"
            out.mkdir(parents=True, exist_ok=True)
            checks = [json.loads((Path(d) / "summary.json").read_text()) for d in args.check_dirs or []]
            plot_rank(runs, out, checks)
            plot_curves(runs, out)
    else:
        ap.error("give --check-dirs or --run-dirs")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
