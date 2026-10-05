"""Figures for T1 variant 1 with a trained PFC (reads summary.json / outputs.npz / train_log.jsonl; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_t1_cue --check-dirs <1D check dir> [<2D check dir>] [--out DIR]
    .venv/bin/python -m scripts.plot_t1_cue --run-dirs <run dir>                       # one trained model
    .venv/bin/python -m scripts.plot_t1_cue --run-dirs <sweep dir>/*_s[0-9] [...] [--check-dirs ...] --out DIR

No-training check (scripts/t1_cue_check.py; figures go to <first check dir>/figures/):
    t1_cue_check.png      one row per room, mean over seeds (bars = sd). (a) cue noise f (s~ = X with signs flipped):
                          recall right and answer right; (b) content ceiling (s~ = X projected on the top r_c
                          principal directions of the vocabulary): the same vs r_c; (c) CA1's ||e||^2 / Ns at the
                          jump for right and wrong recalls vs f (median, min-max; seed 0); (d) velocity noise:
                          answer accuracy vs k next to p_zero_displacement (dashed)
One run (figures go to <run dir>/figures/):
    t1_cue_training.png   (a) training losses (action, answer, content) vs step; (b) validation, closed loop: answer
                          accuracy and recall right, and teacher-forced answer accuracy
    t1_cue_test.png       test set, new placements. (a) answer accuracy vs k: closed loop and each cut; (b) cue noise:
                          recall right and answer right vs f; (c) velocity noise: accuracy vs k next to p_zero
                          (dashed); (d) CA1's ||e||^2 / Ns at the jump for right and wrong recalls (the two largest f)
A sweep (figures go to --out, default <first run dir>/../figures/; with --check-dirs the scripted policy's ceiling is
drawn for comparison):
    t1_cue_rank.png       by readback rank or content rank (whichever differs between the runs; "full" at the right),
                          mean over seeds (bars = sd), one row per room: (a) closed-loop answer accuracy; (b) recall
                          right; (c) answer right given a right recall; (d) answer accuracy with cue noise f = 0.3.
                          Readback axis: color = learned / random V. Content axis: blue = s~ read from X's one-hot,
                          aqua = the same with X in LEC at the jump in training (cue.content_teacher), orange dashed
                          triangles = s~ read from the RNN state (its "full" has rank <= H). Dotted gray: the scripted
                          policy (content axis: s~ = B B^T X of that rank; readback axis: s~ = X, full readback)
    t1_cue_flip.png       recall right vs cue noise f, one line per rank (mean over seeds), the scripted s~ = X dashed
    t1_cue_curves.png     validation closed-loop accuracy vs step, mean over seeds, one line per rank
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

from scripts.plot_t1_handset import AQUA, BLUE, MUTED, ORANGE, TEXT_2, axis_labels, q_colors, style, title  # noqa: E402
from scripts.plot_t1_seek import cond, legend, load_run, rank_colors  # noqa: E402


def _mean_sd(vals):
    v = np.array([[np.nan if x is None else x for x in row] for row in vals], dtype=float)
    return np.nanmean(v, axis=0), np.nanstd(v, axis=0)


# --- no-training check ---------------------------------------------------------------------------

def plot_check(check_dirs: list[Path], out: Path):
    sums = [json.loads((d / "summary.json").read_text()) for d in check_dirs]
    fig, axes = plt.subplots(len(sums), 4, figsize=(19, 3.9 * len(sums)), squeeze=False)
    for row, (ax_row, s) in enumerate(zip(axes, sums)):
        per = [s["per_seed"][str(x)] for x in s["seeds"]]
        dim = s["config"]["hpc"]["dim"]
        ks = np.array(per[0]["k_values"])
        tag = lambda j: f"({'abcdefgh'[4 * row + j]}) {dim}D"

        ax = ax_row[0]
        style(ax)
        fs = [0.0] + [per[0]["flip"][k]["f"] for k in per[0]["flip"]]
        for key, color, lab in (("recall_ok", BLUE, "recall right"), ("acc", ORANGE, "answer right"),
                                ("right_despite_wrong_recall", AQUA, "answer right, recall wrong")):
            m, sd = _mean_sd([[p["exact"][key]] + [p["flip"][k][key] for k in p["flip"]] for p in per])
            ax.errorbar(fs, m, yerr=sd, color=color, lw=2, marker="o", ms=4, capsize=2, label=lab)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("cue noise f (fraction of s~'s signs flipped)")
        ax.set_ylabel("share of queries")
        axis_labels(ax)
        legend(ax, loc="center left")
        title(ax, f"{tag(0)}: scripted, s~ = flipped X")

        ax = ax_row[1]
        style(ax)
        rcs = [int(k) for k in per[0]["content"]]
        x = np.arange(len(rcs))
        for key, color, lab in (("recall_ok", BLUE, "recall right"), ("acc", ORANGE, "answer right")):
            m, sd = _mean_sd([[p["content"][str(rc)][key] for rc in rcs] for p in per])
            ax.errorbar(x, m, yerr=sd, color=color, lw=2, marker="o", ms=4, capsize=2, label=lab)
        ax.set_xticks(x, [str(r) for r in rcs])
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("content rank r_c (s~ = X on the top r_c principal directions)")
        ax.set_ylabel("share of queries")
        axis_labels(ax)
        legend(ax, loc="lower right")
        title(ax, f"{tag(1)}: content ceiling")

        ax = ax_row[2]
        style(ax)
        fk = [k for k in per[0]["flip"]]
        xf = np.array([per[0]["flip"][k]["f"] for k in fk])
        for key, color, lab, dx in (("jump_e_mse_recall_ok", BLUE, "recall right", -0.004),
                                    ("jump_e_mse_recall_wrong", ORANGE, "recall wrong", 0.004)):
            q = [per[0]["flip"][k][key] for k in fk]
            sel = [i for i, v in enumerate(q) if v is not None]
            if not sel:
                continue
            qa = np.array([q[i] for i in sel])
            ax.errorbar(xf[sel] + dx, qa[:, 1], yerr=[qa[:, 1] - qa[:, 0], qa[:, 2] - qa[:, 1]], color=color, lw=2,
                        marker="o", ms=4, capsize=3, label=lab)
        ax.plot(xf, 4 * xf, color=MUTED, lw=1, ls=":", label="4 f (right recall, expected)")
        ax.set_xlabel("cue noise f")
        ax.set_ylabel("||e||^2 / Ns at the jump (median, min-max)")
        axis_labels(ax)
        legend(ax, loc="upper left")
        title(ax, f"{tag(2)}: CA1 at the jump (seed 0)")

        ax = ax_row[3]
        style(ax)
        qs = list(per[0]["noise"])
        qc = q_colors(qs)
        for qk in qs:
            m = np.mean([p["noise"][qk]["acc_by_k"] for p in per], axis=0)
            ax.plot(ks, m, color=qc[qk], lw=2, marker="o", ms=3.5, label=f"q = {qk}")
            ax.plot(ks, per[0]["noise"][qk]["p_zero"], color=qc[qk], lw=1.2, ls="--")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("k")
        ax.set_ylabel("answer accuracy")
        axis_labels(ax)
        legend(ax, loc="lower left")
        title(ax, f"{tag(3)}: velocity noise, s~ = X (dashed: p_zero)")
    fig.tight_layout()
    fig.savefig(out / "t1_cue_check.png", dpi=150, facecolor="white")
    plt.close(fig)


# --- one run -------------------------------------------------------------------------------------

def _run_label(s: dict) -> str:
    c = s["config"]
    src = "X's one-hot" if s.get("content_source") == "goal" else "RNN state"
    return (f"{c['hpc']['dim']}D, readback {s['readback']}, content {s['content']} from {src}, seed {s['seed']}; "
            f"{c['train']['n_steps']} steps")


def plot_training(run: dict, out: Path):
    log, s = run["log"], run["summary"]
    steps = [e["step"] for e in log]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    style(ax)
    for key, color, lab in (("action", BLUE, "actions (cross-entropy)"), ("answer", AQUA, "answer (cross-entropy)"),
                            ("content", ORANGE, "content at the jump (||s~ - X||^2 / Ns)")):
        ax.plot(steps, [e["train"][key] for e in log], color=color, lw=2, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("training loss")
    axis_labels(ax)
    legend(ax, loc="lower left")
    title(ax, "(a) training losses")
    ax = axes[1]
    style(ax)
    ax.plot(steps, [e["val"]["closed"]["acc"] for e in log], color=BLUE, lw=2, label="closed, answer right")
    ax.plot(steps, [e["val"]["closed"]["recall_ok"] for e in log], color=ORANGE, lw=2, ls="--",
            label="closed, recall right")
    ax.plot(steps, [e["val"]["teacher"]["acc"] for e in log], color=MUTED, lw=1.5, label="teacher, answer right")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("validation")
    axis_labels(ax)
    legend(ax, loc="lower right")
    title(ax, "(b) validation (new placements)")
    fig.suptitle(_run_label(s), x=0.01, ha="left", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "t1_cue_training.png", dpi=150, facecolor="white")
    plt.close(fig)


def _flip_conds(s: dict) -> list[dict]:
    return [c for c in s["conditions"] if c.get("f") is not None]


def plot_test(run: dict, out: Path):
    s, a = run["summary"], run["arrays"]
    closed = cond(s, "closed")
    ks = np.array([r["k"] for r in closed["by_k"]])
    fig, axes = plt.subplots(1, 4, figsize=(19, 3.9))

    ax = axes[0]
    style(ax)
    series = [("closed", "closed loop", BLUE, "-"), ("cut_complete", "no pattern completion", ORANGE, "-"),
              ("cut_content", "cut content cue", ORANGE, ":"), ("cut_readback", "cut readback", AQUA, "--"),
              ("cut_velocity", "cut velocity", MUTED, ":")]
    for name, lab, color, ls in series:
        ax.plot(ks, [r["acc"] for r in cond(s, name)["by_k"]], color=color, lw=2, ls=ls, marker="o", ms=3, label=lab)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("k")
    ax.set_ylabel("answer accuracy")
    axis_labels(ax)
    legend(ax, loc="center left")
    title(ax, "(a) accuracy by condition")

    ax = axes[1]
    style(ax)
    fl = _flip_conds(s)
    fs = [0.0] + [c["f"] for c in fl]
    for key, color, lab in (("recall_ok", BLUE, "recall right"), ("acc", ORANGE, "answer right"),
                            ("right_despite_wrong_recall", AQUA, "answer right, recall wrong")):
        ax.plot(fs, [closed["overall"][key]] + [c["overall"][key] for c in fl], color=color, lw=2, marker="o", ms=4,
                label=lab)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("cue noise f")
    ax.set_ylabel("share of queries")
    axis_labels(ax)
    legend(ax, loc="center left")
    title(ax, "(b) cue noise")

    ax = axes[2]
    style(ax)
    noisy = [c for c in s["conditions"] if c["q"] is not None]
    qc = q_colors([c["q"] for c in noisy])
    for c in noisy:
        ax.plot(ks, [r["acc"] for r in c["by_k"]], color=qc[c["q"]], lw=2, marker="o", ms=3, label=c["name"])
        ax.plot(ks, [r["p_zero"] for r in c["by_k"]], color=qc[c["q"]], lw=1.2, ls="--")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("k")
    ax.set_ylabel("answer accuracy")
    axis_labels(ax)
    legend(ax, loc="lower left")
    title(ax, "(c) velocity noise (dashed: p_zero)")

    ax = axes[3]
    style(ax)
    for c, ls in zip(fl[-2:], ("-", "--")):
        e, ok = a[f"{c['name']}/jump_e_mse"], a[f"{c['name']}/recall_ok"]
        bins = np.linspace(0, 2.6, 80)
        ax.hist(e[ok], bins=bins, color=BLUE, histtype="step", lw=1.8, ls=ls, density=True,
                label=f"{c['name']}: recall right")
        if (~ok).any():
            ax.hist(e[~ok & np.isfinite(e)], bins=bins, color=ORANGE, histtype="step", lw=1.8, ls=ls, density=True,
                    label=f"{c['name']}: recall wrong")
    ax.set_xlabel("||e||^2 / Ns at the jump")
    ax.set_ylabel("density")
    axis_labels(ax)
    legend(ax, loc="upper left")
    title(ax, "(d) CA1 at the jump")

    fig.suptitle(_run_label(s), x=0.01, ha="left", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "t1_cue_test.png", dpi=150, facecolor="white")
    plt.close(fig)


# --- a sweep -------------------------------------------------------------------------------------

def _rank(r):
    return math.inf if r is None else r


def _axis(runs: list[dict]) -> str:
    rs = {_rank(r["summary"]["config"]["pfc"]["readback_rank"]) for r in runs}
    return "readback" if len(rs) > 1 else "content"


def _family(s: dict, axis: str) -> str:
    p = s["config"]["pfc"]
    fam = "s~ from X" if p.get("content_source") == "goal" else "s~ from state"
    if s["config"].get("cue", {}).get("content_teacher"):
        fam += ", X in LEC in training"
    if axis == "readback":
        fam += ", random V" if p["readback_rank"] is not None and p["readback_v"] == "random" else ", learned V"
    return fam


def _family_style(fam: str) -> tuple[str, str, str]:
    state = "from state" in fam
    if "random V" in fam or "in training" in fam:
        color = AQUA
    elif "learned V" in fam:
        color = BLUE
    else:
        color = ORANGE if state else BLUE
    return color, ("--" if state else "-"), ("^" if state else "D" if "in training" in fam else "o")


def _flip_acc(s: dict, f: float = 0.3) -> float:
    c = [c for c in _flip_conds(s) if abs(c["f"] - f) < 1e-9]
    return c[0]["overall"]["acc"] if c else np.nan


def plot_rank(runs: list[dict], out: Path, checks: list[dict] | None = None):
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
    metrics = [(lambda s: cond(s, "closed")["overall"]["acc"], "acc", "closed loop, answer right"),
               (lambda s: cond(s, "closed")["overall"]["recall_ok"], "recall_ok", "closed loop, recall right"),
               (lambda s: cond(s, "closed")["overall"]["acc_given_recall_ok"], None, "answer right | recall right"),
               (_flip_acc, None, "cue noise f = 0.3, answer right")]
    fig, axes = plt.subplots(len(dims), 4, figsize=(20, 3.9 * len(dims)), squeeze=False)
    for row, dim in zip(axes, dims):
        for j, (ax, (fn, ckey, ttl)) in enumerate(zip(row, metrics)):
            style(ax)
            for f_i, fam in enumerate(fams):
                color, ls, mk = _family_style(fam)
                ranks = sorted(r for (d, f, r) in groups if d == dim and f == fam)
                if not ranks:
                    continue
                vals = [[fn(s) for s in groups[(dim, fam, r)]] for r in ranks]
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
            if chk and ckey:
                per = [chk[0]["per_seed"][str(x)] for x in chk[0]["seeds"]]
                if axis == "content":
                    rcs = [int(r) for r in per[0]["content"] if int(r) in xpos]
                    hv = [np.mean([p["content"][str(r)][ckey] for p in per]) for r in rcs]
                    ax.plot([xpos[r] for r in rcs], hv, color=MUTED, lw=1.5, ls=":", marker="x", ms=4,
                            label="scripted, s~ = B B^T X")
                    if 256 in [int(r) for r in per[0]["content"]] and math.inf in xpos:
                        ax.plot([xpos[math.inf]], [np.mean([p["content"]["256"][ckey] for p in per])], color=MUTED,
                                marker="x", ms=6, ls="none")
                else:
                    ax.axhline(np.mean([p["exact"][ckey] for p in per]), color=MUTED, lw=1.2, ls=":",
                               label="scripted, s~ = X")
            ax.set_xticks(list(xpos.values()), [str(r) for r in finite] + ["full"])
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel(f"{axis} rank")
            ax.set_ylabel("share of test queries")
            axis_labels(ax)
            title(ax, f"({'abcdefgh'[4 * dims.index(dim) + j]}) {dim}D: {ttl}")
        legend(row[0], loc="lower right" if axis == "readback" else "upper left")
    fig.tight_layout()
    fig.savefig(out / "t1_cue_rank.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_flip(runs: list[dict], out: Path, checks: list[dict] | None = None):
    axis = _axis(runs)
    key = "content_rank" if axis == "content" else "readback_rank"
    dims = sorted({r["summary"]["config"]["hpc"]["dim"] for r in runs})
    fams = sorted({_family(r["summary"], axis) for r in runs})
    color = rank_colors({_rank(r["summary"]["config"]["pfc"][key]) for r in runs})
    fig, axes = plt.subplots(len(dims), len(fams), figsize=(6 * len(fams), 3.8 * len(dims)), squeeze=False)
    for row, dim in zip(axes, dims):
        for ax, fam in zip(row, fams):
            style(ax)
            curves = defaultdict(list)
            for run in runs:
                s = run["summary"]
                if s["config"]["hpc"]["dim"] != dim or _family(s, axis) != fam:
                    continue
                fl = _flip_conds(s)
                curves[_rank(s["config"]["pfc"][key])].append(
                    ([0.0] + [c["f"] for c in fl],
                     [cond(s, "closed")["overall"]["recall_ok"]] + [c["overall"]["recall_ok"] for c in fl]))
            for rank in sorted(curves):
                fs = curves[rank][0][0]
                ax.plot(fs, np.mean([c[1] for c in curves[rank]], axis=0), color=color[rank], lw=2, marker="o", ms=3,
                        label="full" if rank == math.inf else f"r = {rank}")
            chk = [c for c in (checks or []) if c["config"]["hpc"]["dim"] == dim]
            if chk:
                per = [chk[0]["per_seed"][str(x)] for x in chk[0]["seeds"]]
                fs = [0.0] + [per[0]["flip"][k]["f"] for k in per[0]["flip"]]
                hv = np.mean([[p["exact"]["recall_ok"]] + [p["flip"][k]["recall_ok"] for k in p["flip"]] for p in per],
                             axis=0)
                ax.plot(fs, hv, color=MUTED, lw=1.5, ls="--", label="scripted, s~ = X")
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel("cue noise f")
            ax.set_ylabel("recall right, closed loop")
            axis_labels(ax)
            legend(ax, loc="lower left", ncol=2)
            title(ax, f"{dim}D, {fam} ({axis} rank; mean over seeds)")
    fig.tight_layout()
    fig.savefig(out / "t1_cue_flip.png", dpi=150, facecolor="white")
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
                ax.plot(steps, np.mean([c[1] for c in curves[rank]], axis=0), color=color[rank], lw=2,
                        label="full" if rank == math.inf else f"r = {rank}")
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel("optimizer step")
            ax.set_ylabel("validation accuracy, closed loop")
            axis_labels(ax)
            legend(ax, loc="lower right", ncol=2)
            title(ax, f"{dim}D, {fam} ({axis} rank; mean over seeds)")
    fig.tight_layout()
    fig.savefig(out / "t1_cue_curves.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-dirs", nargs="+", default=None)
    ap.add_argument("--run-dirs", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.check_dirs and not args.run_dirs:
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
            plot_flip(runs, out, checks)
            plot_curves(runs, out)
    else:
        ap.error("give --check-dirs or --run-dirs")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
