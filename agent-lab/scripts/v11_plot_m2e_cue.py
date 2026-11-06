"""M2e-cue against M2e, seed by seed (reads history.json and evals.json; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m2e_cue --runs <M2e-cue run dirs> [--control <M2e run dirs>] [--out <dir>]
        [--window 100] [--max-step N]

--control defaults to the latest M2e training run of each seed under $HPC_PFC_RUNS/lab. Writes m2e_cue_vs_m2e.png
into --out (default <first run>/figures/): A4's sampled reward in training; how often A4's cue is Y on the labelled
steps (training, sampled) and on the compared steps (evaluation, greedy); A4's evaluation accuracy averaged over
L 8, 12, 16 and over L 2, 3, 4; the other rules' lowest accuracy over (rule, L); the other rules' auxiliary command
loss. Solid: M2e-cue, dashed: M2e; one color per seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hpcpfc_lab.paths import runs_root  # noqa: E402
from hpcpfc_lab.tasks.m2_train import a4_cue_y  # noqa: E402
from scripts.v11_plot_m2b import MUTED, SERIES, SURFACE, TEXT_2, acc_table, load_run, rolling, style  # noqa: E402

OLD_RULES = ("A1", "A2", "A3", "A5")


def control_run(seed: int) -> Path:
    runs = sorted((runs_root() / "lab").glob(f"*_v11_m2e_train_s{seed}"))
    if not runs:
        raise FileNotFoundError(f"no M2e training run of seed {seed} under {runs_root() / 'lab'}")
    return runs[-1]


def _legend(ax, fontsize=8, **kw):
    ax.legend(frameon=False, fontsize=fontsize, labelcolor=TEXT_2, **kw)


def eval_curve(run, fn, max_step):
    xs, ys = [], []
    for ev in run["evals"]:
        if max_step is not None and ev["step"] > max_step:
            break
        v = fn(ev)
        if v is not None:
            xs.append(ev["step"])
            ys.append(v)
    return xs, ys


def a4_mean(lengths):
    def fn(ev):
        acc = acc_table(ev["rows"])
        v = [acc.get(("train", "A4", L)) for L in lengths]
        return None if any(a is None for a in v) else float(np.mean(v))
    return fn


def old_min(ev):
    acc = acc_table(ev["rows"])
    v = [a for (s, r, L), a in acc.items() if s == "train" and r in OLD_RULES and L <= 16]
    return min(v) if v else None


def cue_eval(ev):
    c = a4_cue_y(ev["rows"], "train")
    Ls = [L for L in (8, 12, 16) if L in c]
    return float(np.mean([c[L] for L in Ls])) if Ls else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--control", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--max-step", type=int, default=None, help="draw the control only up to the runs' last step "
                                                                "unless set")
    args = ap.parse_args()
    runs = [load_run(Path(d)) for d in args.runs]
    controls = ([load_run(Path(d)) for d in args.control] if args.control
                else [load_run(control_run(r["seed"])) for r in runs])
    max_step = args.max_step if args.max_step is not None else max(len(r["history"]["step"]) for r in runs)
    out = Path(args.out) if args.out else Path(args.runs[0]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    color = {r["seed"]: SERIES[j % len(SERIES)] for j, r in enumerate(runs)}
    pairs = [(r, "-", "M2e-cue") for r in runs] + [(c, "--", "M2e") for c in controls]

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.8), facecolor=SURFACE)
    ax = axes[0, 0]
    for run, ls, name in pairs:
        h = np.asarray(run["history"]["rl_reward"], dtype=float)[:max_step]
        x, y = rolling(h, args.window)
        ax.plot(x, y, color=color.get(run["seed"], MUTED), ls=ls, lw=1.5, label=f"{name} seed {run['seed']}")
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.set_ylim(0.3, 1.02)
    style(ax, "training step", "reward (answer right)", f"A4 reward in training, sampled (rolling {args.window})")
    _legend(ax, loc="lower right", ncol=2, fontsize=7.5)

    ax = axes[0, 1]
    for run in runs:
        h = run["history"].get("cue_label_agree")
        if h:
            x, y = rolling(np.asarray(h, dtype=float)[:max_step], args.window)
            ax.plot(x, y, color=color[run["seed"]], lw=1.5, label=f"seed {run['seed']}: training (sampled)")
        xs, ys = eval_curve(run, cue_eval, max_step)
        if xs:
            ax.plot(xs, ys, color=color[run["seed"]], lw=0, marker="o", ms=3.5,
                    label=f"seed {run['seed']}: evaluation, L 8-16 (greedy)")
    ax.axhspan(0.01, 0.17, color=MUTED, alpha=0.15, lw=0, label="M2e, step 10000, walk steps (readout)")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "training step", "fraction of compared steps", "M2e-cue: A4's cue is Y where CA1 compares")
    _legend(ax, loc="center right", fontsize=7.5)

    ax = axes[0, 2]
    for run, ls, name in pairs:
        xs, ys = eval_curve(run, a4_mean((8, 12, 16)), max_step)
        ax.plot(xs, ys, color=color.get(run["seed"], MUTED), ls=ls, lw=1.5, marker="o" if ls == "-" else None,
                ms=2.5, label=f"{name} seed {run['seed']}")
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.axhline(0.7, color=MUTED, lw=1, ls=":")
    ax.set_ylim(0.3, 1.02)
    style(ax, "training step", "episode accuracy (training split)", "A4 accuracy, mean over L 8, 12, 16")
    _legend(ax, loc="lower right", ncol=2, fontsize=7.5)

    ax = axes[1, 0]
    for run, ls, name in pairs:
        xs, ys = eval_curve(run, a4_mean((2, 3, 4)), max_step)
        ax.plot(xs, ys, color=color.get(run["seed"], MUTED), ls=ls, lw=1.5, label=f"{name} seed {run['seed']}")
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.set_ylim(0.3, 1.02)
    style(ax, "training step", "episode accuracy (training split)", "A4 accuracy, mean over L 2, 3, 4")
    _legend(ax, loc="lower right", ncol=2, fontsize=7.5)

    ax = axes[1, 1]
    for run, ls, name in pairs:
        xs, ys = eval_curve(run, old_min, max_step)
        ax.plot(xs, ys, color=color.get(run["seed"], MUTED), ls=ls, lw=1.5, label=f"{name} seed {run['seed']}")
    ax.axhline(0.9, color=MUTED, lw=1, ls="--")
    ax.set_ylim(0.3, 1.02)
    style(ax, "training step", "lowest accuracy over (rule, L <= 16)", "A1, A2, A3, A5: lowest accuracy")
    _legend(ax, loc="lower right", ncol=2, fontsize=7.5)

    ax = axes[1, 2]
    for run, ls, name in pairs:
        x, y = rolling(np.asarray(run["history"]["cmd"], dtype=float)[:max_step], args.window)
        ax.plot(x, y, color=color.get(run["seed"], MUTED), ls=ls, lw=1.5, label=f"{name} seed {run['seed']}")
    ax.set_yscale("log")
    style(ax, "training step", "command CE (aux)", f"A1, A2, A3, A5: command CE (rolling {args.window})")
    _legend(ax, loc="upper right", ncol=2, fontsize=7.5)

    fig.suptitle("M2e-cue (solid) against M2e (dashed): same start (M2c), same settings except A4's cue labelled "
                 "with Y where CA1 compares", color=TEXT_2, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "m2e_cue_vs_m2e.png", dpi=140)
    plt.close(fig)
    print(f"figure in {out}")


if __name__ == "__main__":
    main()
