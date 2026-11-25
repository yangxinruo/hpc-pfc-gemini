"""Figures for the M2a runs (reads results.json only; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m2a --check-run <v11_m2_check run> --overfit-runs <run> [<run> ...] \
        --timing-run <v11_m2_timing run> --out <dir>

Writes into --out (default <check run>/figures/):
    m2a_ceiling.png     (a) the oracle through mixed batches: accuracy per (driver, L), and each condition vs M1
    m2a_checks.png      (b) imitation loss terms vs a random PFC's; (c) gradient norm per trained parameter by term
    m2a_overfit.png     (d) loss terms and accuracy while overfitting one small batch (one line set per run)
    m2a_timing.png      seconds per training step by batch setting and torch threads
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hpcpfc_lab.paths import runs_root  # noqa: E402
from hpcpfc_lab.tasks.m1_check import DRIVERS, driver_name  # noqa: E402

# Reference palette (dataviz skill), as in scripts/v11_plot_m0.py: categorical slots 1-4 (validated), text, surface.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT, TEXT_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
TERMS = ("answer", "cmd", "cue")
TERM_LABEL = {"answer": "answer CE", "cmd": "command CE (aux)", "cue": "cue CE (aux)"}


def style(ax, xlabel, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")


def _legend(ax, **kw):
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2, **kw)


def plot_ceiling(data: dict, m1: dict | None, out: Path):
    res = data["results"]
    seeds = list(res)
    rows = {s: res[s]["ceiling"]["rows"] for s in seeds}
    drivers = [driver_name(*d) for d in DRIVERS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor=SURFACE)
    ax = axes[0]
    x = np.arange(len(drivers))
    wrong = [sum(r["n_wrong"] for s in seeds for r in rows[s] if r["driver"] == d) for d in drivers]
    nonfixed = [sum(r["n_wrong_nonfixed"] for s in seeds for r in rows[s] if r["driver"] == d) for d in drivers]
    total = [sum(r.get("n", 128) for s in seeds for r in rows[s] if r["driver"] == d) for d in drivers]
    ax.bar(x, wrong, 0.6, color=SERIES[0])
    for xi, w, nf, n in zip(x, wrong, nonfixed, total):
        ax.text(xi, w + 0.3, f"{w} / {n}\n({nf} on a\nnon-fixed point)", color=TEXT_2, fontsize=8, ha="center",
                va="bottom")
    ax.set_xticks(x, drivers)
    ax.set_ylim(0, max(wrong) * 1.6 + 1)
    style(ax, "oracle driver (all L, D, regions, objects; seeds " + ", ".join(seeds) + ")", "wrong episodes",
          "wrong episodes: all have a slot on a non-fixed scaffold point")

    ax = axes[1]
    if m1 is not None:
        key = lambda r: (r["driver"], r["L"], r["D"], r["region"], r["items"])
        pairs = []
        for s in seeds:
            ref = {key(r): r["episode_acc"] for r in m1[str(s)]["ceiling"]["rows"]}
            pairs += [(ref[key(r)], r["episode_acc"]) for r in rows[s]]
        xs, ys = np.array(pairs).T
        lo = min(xs.min(), ys.min()) - 0.004
        ax.plot([lo, 1.002], [lo, 1.002], color=GRID, linewidth=1.5, zorder=1)
        uniq, counts = np.unique(np.round(np.stack([xs, ys], axis=1), 6), axis=0, return_counts=True)
        ax.scatter(uniq[:, 0], uniq[:, 1], s=60, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=2)
        for (u, v), c in zip(uniq, counts):
            ax.annotate(f"{c} conditions", (u, v), xytext=(-8, 4), textcoords="offset points", color=TEXT_2,
                        fontsize=8, ha="right")
        ax.text(lo + 0.001, 1.001, f"{len(xs)} conditions ({len(seeds)} seeds x 576), 128 episodes each\n"
                f"max |M2 - M1| = {np.abs(xs - ys).max():g} (mean and max oracle steps also equal)",
                color=TEXT_2, fontsize=8, va="top")
        ax.set_xlim(lo, 1.002)
        ax.set_ylim(lo, 1.002)
        style(ax, "M1 run: episode accuracy (one condition per batch)",
              "M2 pipeline: episode accuracy (mixed, padded)", "each condition: M2 pipeline vs M1, same episodes")
    fig.suptitle("M2a check (a): the oracle in PFC's place through the M2 pipeline "
                 "(4 conditions per batch, left-aligned, padded)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m2a_ceiling.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_checks(data: dict, out: Path):
    res = data["results"]
    seeds = list(res)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    if "imitation" in res[seeds[0]] and "gradients" in res[seeds[0]]:
        imit = {t: max(x[f"max_episode_{t}"] if t != "answer" else x["max_answer_ce_correct"]
                       for s in seeds for x in res[s]["imitation"]["rows"]) for t in TERMS}
        rand = {t: np.mean([res[s]["gradients"]["losses"][t] for s in seeds]) for t in TERMS}
        x = np.arange(len(TERMS))
        w = 0.36
        ax.bar(x - w / 2 - 0.01, [rand[t] for t in TERMS], w, color=SERIES[1], label="random GRU PFC (batch mean)")
        ax.bar(x + w / 2 + 0.01, [imit[t] for t in TERMS], w, color=SERIES[0],
               label="perfect imitation (largest episode)")
        for xi, t in zip(x, TERMS):
            ax.text(xi + w / 2 + 0.01, imit[t] * 1.6, f"{imit[t]:.0e}", color=TEXT_2, fontsize=8, ha="center")
            ax.text(xi - w / 2 - 0.01, rand[t] * 1.6, f"{rand[t]:.2g}", color=TEXT_2, fontsize=8, ha="center")
        ax.set_yscale("log")
        ax.set_ylim(1e-14, 1e5)
        ax.set_xticks(x, [TERM_LABEL[t] for t in TERMS])
        style(ax, "imitation, answer: episodes the oracle answers right\n(the wrong ones all have a slot on a "
              "non-fixed point)", "cross-entropy", "(b) loss terms: imitation PFC vs random PFC")
        _legend(ax, loc="upper center", ncol=1)

    ax = axes[1]
    if "gradients" in res[seeds[0]]:
        rows0 = res[seeds[0]]["gradients"]["rows"]
        names = [r["name"].replace("pfc.", "").replace("hpc.exit1.weight", "P_r (exit 1)") for r in rows0]
        y = np.arange(len(names))[::-1]
        terms = ("total",) + TERMS
        colors = [TEXT_2] + SERIES[:3]
        h = 0.2
        for j, (t, c) in enumerate(zip(terms, colors)):
            vals = np.array([np.mean([res[s]["gradients"]["rows"][i][f"grad_{t}"] or np.nan for s in seeds])
                             for i in range(len(rows0))])
            ax.barh(y + (1.5 - j) * h, vals, h * 0.9, color=c, label="total loss" if t == "total" else TERM_LABEL[t])
        ax.set_xscale("log")
        ax.set_yticks(y, names)
        style(ax, "gradient norm (mean over seeds; missing bar = the term does not depend on it)", "",
              "(c) one backward pass from a random GRU PFC: every trained parameter gets a gradient")
        _legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    fig.suptitle("M2a checks (b), (c)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m2a_checks.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_overfit(runs: list[dict], out: Path, lambda_z: float):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor=SURFACE)
    for k, run in enumerate(runs):
        h = run["history"]
        step = np.array([r["step"] for r in h])
        alpha = 1.0 if k == 0 else 0.45
        lab = (lambda s: s) if k == 0 else (lambda s: None)
        ax = axes[0]
        for t, c in zip(TERMS, SERIES):
            ax.plot(step, np.maximum([r[t] for r in h], 1e-12), color=c, linewidth=1.6, alpha=alpha,
                    label=lab(TERM_LABEL[t]))
        ax.plot(step, [r["total"] for r in h], color=TEXT, linewidth=1.2, alpha=alpha, label=lab("total"))
        ax.plot(step, [lambda_z * r["activity"] for r in h], color=MUTED, linewidth=1.2, linestyle="--",
                alpha=alpha, label=lab("lambda_z |z|^2"))
        ax = axes[1]
        ax.plot(step, [r["episode_acc"] for r in h], color=SERIES[0], linewidth=1.8, alpha=alpha,
                label=lab("episode accuracy (all L + 1 answers right)"))
        ax.plot(step, [r["cmd_agree"] for r in h], color=SERIES[1], linewidth=1.4, alpha=alpha,
                label=lab("executed command = oracle label"))
    b = runs[0]["batch"]
    seeds = ", ".join(str(r["seed"]) for r in runs)
    axes[0].set_yscale("log")
    style(axes[0], "training step (the same batch every step)", "loss",
          f"loss terms (seed {runs[0]['seed']} solid; others faint)")
    _legend(axes[0], loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    axes[1].set_ylim(-0.03, 1.03)
    style(axes[1], "training step", "fraction", "PFC's own run on the batch (DAgger: its choices are executed)")
    _legend(axes[1], loc="center right")
    fig.suptitle(f"M2a check (d): overfit one batch ({b['rule']}, L = {b['L']}, D = {b['D']}, {b['B']} episodes; "
                 f"sigma and lambda_z on; seeds {seeds})", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m2a_overfit.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_timing(data: dict, out: Path):
    rows = data["rows"]
    settings = list(dict.fromkeys(r["setting"] for r in rows))
    threads = sorted({r["threads"] for r in rows})
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    x = np.arange(len(settings))
    w = 0.8 / len(threads)
    for j, (n, c) in enumerate(zip(threads, SERIES)):
        vals = [next(r["sec_per_step"] for r in rows if r["setting"] == s and r["threads"] == n) for s in settings]
        ax.bar(x + (j - (len(threads) - 1) / 2) * w, vals, w * 0.92, color=c, label=f"{n} threads")
        for xi, v in zip(x, vals):
            ax.text(xi + (j - (len(threads) - 1) / 2) * w, v, f"{v:.2f}", color=TEXT_2, fontsize=8, ha="center",
                    va="bottom")
    ax.set_xticks(x, settings)
    style(ax, "batch setting (64 episodes; rules, L range)", "seconds per training step",
          "one training step (rollout with labels, backward, Adam), CPU float64")
    _legend(ax, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "m2a_timing.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-run", default=None)
    ap.add_argument("--overfit-runs", nargs="*", default=[])
    ap.add_argument("--timing-run", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    first = args.check_run or (args.overfit_runs[0] if args.overfit_runs else args.timing_run)
    out = Path(args.out) if args.out else Path(first) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if args.check_run:
        run = Path(args.check_run)
        data = json.loads((run / "results.json").read_text())
        meta = json.loads((run / "run_meta.json").read_text())
        res0 = data["results"][next(iter(data["results"]))]
        if "ceiling" in res0:
            ref = meta["config"].get("m1_reference_run")
            path = runs_root() / ref / "results.json" if ref else None
            m1 = json.loads(path.read_text())["results"] if path and path.exists() else None
            plot_ceiling(data, m1, out)
        if "imitation" in res0 or "gradients" in res0:
            plot_checks(data, out)
    if args.overfit_runs:
        runs = [json.loads((Path(r) / "results.json").read_text()) for r in args.overfit_runs]
        lz = json.loads((Path(args.overfit_runs[0]) / "run_meta.json").read_text())["config"]["model"]["activity_cost"]
        plot_overfit(runs, out, lz)
    if args.timing_run:
        plot_timing(json.loads((Path(args.timing_run) / "results.json").read_text()), out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
