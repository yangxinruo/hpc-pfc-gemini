"""Figures for scripts/v11_m3_check.py runs (reads results.json only; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m3 --run-dir <run dir>

Writes into <run dir>/figures/ (or --out):
    m3_ceiling.png    oracle accuracy vs K per rule, one line per room side n (lowest condition over D_walk, regions
                      and object sets; thin lines per seed, thick the seed mean)
    m3_hpc_alone.png  HPC alone (stay, report x_rec) on B0 and B2 vs K, one line per n
    m3_recovery.png   after one wrong command: right within the normal T_q and with extra steps, per rule and n;
                      address novelty nu on the query steps inside vs outside the room (the BLANK diagnostic)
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

from scripts.v11_plot_m1 import SERIES, SURFACE, TEXT, TEXT_2, style  # noqa: E402

RULES = ["B0", "B1", "B2", "B3", "B4"]


def per_nK(results: dict, check: str, rule: str, reduce) -> tuple[list, list, np.ndarray]:
    """sides, Ks, values (n_seeds, n_sides, n_K): `reduce` over the other conditions of each (n, K), per seed."""
    seeds = list(results)
    rows0 = [r for r in results[seeds[0]][check]["rows"] if r["rule"] == rule]
    sides = sorted({r["n"] for r in rows0})
    Ks = sorted({r["K"] for r in rows0})
    vals = np.full((len(seeds), len(sides), len(Ks)), np.nan)
    for si, s in enumerate(seeds):
        acc = defaultdict(list)
        for r in results[s][check]["rows"]:
            if r["rule"] == rule:
                acc[(r["n"], r["K"])].append(r["episode_acc"])
        for (n, K), v in acc.items():
            vals[si, sides.index(n), Ks.index(K)] = reduce(v)
    return sides, Ks, vals


def k_lines(ax, sides, Ks, vals):
    for ni, n in enumerate(sides):
        c = SERIES[ni]
        x = np.arange(len(Ks)) + 0.08 * (ni - (len(sides) - 1) / 2)     # small offset: equal lines stay visible
        for row in vals[:, ni]:
            ax.plot(x, row, color=c, linewidth=1, alpha=0.35)
        ax.plot(x, vals[:, ni].mean(axis=0), color=c, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, label=f"n = {n}")
    ax.set_xticks(np.arange(len(Ks)))
    ax.set_xticklabels([str(K) for K in Ks])


def fig_ceiling(results, out, pass_acc):
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8), facecolor=SURFACE, sharey=True)
    for ax, rule in zip(axes, RULES):
        sides, Ks, vals = per_nK(results, "ceiling", rule, min)
        k_lines(ax, sides, Ks, vals)
        ax.axhline(pass_acc, color=TEXT_2, linewidth=1, linestyle="--")
        style(ax, "objects K", "episode accuracy (lowest condition)" if rule == "B0" else "", rule)
        ax.set_ylim(0.9, 1.005)
    axes[0].text(0.02, pass_acc - 0.006, f"pass {pass_acc}", color=TEXT_2, fontsize=8, transform=axes[0].get_yaxis_transform())
    axes[-1].legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="lower right")
    fig.suptitle("Oracle ceiling: lowest (D_walk, region, object set) per (n, K); thin = seeds", color=TEXT,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m3_ceiling.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_hpc_alone(results, out, pass_acc):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), facecolor=SURFACE, sharey=True)
    titles = {"B0": "B0 what is here (lowest condition)", "B2": "B2 from X go k cells (mean over conditions)"}
    for ax, rule in zip(axes, ("B0", "B2")):
        sides, Ks, vals = per_nK(results, "hpc_alone", rule, min if rule == "B0" else np.mean)
        k_lines(ax, sides, Ks, vals)
        if rule == "B0":
            ax.axhline(pass_acc, color=TEXT_2, linewidth=1, linestyle="--")
        style(ax, "objects K", "episode accuracy" if rule == "B0" else "", titles[rule])
        ax.set_ylim(-0.03, 1.05)
    axes[1].legend(frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.suptitle("HPC alone: stay where the delay ended, report the item nearest to x_rec (B1, B3, B4: no answer)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m3_hpc_alone.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_recovery(results, out, tau):
    seeds = list(results)
    rows = [results[s]["recovery"]["rows"] for s in seeds]
    keys = [(r["rule"], r["n"]) for r in rows[0]]
    get = lambda k: np.array([[r[i][k] if r[i][k] is not None else np.nan for i in range(len(keys))] for r in rows],
                             dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), facecolor=SURFACE)
    ax = axes[0]
    x = np.arange(len(keys))
    w = 0.38
    for off, k, c, lab in ((-w / 2, "acc_within_Tq", SERIES[0], "right within the normal T_q"),
                           (w / 2, "acc", SERIES[1], "right with extra steps")):
        v = get(k)
        ax.bar(x + off, v.mean(axis=0), width=w - 0.04, color=c, label=lab)
        for si in range(len(seeds)):
            ax.plot(x + off, v[si], linestyle="none", marker="o", markersize=3, color=TEXT_2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r}\nn={n}" for r, n in keys], fontsize=8)
    style(ax, "", "fraction of episodes", "One wrong command before the answer (dots: seeds)")
    ax.set_ylim(0.8, 1.04)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))

    ax = axes[1]
    for side, (k, c, lab) in enumerate((("nu_in_room", SERIES[0], "inside the room (written cells)"),
                                        ("nu_out_room", SERIES[1], "outside the room (never written)"))):
        for i in range(len(keys)):
            for si, r in enumerate(rows):
                q = r[i][k]
                if q is None:
                    continue
                xi = i + (side - 0.5) * 0.3 + (si - 1) * 0.06
                ax.plot([xi, xi], [q["0.0"], q["1.0"]], color=c, linewidth=2, alpha=0.6)
                ax.plot(xi, q["0.5"], marker="o", markersize=5, color=c, markeredgecolor=SURFACE,
                        label=lab if (i == 0 and si == 0) else None)
    ax.axhline(tau, color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(len(keys) - 0.5, tau * 1.3, f"tau = {tau}", color=TEXT_2, fontsize=8, ha="right")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels([f"{r}\nn={n}" for r, n in keys], fontsize=8)
    style(ax, "", "address novelty nu (query steps)", "nu on the perturbed runs: range and median per seed")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="center right")
    fig.tight_layout()
    fig.savefig(out / "m3_recovery.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run_dir)
    data = json.loads((run / "results.json").read_text())
    results = {int(s): v for s, v in data["results"].items()}
    meta = json.loads((run / "run_meta.json").read_text())
    m3 = meta["config"].get("m3", {})
    pass_acc, tau = m3.get("pass_acc", 0.95), m3.get("nu_threshold", 0.05)
    out = Path(args.out) if args.out else run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    first = results[next(iter(results))]
    if "ceiling" in first:
        fig_ceiling(results, out, pass_acc)
    if "hpc_alone" in first:
        fig_hpc_alone(results, out, pass_acc)
    if "recovery" in first:
        fig_recovery(results, out, tau)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
