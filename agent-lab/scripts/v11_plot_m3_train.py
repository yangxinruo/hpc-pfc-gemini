"""Figures for M3 training runs (scripts/v11_m3_train.py; reads history.json, evals.json, final_eval.json only).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m3_train --runs <run dir> [<run dir> ...] --out <dir>

Writes into --out:
    m3_train_curves.png   training: loss terms and batch episode accuracy over steps (one line per seed, smoothed)
    m3_train_evals.png    periodic evaluations on the training split: rooms per rule (mean over n, K), stage A per rule
                          (mean over L), and the lowest condition of each stage (the stop rule's numbers)
    m3_train_final.png    final evaluation, rooms: accuracy vs K per rule, one line per split (mean over n, D_walk and
                          seeds; dots: seeds), K = 24 beyond training
    m3_train_final_a.png  final evaluation, stage A: accuracy vs L per rule, one line per split
    m3_train_left.png     final evaluation: how often PFC's MEC left the room per rule and split, and the accuracy of
                          those episodes
(the final figures only when some run has final_eval.json)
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

A_RULES = ["A1", "A2", "A3", "A4", "A5"]
B_RULES = ["B0", "B1", "B2", "B3", "B4"]
SPLITS = ["train", "test_region", "test_items", "test_both"]


def load(run: Path) -> dict:
    meta = json.loads((run / "run_meta.json").read_text())
    out = {"seed": int(meta["seed"]), "name": run.name}
    for k in ("history", "evals", "final_eval"):
        p = run / f"{k}.json"
        out[k] = json.loads(p.read_text()) if p.exists() else None
    return out


def smooth(v, w=50):
    v = np.asarray(v, dtype=float)
    if len(v) < w:
        return v
    k = np.ones(w) / w
    ok = ~np.isnan(v)
    num = np.convolve(np.where(ok, v, 0), k, mode="valid")
    den = np.convolve(ok.astype(float), k, mode="valid")
    return np.concatenate([np.full(w - 1, np.nan), num / np.maximum(den, 1e-12)])


def fig_curves(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), facecolor=SURFACE)
    for si, r in enumerate(runs):
        h = r["history"]
        if not h:
            continue
        s = np.asarray(h["step"])
        for ki, (k, ls) in enumerate((("total", "-"), ("answer", "--"), ("cmd", ":"), ("cue", "-."))):
            axes[0].plot(s, smooth(h[k]), color=SERIES[si], linestyle=ls, linewidth=1.5,
                         label=f"{k}" if si == 0 else None)
        axes[1].plot(s, smooth(h["episode_acc"]), color=SERIES[si], linewidth=2, label=f"seed {r['seed']}")
    axes[0].set_yscale("log")
    style(axes[0], "step", "loss (50-step mean)", "Loss terms (line style) per seed (color)")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT_2)
    style(axes[1], "step", "batch episode accuracy", "Training batches (stage A and rooms)")
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "m3_train_curves.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def eval_series(ev_list, key, group, split="train"):
    """{group value: (steps, mean accuracy over the other conditions)} on one split; key 'rows' or 'room_rows'."""
    out = defaultdict(lambda: ([], []))
    for ev in ev_list:
        tot = defaultdict(lambda: [0, 0])
        for r in ev[key]:
            if r["split"] != split:
                continue
            if key == "rows":                    # stage A: n is the episode count
                cond, n_ep = (r["rule"], r["L"]), r["n"]
            else:                                # rooms: n is the room side
                cond, n_ep = (r["rule"], r["n"], r["K"]), r["n_episodes"]
            t = tot[cond]
            t[0] += r["correct"]
            t[1] += n_ep
        per_rule = defaultdict(list)
        for cond, (c, n) in tot.items():
            per_rule[cond[0]].append(c / n)
        for rule, accs in per_rule.items():
            out[rule][0].append(ev["step"])
            out[rule][1].append(group(accs))
    return out


def fig_evals(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4), facecolor=SURFACE)
    for si, r in enumerate(runs):
        ev = r["evals"]
        if not ev:
            continue
        lw = 1.5
        for ri, rule in enumerate(B_RULES):
            s, v = eval_series(ev, "room_rows", np.mean)[rule]
            axes[0].plot(s, v, color=SERIES[ri], linewidth=lw, alpha=0.4 + 0.6 * (si == 0),
                         label=rule if si == 0 else None)
        for ri, rule in enumerate(A_RULES):
            s, v = eval_series(ev, "rows", np.mean)[rule]
            axes[1].plot(s, v, color=SERIES[ri], linewidth=lw, alpha=0.4 + 0.6 * (si == 0),
                         label=rule if si == 0 else None)
        steps = [e["step"] for e in ev]
        axes[2].plot(steps, [e["curriculum"]["min_b"] for e in ev], color=SERIES[si], linewidth=2,
                     label=f"rooms, seed {r['seed']}")
        axes[2].plot(steps, [e["curriculum"]["min_a"] for e in ev], color=SERIES[si], linewidth=1.5, linestyle="--",
                     label=f"stage A, seed {r['seed']}")
    style(axes[0], "step", "episode accuracy (mean over n, K)", "Rooms, training split")
    style(axes[1], "step", "episode accuracy (mean over L)", "Stage A, training split")
    style(axes[2], "step", "lowest condition", "Stop rule: lowest (rule, n, K) / (rule, L)")
    for ax in axes:
        ax.set_ylim(-0.03, 1.03)
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="lower right")
    for ax in axes[2:]:
        ax.axhline(0.9, color=TEXT_2, linewidth=1, linestyle=":")
    fig.suptitle("Periodic evaluations (seed " + ", ".join(str(r["seed"]) for r in runs) +
                 "; first seed opaque, others faint)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m3_train_evals.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def final_table(runs, key, cond_key):
    """{(rule, split, x): [acc per seed]} pooled over the other conditions; x = K (rooms) or L (stage A)."""
    out = defaultdict(list)
    for r in runs:
        fe = r["final_eval"]
        if not fe:
            continue
        tot = defaultdict(lambda: [0, 0])
        for row in fe[key]:
            t = tot[(row["rule"], row["split"], row[cond_key])]
            t[0] += row["correct"]
            t[1] += row.get("n_episodes", row.get("n")) if key == "room_rows" else row["n"]
        for k, (c, n) in tot.items():
            out[k].append(c / n)
    return out


def fig_final(runs, out, key, rules, cond_key, fname, title):
    tab = final_table(runs, key, cond_key)
    if not tab:
        return
    xs = sorted({k[2] for k in tab})
    fig, axes = plt.subplots(1, len(rules), figsize=(3.6 * len(rules), 3.8), facecolor=SURFACE, sharey=True)
    for ax, rule in zip(axes, rules):
        for si, split in enumerate(SPLITS):
            pts = [(i, tab[(rule, split, x)]) for i, x in enumerate(xs) if (rule, split, x) in tab]
            if not pts:
                continue
            idx = [p[0] for p in pts]
            ax.plot(idx, [np.mean(p[1]) for p in pts], color=SERIES[si], linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, label=split)
            for i, v in pts:
                ax.plot(np.full(len(v), i), v, linestyle="none", marker=".", markersize=4, color=SERIES[si], alpha=0.6)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([str(x) for x in xs])
        ax.set_ylim(-0.03, 1.03)
        ax.axhline(0.9, color=TEXT_2, linewidth=1, linestyle=":")
        style(ax, cond_key, "episode accuracy" if ax is axes[0] else "", rule)
    axes[-1].legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="lower left")
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_left(runs, out):
    tot = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for r in runs:
        fe = r["final_eval"]
        if not fe:
            continue
        for row in fe["room_rows"]:
            t = tot[(row["rule"], row["split"])]
            n = row["n_episodes"]
            t[0] += row["left"] * n
            t[1] += (row["left_correct"] or 0.0) * row["left"] * n
            t[3] += n
    if not tot:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), facecolor=SURFACE)
    x = np.arange(len(B_RULES))
    w = 0.8 / len(SPLITS)
    for si, split in enumerate(SPLITS):
        left = [tot[(r, split)][0] / tot[(r, split)][3] if tot[(r, split)][3] else np.nan for r in B_RULES]
        ok = [tot[(r, split)][1] / tot[(r, split)][0] if tot[(r, split)][0] else np.nan for r in B_RULES]
        axes[0].bar(x + (si - 1.5) * w, left, width=w - 0.02, color=SERIES[si], label=split)
        axes[1].bar(x + (si - 1.5) * w, ok, width=w - 0.02, color=SERIES[si], label=split)
    for ax, ttl, yl in ((axes[0], "Episodes whose MEC left the room in the query", "fraction of episodes"),
                        (axes[1], "Accuracy of those episodes", "episode accuracy")):
        ax.set_xticks(x)
        ax.set_xticklabels(B_RULES)
        style(ax, "", yl, ttl)
    axes[1].set_ylim(0, 1.05)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "m3_train_left.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = sorted((load(Path(p)) for p in args.runs), key=lambda r: r["seed"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_curves(runs, out)
    fig_evals(runs, out)
    if any(r["final_eval"] for r in runs):
        fig_final(runs, out, "room_rows", B_RULES, "K", "m3_train_final.png",
                  "Final evaluation, rooms: accuracy vs K (mean over n, D_walk, seeds; dots: seeds; K = 24 untrained)")
        fig_final(runs, out, "rows", A_RULES, "L", "m3_train_final_a.png",
                  "Final evaluation, stage A: accuracy vs L (mean over D, seeds; L = 24 untrained)")
        fig_left(runs, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
