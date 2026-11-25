"""Compare two M2b variants from their final evaluations (no simulation): per rule, episode accuracy vs L on the
training split and on the test-object split (seed mean, seeds as dots); A3 accuracy vs k at L = 16 and 24.

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m2b_compare --a <run dirs> --a-label mask_unseen_items \\
        --b <run dirs> --b-label resample_items --out <dir>

Writes <out>/m2b_compare.png and prints the plotted numbers.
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

from scripts.v11_plot_m2b import GRID, MUTED, SERIES, SURFACE, TEXT_2, style  # noqa: E402

SPLIT_STYLE = {"train": ("-", "o", "training split"), "test_items": ("--", "^", "test objects")}


def load(dirs) -> list[dict]:
    return [json.loads((Path(d) / "final_eval.json").read_text()) for d in dirs]


def acc(fins, split, rule, L):
    vals = []
    for f in fins:
        rows = [r for r in f["rows"] if (r["split"], r["rule"], r["L"]) == (split, rule, L)]
        if rows:
            vals.append(sum(r["correct"] for r in rows) / sum(r["n"] for r in rows))
    return vals


def acc_by_k(fins, L):
    ks, ok = [], []
    for f in fins:
        for r in f["rows"]:
            if r["rule"] == "A3" and r["L"] == L and r["split"] in ("train", "k_extrap") and "k" in r:
                ks += r["k"]
                ok += r["ok"]
    ks, ok = np.asarray(ks), np.asarray(ok)
    uk = np.unique(ks)
    return uk, np.array([ok[ks == k].mean() for k in uk])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--a-label", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--b-label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    variants = [(args.a_label, load(args.a)), (args.b_label, load(args.b))]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURFACE)
    lengths = (2, 3, 4, 6, 8, 12, 16, 24)
    for ri, rule in enumerate(("A1", "A3")):
        ax = axes[ri]
        for vi, (label, fins) in enumerate(variants):
            for split, (ls, mk, _) in SPLIT_STYLE.items():
                xs = [L for L in lengths if acc(fins, split, rule, L)]
                vals = [acc(fins, split, rule, L) for L in xs]
                ax.plot(xs, [np.mean(v) for v in vals], color=SERIES[vi], ls=ls, lw=1.8, marker=mk, ms=6,
                        mec=SURFACE, mew=1.5, zorder=3)
                for L, v in zip(xs, vals):
                    ax.scatter([L] * len(v), v, color=SERIES[vi], s=10, alpha=0.5, zorder=2)
                print(f"{label:>18} {rule} {split:>10}: " + "  ".join(f"L{L} {np.mean(v):.3f}" for L, v in zip(xs, vals)))
        ax.axvspan(16.5, 25, color=GRID, alpha=0.5, lw=0)
        ax.text(20.5, 0.45, "beyond training L", color=TEXT_2, fontsize=8.5, ha="center")
        ax.axhline(0.9, color=MUTED, lw=1, ls=":")
        ax.set_xticks(lengths)
        ax.set_ylim(-0.02, 1.02)
        style(ax, "sequence length L", "episode accuracy", f"{rule}: final evaluation")
    ax = axes[2]
    for vi, (label, fins) in enumerate(variants):
        for L, ls in ((16, "-"), (24, "--")):
            uk, a = acc_by_k(fins, L)
            ax.plot(uk, a, color=SERIES[vi], ls=ls, lw=1.6, marker="o" if L == 16 else "s", ms=4)
            print(f"{label:>18} A3 by k, L {L}: " + " ".join(f"{k}:{v:.2f}" for k, v in zip(uk, a)))
    ax.axvline(8.5, color=MUTED, lw=1, ls=":")
    ax.text(8.3, 0.45, "trained k <= 8", color=TEXT_2, fontsize=8.5, ha="right")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "k", "episode accuracy", "A3 by k (training split and k > 8, seeds pooled)")

    handles = [Line2D([], [], color=SERIES[vi], lw=2, label=label) for vi, (label, _) in enumerate(variants)]
    handles += [Line2D([], [], color=TEXT_2, ls=ls, marker=mk, label=name) for ls, mk, name in SPLIT_STYLE.values()]
    axes[0].legend(handles=handles, frameon=False, fontsize=8.5, labelcolor=TEXT_2, loc="center left",
                   bbox_to_anchor=(0.02, 0.5))
    handles_k = [Line2D([], [], color=TEXT_2, ls="-", marker="o", label="L = 16"),
                 Line2D([], [], color=TEXT_2, ls="--", marker="s", label="L = 24")]
    axes[2].legend(handles=handles_k, frameon=False, fontsize=8.5, labelcolor=TEXT_2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "m2b_compare.png", dpi=140)
    print(f"figure: {out / 'm2b_compare.png'}")


if __name__ == "__main__":
    main()
