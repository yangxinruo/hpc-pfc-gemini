"""Figure for the order diagnostics of the exit-1 probe: the order of two positions read in the test region when the
probe is trained on the order itself vs on dx (order read from dx), for |dx| <= 25 and <= 8.

Run from agent-lab/ with the run directories of m1_exit1_decode.json, m1_exit1_order_diag.json and
m1_exit1_order_short.json (any order; each run's order_max_dx is read from its run_meta.json):
    .venv/bin/python -m scripts.v11_plot_exit1_order --runs <dir> <dir> <dir> --out <dir>

Writes exit1_order_target.png into --out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.v11_plot_exit1 import SERIES, SURFACE, TEXT, TEXT_2, style  # noqa: E402

INPUTS = (("learned_P", 32), ("h", None), ("mec_phase", None))
TARGETS = (("order", "acc_test", "trained on the order"), ("order_dx", "acc_sign_test", "trained on dx, order read from it"))


def collect(run_dirs) -> dict:
    """(max_dx, target, input, d_r) -> test-region order accuracy per seed."""
    out = {}
    for d in run_dirs:
        d = Path(d)
        m = json.loads((d / "run_meta.json").read_text())["config"]["decode"]["order_max_dx"]
        for r in json.loads((d / "results.json").read_text())["rows"]:
            for target, key, _ in TARGETS:
                if r["target"] == target:
                    out.setdefault((m, target, r["input"], r["d_r"]), []).append(r[key])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = collect(args.runs)
    ranges = sorted({k[0] for k in data}, reverse=True)
    fig, axes = plt.subplots(1, len(ranges), figsize=(5.5 * len(ranges), 4.2), facecolor=SURFACE, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, ranges):
        x = np.arange(len(INPUTS))
        for j, (target, _, name) in enumerate(TARGETS):
            vals = [data.get((m, target, inp, d_r), []) for inp, d_r in INPUTS]
            mean = np.array([np.mean(v) if v else np.nan for v in vals])
            pos = x + (j - 0.5) * 0.38
            ax.bar(pos, mean, width=0.36, color=SERIES[j], label=name, edgecolor=SURFACE, linewidth=2)
            for i, v in enumerate(vals):
                ax.scatter(np.full(len(v), pos[i]), v, s=10, color=TEXT_2, zorder=3)
        ax.axhline(0.5, color=TEXT_2, linewidth=1, linestyle=":")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{i}\nd_r {d}" if d else i for i, d in INPUTS], fontsize=9)
        ax.set_ylim(0, 1.05)
        style(ax, "", "order accuracy, test region", f"|dx| <= {m}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=TEXT_2, loc="upper left", bbox_to_anchor=(0.01, 0.94),
               ncol=2)
    fig.suptitle("M1 exit-1 probe: the order of two positions in the test region, by training target "
                 "(bars = mean over seeds, dots = seeds; dotted = chance)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "exit1_order_target.png", dpi=150, facecolor=SURFACE)
    print(f"figure in {out}")


if __name__ == "__main__":
    main()
