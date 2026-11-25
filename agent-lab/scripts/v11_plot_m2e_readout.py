"""Figure for the M2e readout diagnostic (reads results.json of scripts.v11_m2e_readout; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m2e_readout --run <readout run dir> [--seeds 0 1] [--out <dir>]

Writes m2e_readout.png into --out (default <run>/figures/):
    top     what HPC sends back on the walk vs what PFC cues there; how well the mismatch n marks Y's slot, with
            PFC's own cue and with the cue set to Y; accuracy of complete walks with "stay" forced after the walk
    bottom  per seed: a linear probe on PFC's state z for the answer, right after the walk and at the last query
            step, PFC as it is vs the cue set to Y (weights unchanged); the answer head's accuracy for both
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.v11_plot_m2b import MUTED, SERIES, TEXT_2, style  # noqa: E402

AS_IS, CUE_Y = SERIES[0], SERIES[2]


def _legend(ax, fontsize=8.5, **kw):
    ax.legend(frameon=False, fontsize=fontsize, labelcolor=TEXT_2, **kw)


def grouped(ax, labels, series, width=0.8):
    """Bars per group: series = [(name, color, values, hatch)]."""
    k = len(series)
    w = width / k
    for j, (name, color, vals, hatch) in enumerate(series):
        xs = np.arange(len(labels)) + (j - (k - 1) / 2) * w
        ax.bar(xs, vals, w * 0.92, color=color, label=name, hatch=hatch, edgecolor="white", linewidth=0.5)
        for x, v in zip(xs, vals):
            if np.isfinite(v) and color != MUTED:
                ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT_2)
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=8.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seeds", nargs="+", default=["0", "1"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    res = json.loads((run / "results.json").read_text())
    seeds = [s for s in args.seeds if s in res["seeds"]]
    rows = [(s, L, r) for s in seeds for L, r in res["seeds"][s]["by_L"].items()]
    labels = [f"seed {s}\nL = {L}" for s, L, _ in rows]
    out = Path(args.out) if args.out else run / "figures"
    out.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 9.6))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.22)

    ax = fig.add_subplot(gs[0, 0])
    grouped(ax, labels, [("HPC sends back Y's item at Y's slot (all 1.00)", MUTED, [r["recall"]["recall_right_at_y"] for *_, r in rows], None),
                         ("PFC cues Y on walk steps", AS_IS, [r["recall"]["cue_y"] for *_, r in rows], None),
                         ("PFC cues X on walk steps", SERIES[1], [r["recall"]["cue_x"] for *_, r in rows], None)])
    ax.set_ylim(0, 1.5)
    style(ax, "", "fraction of walk steps", "on the walk: what HPC sends back, what PFC cues")
    _legend(ax, loc="upper center", ncol=1, fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    grouped(ax, labels, [("PFC's own cue", AS_IS, [r["recall"]["n_auc_y_low"] for *_, r in rows], None),
                         ("cue set to Y", CUE_Y, [r["cue_y"]["recall"]["n_auc_y_low"] for *_, r in rows], None)])
    ax.axhline(0.5, color=MUTED, ls=":", lw=1)
    ax.set_ylim(0, 1.25)
    style(ax, "", "AUC (mismatch n lower at Y's slot)", "does CA1's mismatch n mark Y's slot on the walk?")
    _legend(ax, loc="upper center", ncol=2)

    ax = fig.add_subplot(gs[0, 2])
    grouped(ax, labels, [("as it is", AS_IS, [r["stay"]["acc_complete"] for *_, r in rows], None),
                         ('"stay" after the walk', SERIES[3], [r["stay"]["acc_complete_stay"] for *_, r in rows], None)])
    ax.set_ylim(0, 1.25)
    style(ax, "", "A4 accuracy, complete walks", "stopping the wandering after the walk")
    _legend(ax, loc="upper center", ncol=2)

    for j, s in enumerate(seeds[:2]):
        ax = fig.add_subplot(gs[1, j])
        by = res["seeds"][s]["by_L"]
        Ls = [int(L) for L in by]
        x = np.arange(len(Ls))
        for name, color, key in (("as it is", AS_IS, None), ("cue set to Y", CUE_Y, "cue_y")):
            pr = [(by[str(L)] if key is None else by[str(L)][key])["probe"] for L in Ls]
            ax.plot(x, [p["after_walk"] for p in pr], color=color, marker="o", lw=1.8,
                    label=f"{name}: probe on z right after the walk")
            ax.plot(x, [p["last_step"] for p in pr], color=color, marker="s", lw=1.4, ls="--",
                    label=f"{name}: probe on z at the last step")
            ax.plot(x, [p["head_last_step"] for p in pr], color=color, marker="^", lw=0, ms=7,
                    label=f"{name}: answer head (last step)")
        ax.set_xticks(x, [f"L = {L}" for L in Ls])
        ax.set_ylim(0.3, 1.02)
        ax.axhline(0.5, color=MUTED, ls=":", lw=1)
        style(ax, "", "accuracy on complete walks", f"seed {s}: is the answer in PFC's state z?")
        _legend(ax, loc="lower left", fontsize=7.5)

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    txt = ("Greedy A4 episodes from the step-{step} checkpoints, {n} per (seed, L).\n"
           "Walk: from the jump onto X, PFC steps along the list (seed 0 back to\n"
           "BEGIN, seed 1 forward to END). Complete: it covered the whole stretch\n"
           "to that end, so whether Y lay on it decides the answer.\n\n"
           "Probe: logistic regression on z, 5-fold cross-validated.\n"
           "Cue set to Y: on non-jump steps after the jump onto X, PFC's cue is\n"
           "replaced by Y; then CA1 compares the recall with Y, so n is ~0 at\n"
           "Y's slot. The trained weights are not changed.").format(
        step=res["step"], n=rows[0][2]["n"])
    ax.text(0, 1, txt, va="top", fontsize=9, color=TEXT_2, family="sans-serif")
    fig.savefig(out / "m2e_readout.png", dpi=140, bbox_inches="tight")
    print(f"figure in {out}")


if __name__ == "__main__":
    main()
