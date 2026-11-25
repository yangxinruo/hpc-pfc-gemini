"""Figure for a v2-M0 run that sweeps the phasor CA3 active fraction (configs/v2/m0_active_sweep.json): every metric
against the active fraction, one line per period set, v1.2 one-hot as a reference line. Reads results.json only.

Run from agent-lab/:
    .venv/bin/python -m scripts.v2_plot_m0_sweep --run-dir <run dir>

Writes <run dir>/figures/v2m0_active_sweep.png (or --out) and prints the plotted values as a table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.v2_plot_m0 import LINES, MARKERS, SERIES, TEXT, TEXT_2, save, style  # noqa: E402


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    d = pos[:, None] - neg[None, :]
    return float(np.mean(d > 0) + 0.5 * np.mean(d == 0))


def metrics() -> list[tuple[str, str, object, str]]:
    """(row title, panel title, get(result of one seed) -> float, y scale)."""
    ex = lambda dk, pat, cat, k: (lambda r: r["blank"]["exact"][dk][pat][cat][k])
    off = lambda dk, pat, cat, k: (lambda r: r["blank"]["offset"][dk][pat]["0.1"][cat][k])

    def jump_acc(r):
        rooms = r["jumps"]["rooms"]
        return 1 - sum(x["n_wrong"] for x in rooms) / sum(x["L"] for x in rooms)

    def n_auc(r):
        tgt, unb = [], []
        for x in r["jumps"]["rooms"]:
            right = np.asarray(x.get("right", [True] * len(x["n_target"])))
            tgt.append(np.asarray(x["n_target"])[right])
            unb.append(np.asarray(x["n_unbound"]))
        return _auc(np.concatenate(unb), np.concatenate(tgt))

    def median_over_rooms(key):
        return lambda r: float(np.median([x[key] for x in r["jumps"]["rooms"]]))

    def n_target(r):
        return float(np.median(np.concatenate([np.asarray(x["n_target"])[np.asarray(x.get("right", [True] * len(x["n_target"])))]
                                               for x in r["jumps"]["rooms"]])))

    def ratio(f_blank, f_written):
        return lambda r: f_blank(r) / f_written(r)

    return [
        ("CA3 code (check 2)", "fields per active cell (15 x 15 room)", lambda r: r["fields"]["room"]["fields_per_active_cell"], "linear"),
        ("CA3 code (check 2)", "single-field fraction", lambda r: r["fields"]["room"]["single_frac"], "linear"),
        ("CA3 code (check 2)", "cells silent in the room", lambda r: r["fields"]["room"]["silent_frac"], "linear"),
        ("CA3 code (check 2)", "PV cosine at d = 1", lambda r: r["fields"]["pv_x"]["1"], "linear"),
        ("Jump (check 5)", "scaffold self-consistent lattice points", lambda r: r["jumps"]["scaffold"]["frac"], "linear"),
        ("Jump (check 5)", "jumps landing on their cell (L = 25, 81, 100)", jump_acc, "linear"),
        ("Jump (check 5)", "position error of right jumps (cells, median)", median_over_rooms("pos_err_median"), "linear"),
        ("Jump (check 5)", "distance from the code manifold (median)", median_over_rooms("off_manifold_median"), "linear"),
        ("After the jump (checks 5, 6)", "AUC: mismatch n, unbound cue > bound target", n_auc, "linear"),
        ("After the jump (checks 5, 6)", "mismatch n at the target (median, right jumps)", n_target, "log"),
        ("After the jump (checks 5, 6)", "check 6: answer correct (fraction of seeds)",
         lambda r: float(r["gradients"]["predicted"] == r["gradients"]["answer"]), "linear"),
        ("After the jump (checks 5, 6)", "check 6: |grad| on the jump command (hard)", lambda r: r["gradients"]["hard"]["cmd0"]["norm"], "log"),
        ("Blank detection (check 4)", "tape end, read 0.1 cell off, delta 1e-4",
         ratio(off("0.0001", "tape", "end", "blank_min"), off("0.0001", "tape", "end", "written_max")), "log"),
        ("Blank detection (check 4)", "gap in a row, read 0.1 cell off, delta 1e-4",
         ratio(off("0.0001", "gap", "gap", "blank_min"), off("0.0001", "gap", "gap", "written_max")), "log"),
        ("Blank detection (check 4)", "ring around a block, read 0.1 cell off, delta 1e-4",
         ratio(off("0.0001", "block", "ring", "blank_min"), off("0.0001", "block", "ring", "written_max")), "log"),
        ("Blank detection (check 4)", "ring around a block, exact, delta 1e-2",
         ratio(ex("0.01", "block", "ring", "blank_min"), ex("0.01", "block", "ring", "written_max")), "log"),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run_dir)
    data = json.loads((run / "results.json").read_text())
    R = data["results"]
    onehot = [c["name"] for c in data["codes"] if c["model"].get("mec", "onehot") == "onehot"]
    groups: dict[str, list[tuple[float, str]]] = {}
    for c in data["codes"]:
        m = c["model"]
        if m.get("mec") == "phasor":
            label = "phasor " + "-".join(f"{p:g}" for p in (min(m["phasor_periods"]), max(m["phasor_periods"])))
            groups.setdefault(label, []).append((100 * m["phasor_active"], c["name"]))
    for g in groups.values():
        g.sort()
    out = Path(args.out) if args.out else run / "figures"
    out.mkdir(parents=True, exist_ok=True)

    M = metrics()
    fig, axes = plt.subplots(4, 4, figsize=(18, 15))
    lines = [f"{'metric':52s}  " + "  ".join(f"{name:>34s}" for name in [*onehot, *groups])]
    for ax, (row, title, get, scale) in zip(axes.ravel(), M):
        vals = {}
        for gi, (label, members) in enumerate(groups.items()):
            x = np.array([a for a, _ in members])
            v = np.array([[get(r) for r in R[name].values()] for _, name in members])     # (n_active, n_seeds)
            y = v.min(1) if title.startswith(("tape", "gap", "ring")) else v.mean(1)
            ax.plot(x, y, color=SERIES[gi + 1], marker=MARKERS[gi + 1], ms=6, lw=2, ls=LINES[gi], label=label)
            for k in range(v.shape[1]):
                ax.plot(x + (gi - 0.5) * 0.12, v[:, k], ".", color=SERIES[gi + 1], ms=4, alpha=0.45)
            vals[label] = " ".join(f"{a:g}%:{yy:.3g}" for a, yy in zip(x, y))
        try:   # v1.2 reference line (the one-hot jump is exact, so it has no position / manifold error)
            v = np.array([get(r) for r in R[onehot[0]].values()]) if onehot else None
        except KeyError:
            v = None
        if v is not None:
            ref = v.min() if title.startswith(("tape", "gap", "ring")) else v.mean()
            if title != "fields per active cell (15 x 15 room)":
                ax.axhline(ref, color=SERIES[0], lw=1.5, ls="--", label=f"{onehot[0]}")
            vals[onehot[0]] = f"{ref:.3g}"
        if title.startswith(("tape", "gap", "ring")):
            ax.axhline(1, color=TEXT, lw=1.2)
            ax.text(10.1, 1.1, "separable above", color=TEXT_2, fontsize=7, ha="right", va="bottom")
        ax.axvline(3, color=TEXT_2, lw=1, ls=":")
        ax.set_yscale(scale)
        ylab = "min blank nu / max written nu (worst seed)" if title.startswith(("tape", "gap", "ring")) else ""
        style(ax, "CA3 active fraction (%)", ylab, title)
        lines.append(f"{title:52s}  " + "  ".join(f"{vals.get(n, '-'):>34s}" for n in [*onehot, *groups]))
    for r, row in enumerate(dict.fromkeys(m[0] for m in M)):
        axes[r, 0].annotate(row, xy=(-0.28, 0.5), xycoords="axes fraction", rotation=90, ha="center", va="center",
                            color=TEXT, fontsize=11, fontweight="bold")
    h, lab = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=10, labelcolor=TEXT_2)
    fig.suptitle("Phasor CA3 active-fraction sweep (lines: mean over 3 seeds, or worst seed for blank margins; dots: "
                 "seeds; dotted: the v2-M0 default 3%)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0.02, 0.03, 1, 0.98))
    save(fig, out, "v2m0_active_sweep.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
