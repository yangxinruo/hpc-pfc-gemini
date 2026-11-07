"""Figures for scripts/v11_m3_diag.py (reads results.json only).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m3_diag --run-dir <run dir>

Writes into <run dir>/figures/ (or --out):
    m3_diag.png   four panels, held-out accuracy / R^2:
                  exit 1 with each checkpoint's P_r fixed (MLP probe, training and test region);
                  PFC's episodes at the last checkpoint: PFC itself, the readouts it read -> answer, MEC phases at
                  the same cells -> answer, z -> answer;
                  z -> displacements; z -> the readouts at me, X, Y (R^2), both checkpoints
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.v11_plot_m1 import SERIES, SURFACE, TEXT, TEXT_2, style  # noqa: E402

EXIT1 = [("displacement", "acc", "B1\ndisplacement"), ("near", "acc", "B3\ndirect"),
         ("near_disp", "acc_derived", "B3 via\ndisplacements"), ("direction", "acc", "B4\ndirect"),
         ("direction_disp", "acc_derived", "B4 via\ndisplacement")]
EXIT1_CHANCE = {"displacement": 1 / 289, "near": 0.5, "near_disp": 0.5, "direction": 0.25, "direction_disp": 0.25}


def bars(ax, groups: list[str], series: list[tuple[str, list, str]], chance=None):
    """Grouped bars: series of (label, values per group, color); chance: a short dotted line per group."""
    x = np.arange(len(groups))
    w = 0.8 / len(series)
    for i, (lab, vals, col) in enumerate(series):
        v = [np.nan if a is None else a for a in vals]
        ax.bar(x + (i - (len(series) - 1) / 2) * w, v, width=w - 0.03, color=col, label=lab)
    if chance is not None:
        for xi, c in zip(x, chance):
            if c is not None:
                ax.plot([xi - 0.42, xi + 0.42], [c, c], color=TEXT, linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run_dir)
    res = json.loads((run / "results.json").read_text())["checkpoints"]
    out = Path(args.out) if args.out else run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    names = list(res)
    first, last = res[names[0]], res[names[-1]]
    lab = lambda r: f"step {r['step']}"

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4), facecolor=SURFACE)
    ax = axes[0, 0]
    ser = []
    for ci, name in enumerate(names):
        rows = {row["target"]: row for row in res[name].get("exit1", [])}
        for ri, region in enumerate(("train", "test")):
            vals = [rows[t][f"{k}_{region}"] if t in rows else None for t, k, _ in EXIT1]
            col = SERIES[ci] if region == "train" else matplotlib.colors.to_rgba(SERIES[ci], 0.45)
            ser.append((f"{lab(res[name])}, {region} region", vals, col))
    bars(ax, [g for _, _, g in EXIT1], ser, [EXIT1_CHANCE[t] for t, _, _ in EXIT1])
    ax.set_ylim(0, 1.2)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    style(ax, "", "probe accuracy (held out)", "Exit 1 with the checkpoint's P_r fixed (MLP probe)")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper right", ncol=2)

    rules = list(last["rules"])
    ax = axes[0, 1]
    get = lambda r, k: r[k]["acc_test"] if k in r else None
    b2 = lambda r: "z_e_ans_nearest" in r                  # B2: through the answer's embedding (index probes void)
    ser = [("PFC itself", [last["rules"][r]["pfc_acc"] for r in rules], SERIES[0]),
           ("r read at me / X / Y -> answer (MLP)", [get(last["rules"][r], "readings_ans_mlp") for r in rules],
            SERIES[1]),
           ("MEC phases at those cells -> answer (MLP)",
            [get(last["rules"][r], "readings_mec_phase_ans_mlp") for r in rules], SERIES[4]),
           ("z -> answer (linear; B2 via its embedding)",
            [get(rr, "z_e_ans_nearest" if b2(rr) else "z_ans_linear") for rr in map(last["rules"].get, rules)],
            SERIES[2]),
           ("z -> answer (MLP)",
            [None if b2(rr) else get(rr, "z_ans_mlp") for rr in map(last["rules"].get, rules)], SERIES[3])]
    bars(ax, rules, ser, [last["rules"][r]["chance"] for r in rules])
    ax.set_ylim(0, 1.05)
    style(ax, "", "accuracy (held-out episodes)", f"PFC's own episodes, training split ({lab(last)}; z: last step)")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2)

    ax = axes[1, 0]
    drules = [r for r in rules if "z_disp_linear" in last["rules"][r]]
    ser = []
    for ci, name in enumerate(names):
        rr = res[name]["rules"]
        for ki, kind in enumerate(("linear", "mlp")):
            col = SERIES[ci] if kind == "mlp" else matplotlib.colors.to_rgba(SERIES[ci], 0.45)
            ser.append((f"{lab(res[name])}, {kind}", [np.mean(rr[r][f"z_disp_{kind}"]["acc_test_heads"])
                                                      for r in drules], col))
    bars(ax, [{"B1": "B1: X - me", "B3": "B3: X - me, Y - me", "B4": "B4: X - Y"}[r] for r in drules], ser,
         [np.mean(last["rules"][r].get("chance_disp_heads", [1 / 17])) for r in drules])
    ax.set_ylim(0, 1.05)
    style(ax, "", "accuracy per axis (mean over heads)",
          "z at the last step -> displacements (dotted: most frequent value)")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper right")

    ax = axes[1, 1]
    keys = [(r, k) for r in rules for k in ("r_me", "r_X", "r_Y") if f"z_{k}_r2" in last["rules"][r]]
    ser = [(lab(res[name]), [max(res[name]["rules"][r][f"z_{k}_r2"], -0.05) for r, k in keys], SERIES[ci])
           for ci, name in enumerate(names)]
    bars(ax, [f"{r}\n{k[2:]}" for r, k in keys], ser)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_ylim(-0.05, 1.05)
    style(ax, "", "R^2 (held out; clipped at -0.05)", "z at the last step -> the readouts r PFC read (ridge)")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper right")

    fig.suptitle("Why B1, B3, B4 stay at chance (dotted: chance)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "m3_diag.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
