"""Figures of scripts/v3_an_decode.py (v3.x direction 1, step 3). Only plotting: reads results.json and
cross_time.npz of a decode run and writes PNGs to <run>/figures/.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_plot_decode --run <run dir of v3_an_decode>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hpcpfc_lab.analysis.plotstyle import GROUP_NAME, GROUPS, INK2, SERIES, group_of, setup

FEATS = ("z", "x", "untrained")
FEAT_COLOR = {"z": SERIES[0], "x": SERIES[1], "untrained": SERIES[2]}
FEAT_LABEL = {"z": "trained z", "x": "input x, same step", "untrained": "untrained z, same inputs"}
ORDER_MAIN = ("study_n_seen", "study_hop", "stage", "heading_blank", "k_left", "progress", "hop_phase", "rule",
              "region", "pos_x", "pos_y")
ORDER_ALONE = ("study_n_seen", "study_hop", "answer_index", "rule", "region")
NAMES = {"study_n_seen": "study: landmarks seen", "study_hop": "study: steps since landmark",
         "stage": "query: controller stage", "heading_blank": "walking, blank: held direction",
         "k_left": "A3: landmarks still to go", "progress": "A1/A5: landmarks reached",
         "hop_phase": "walking: steps since arrival", "rule": "query: rule (in token)",
         "region": "region (in r)", "pos_x": "pointer x (in r)", "pos_y": "pointer y (in r)",
         "answer_index": "replay: which answer is due"}


def score(r: dict) -> float:
    return r["acc"] if "acc" in r else r["r2"]


def fig_scores(res: dict, out: Path, plt):
    scores = res["scores"]
    labels = list(scores)
    panels = [("main", ORDER_MAIN), ("alone128", ORDER_ALONE), ("alone256", ORDER_ALONE), ("alone512", ORDER_ALONE)]
    panels = [(g, o) for g, o in panels if any(group_of(lab) == g for lab in labels)]
    widths = [len(o) for _, o in panels]
    fig, axs = plt.subplots(1, len(panels), figsize=(1.0 * sum(widths) + 2, 4.6),
                            gridspec_kw={"width_ratios": widths}, squeeze=False)
    for ax, (g, order) in zip(axs[0], panels):
        labs = [lab for lab in labels if group_of(lab) == g]
        names = [n for n in order if n in scores[labs[0]]]
        for k, f in enumerate(FEATS):
            xs = np.arange(len(names)) + (k - 1) * 0.26
            vals = np.array([[score(scores[lab][n][f]) for n in names] for lab in labs])
            ax.bar(xs, vals.mean(0), width=0.24, color=FEAT_COLOR[f], label=FEAT_LABEL[f])
            for v in vals:
                ax.plot(xs, v, "o", color=INK2, ms=2)
        ch = [np.mean([scores[lab][n]["z"].get("chance", np.nan) for lab in labs]) for n in names]
        for i, c in enumerate(ch):
            if not np.isnan(c):
                ax.plot([i - 0.42, i + 0.42], [c, c], color=INK2, lw=1.2, ls="--")
        for i, n in enumerate(names):
            if scores[labs[0]][n]["control"]:
                ax.text(i, 1.03, "control", ha="center", fontsize=7, color=INK2)
        ax.set_xticks(range(len(names)), [NAMES[n] for n in names], rotation=40, ha="right", fontsize=8)
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(GROUP_NAME[g])
        ax.axhline(0, color=INK2, lw=0.5)
    axs[0][0].set_ylabel("held-out accuracy (categorical) or R² (continuous)")
    axs[0][0].plot([], [], ls="--", color=INK2, label="chance (most frequent class)")
    axs[0][0].legend(loc="lower left", fontsize=7)
    fig.suptitle("Linear decoding, 5-fold by episode, survey set; bars = mean of 3 seeds, dots = seeds",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "v3_an_decode_scores.png")
    plt.close(fig)


def fig_cross_time(ctg: dict, out: Path, plt, items=(("main_s0", "heading_blank", "steps since arrival"),
                                                      ("main_s0", "study_n_seen", "steps since landmark (study)"),
                                                      ("alone128_s0", "study_n_seen", "steps since landmark (study)"),
                                                      ("alone512_s0", "study_n_seen", "steps since landmark (study)"),
                                                      ("main_s0", "rule", "query step"),
                                                      ("alone128_s0", "rule", "query step"))):
    items = [it for it in items if f"{it[0]}__{it[1]}__z" in ctg]
    fig, axs = plt.subplots(len(items), 3, figsize=(8.4, 2.6 * len(items)), squeeze=False)
    for i, (lab, var, bname) in enumerate(items):
        for j, f in enumerate(FEATS):
            ax = axs[i, j]
            M = ctg[f"{lab}__{var}__{f}"]
            im = ax.imshow(M, origin="lower", cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            ax.set_title(f"{lab} · {NAMES[var]}\n{FEAT_LABEL[f]}", fontsize=7)
            ax.set_xlabel(f"test bin ({bname})", fontsize=7)
            if j == 0:
                ax.set_ylabel("train bin", fontsize=7)
            ax.tick_params(labelsize=6)
    fig.colorbar(im, ax=axs, fraction=0.02, pad=0.02, label="held-out accuracy")
    fig.suptitle("Generalization across time (train on one bin, test on every bin)", x=0.01, ha="left", fontsize=10,
                 color=INK2)
    fig.savefig(out / "v3_an_decode_cross_time.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run).expanduser().resolve()
    res = json.loads((run / "results.json").read_text())
    ctg = dict(np.load(run / "cross_time.npz"))
    out = run / "figures"
    out.mkdir(exist_ok=True)
    plt = setup()
    fig_scores(res, out, plt)
    fig_cross_time(ctg, out, plt)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
