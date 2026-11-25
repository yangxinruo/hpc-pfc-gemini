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
    fig = plt.figure(figsize=(13, 9), layout="constrained")
    sub = fig.subfigures(2, 1, height_ratios=[1, 1])
    top = sub[0].subplots(1, 1, squeeze=False)[0]
    bottom = sub[1].subplots(1, max(len(panels) - 1, 1), squeeze=False, sharey=True)[0]
    axes = list(top) + list(bottom)
    for ax, (g, order) in zip(axes, panels):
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
    for ax in (axes[0], axes[1] if len(axes) > 1 else axes[0]):
        ax.set_ylabel("held-out accuracy (categorical) or R² (continuous)")
    axes[0].plot([], [], ls="--", color=INK2, label="chance (most frequent class)")
    axes[0].legend(loc="upper left", fontsize=7, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Linear decoding, 5-fold by episode, survey set; bars = mean of 3 seeds, dots = seeds",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.savefig(out / "v3_an_decode_scores.png")
    plt.close(fig)


def fig_cross_time(ctg: dict, out: Path, plt, items=(("main_s0", "heading_blank", "steps since arrival"),
                                                      ("main_s0", "study_n_seen", "steps since landmark"),
                                                      ("alone128_s0", "study_n_seen", "steps since landmark"),
                                                      ("alone512_s0", "study_n_seen", "steps since landmark"),
                                                      ("main_s0", "rule", "query step"),
                                                      ("alone128_s0", "rule", "query step"))):
    from hpcpfc_lab.tasks.route import RULES  # noqa: F401  (rule names only in the titles)
    bins_of = {"heading_blank": list(range(1, 8)), "study_n_seen": list(range(8)), "rule": list(range(16))}
    items = [it for it in items if f"{it[0]}__{it[1]}__z" in ctg]
    fig, axs = plt.subplots(len(items), 3, figsize=(8.6, 2.5 * len(items)), squeeze=False, layout="constrained")
    for i, (lab, var, bname) in enumerate(items):
        M0 = ctg[f"{lab}__{var}__z"]
        keep = ~np.all(np.isnan(M0), axis=1)
        bins = np.asarray(bins_of[var])[keep]
        for j, f in enumerate(FEATS):
            ax = axs[i, j]
            M = ctg[f"{lab}__{var}__{f}"][np.ix_(keep, keep)]
            im = ax.imshow(M, origin="lower", cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            step = max(1, len(bins) // 6)
            ax.set_xticks(range(0, len(bins), step), bins[::step], fontsize=7)
            ax.set_yticks(range(0, len(bins), step), bins[::step], fontsize=7)
            if i == 0:
                ax.set_title(FEAT_LABEL[f], fontsize=9)
            ax.set_xlabel(f"test: {bname}", fontsize=7)
            if j == 0:
                ax.set_ylabel(f"{lab}\n{NAMES[var]}\ntrain: {bname}", fontsize=7)
    fig.colorbar(im, ax=axs, fraction=0.025, pad=0.01, label="held-out accuracy")
    fig.suptitle("Generalization across time: decoder trained on one bin, tested on every bin (held-out episodes)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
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
