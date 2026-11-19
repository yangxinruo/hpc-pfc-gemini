"""Figures of the v3-M4 analyses (v3.x direction 1): scripts/v3_an_m4_b4.py (B4's early answers),
scripts/v3_an_n.py (how n changes z) and scripts/v3_an_m4_region.py (the learned r in the test half). Only plotting:
reads the runs' results and writes PNGs to <run>/figures/.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_plot_m4 --b4 <run dir of v3_an_m4_b4>
    .venv/bin/python -m scripts.v3_an_plot_m4 --n <run dir of v3_an_n>
    .venv/bin/python -m scripts.v3_an_plot_m4 --region <run dir of v3_an_m4_region>
    .venv/bin/python -m scripts.v3_an_plot_m4 --edge <run dir of v3_an_m4_edge> --b4 <run dir of v3_an_m4_b4>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hpcpfc_lab.analysis.plotstyle import INK2, SERIES, setup

NET_COLOR = {"x32": SERIES[0], "learned": SERIES[1]}
FEAT_COLOR = {"z": SERIES[0], "x": SERIES[1], "untrained": SERIES[2]}
FEAT_LABEL = {"z": "trained z", "x": "input x, same step", "untrained": "untrained z, same inputs"}


def fig_b4(run: Path, plt):
    res = json.loads((run / "results.json").read_text())
    arr = dict(np.load(run / "arrays.npz"))
    labels = list(res)
    out = run / "figures"
    out.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(15, 8.6), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(gs[0, 0:2])
    xs = np.arange(len(labels))
    for k, f in enumerate(("z", "x", "untrained")):
        v = [res[l]["visited"][f]["early_as2"] or 0 for l in labels]
        ax.bar(xs + (k - 1) * 0.22, v, width=0.2, color=FEAT_COLOR[f], label=f"early episodes: {FEAT_LABEL[f]}")
    ax.plot(xs - 0.22, [res[l]["visited"]["z"]["scripted_decision_as2"] for l in labels], "_", ms=12, mew=2,
            color=INK2, label="scripted episodes, held out (trained z)")
    for i, l in enumerate(labels):
        ax.text(i, 1.02, f"early {res[l]['counts']['early']}\ncue = Y {res[l]['early_cue']['Y']:.2f}", ha="center",
                fontsize=7, color=INK2)
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("decision step decoded as 'Y visited'")
    ax.set_title("At the step it answers early, does PFC 'think' it went to Y?", fontsize=9)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.88))

    ax = fig.add_subplot(gs[0, 2])
    lab = max(labels, key=lambda l: res[l]["counts"]["early"])
    bins = np.linspace(-0.6, 1.6, 45)
    for key, name, col in (("proj_scripted_1", "scripted, after X", SERIES[0]),
                           ("proj_scripted_2", "scripted, after Y", SERIES[2]),
                           ("proj_early", "early, decision step", SERIES[1])):
        v = arr[f"{lab}__z__{key}"]
        ax.hist(v, bins=bins, density=True, histtype="step", lw=1.6, color=col, label=f"{name} ({len(v)})")
    ax.set_xlabel("position on the axis 'after X' (0) -> 'after Y' (1), trained z")
    ax.set_ylabel("density")
    ax.set_title(f"{lab}: where the early episodes' state sits", fontsize=9)
    ax.legend(fontsize=7)

    ax = fig.add_subplot(gs[0, 3])
    names = [n for n in ("token", "x_rec", "r", "v_in", "v_out") if any(res[l]["input_blocks_auc"].get(n) for l in labels)]
    for i, l in enumerate(labels):
        v = [res[l]["input_blocks_auc"].get(n) or np.nan for n in names]
        ax.plot(range(len(names)), v, "o-", color=NET_COLOR[l.split("_")[0]], ms=3, lw=1, alpha=0.8,
                label=l.split("_")[0] if l.endswith("s0") else None)
    ax.axhline(0.5, color=INK2, lw=0.6, ls="--")
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("AUC, early vs scripted (held out)")
    ax.set_title("Which input at the decision step\npredicts an early answer", fontsize=9)
    ax.legend(fontsize=7)

    show = [l for l in ("x32_s0", "x32_s2", "learned_s2") if l in labels]
    for k, l in enumerate(show):
        ax = fig.add_subplot(gs[1, k])
        M = arr[f"{l}__early_by_x_site"]
        im = ax.imshow(M, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                ax.text(c, r, f"{M[r, c]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[r, c] > 0.5 else INK2)
        ax.set_xticks(range(M.shape[1]))
        ax.set_yticks(range(M.shape[0]))
        ax.set_xlabel("X's site column in the region")
        ax.set_ylabel("X's site row")
        ax.set_title(f"{l}: share answering early, by X's site", fontsize=9)
    ax = fig.add_subplot(gs[1, 3])
    sw = [res[l]["r_swap"] for l in labels]
    ax.bar(xs - 0.25, [s.get("early_jump_with_row3", np.nan) for s in sw], width=0.24, color=SERIES[0],
           label="early episodes: r of row 3 -> 'jump'")
    ax.bar(xs, [s["mid_stay_with_row7"] for s in sw], width=0.24, color=SERIES[1],
           label="X in rows 2-5: r of row 7 -> 'stay'")
    ax.bar(xs + 0.25, [s["mid_stay_with_row0"] for s in sw], width=0.24, color=SERIES[3],
           label="X in rows 2-5: r of row 0 -> 'stay'")
    ax.set_xticks(xs, [l.replace("learned", "lrn") for l in labels], fontsize=7, rotation=30)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of decisions that flip")
    ax.set_title("Swap only r at the decision step\n(one step, open loop, no noise)", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.suptitle("B4 'answers after X without going to Y' (v3-M4, 1920 B4 episodes per network, training half)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.savefig(out / "v3_an_m4_b4.png")
    plt.close(fig)
    print(f"figures in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b4", default=None)
    ap.add_argument("--n", default=None)
    ap.add_argument("--region", default=None)
    ap.add_argument("--edge", default=None, help="needs --b4 too (the early counts)")
    args = ap.parse_args()
    plt = setup()
    if args.edge:
        fig_edge(Path(args.edge).expanduser().resolve(), Path(args.b4).expanduser().resolve(), plt)
    elif args.b4:
        fig_b4(Path(args.b4).expanduser().resolve(), plt)
    if args.n:
        fig_n(Path(args.n).expanduser().resolve(), plt)
    if args.region:
        fig_region(Path(args.region).expanduser().resolve(), plt)


def fig_edge(run: Path, b4_run: Path, plt):
    res = json.loads((run / "results.json").read_text())
    b4 = json.loads((b4_run / "results.json").read_text())
    arr = dict(np.load(run / "arrays.npz"))
    labels = list(res)
    out = run / "figures"
    out.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(16, 8.4), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    for k, l in enumerate(("x32_s0", "learned_s0", "learned_s2")):
        ax = fig.add_subplot(gs[0, k])
        D = arr[f"{l}__r_rows"]
        im = ax.imshow(D, origin="lower", cmap="Blues", vmin=0, vmax=D.max())
        ax.grid(False)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xlabel("site row")
        ax.set_ylabel("site row")
        ax.set_title(f"{l}: distance between the r of two site rows\n(rows 0-7: {D[0, 7]:.2f}; neighbours: "
                     f"{np.mean([D[i, i + 1] for i in range(7)]):.2f})", fontsize=8)
    ax = fig.add_subplot(gs[0, 3])
    for l in labels:
        ratio = res[l]["r_row0_row7"] / res[l]["r_adjacent"]
        early = b4[l]["counts"]["early"] / b4[l]["n"]
        ax.plot(ratio, early, "o", ms=7, color=NET_COLOR[l.split("_")[0]])
        ax.annotate(l, (ratio, early), (5, 3), textcoords="offset points", fontsize=7, color=INK2)
    ax.axvline(1.0, color=INK2, lw=0.6, ls="--")
    ax.set_xlabel("r distance rows 0-7 / neighbouring rows\n(1: the code wraps, row 7 next to row 0)")
    ax.set_ylabel("share of B4 episodes answered early")
    ax.set_title("Wrapped r and early answers (6 networks)", fontsize=9)
    rows = np.arange(8)
    for k, (key, title, ylabel) in enumerate((("margin", "Stay - jump logit at the decision step\n(scripted episodes, no noise)", "logit margin (0 = threshold)"),
                                              ("push_answer", "Training's pull on that decision: answer loss\n(dashed: imitation loss)", "d/d jump - d/d stay (> 0: toward stay)"),
                                              ("scripted_acc", "Accuracy when PFC does go to Y\n(scripted episodes)", "accuracy"))):
        ax = fig.add_subplot(gs[1, k])
        for l in labels:
            v = [r[key] if r[key] is not None else np.nan for r in res[l]["by_row"]]
            ax.plot(rows, v, "-o", ms=3, lw=1.2, color=NET_COLOR[l.split("_")[0]], alpha=0.85,
                    label=l.split("_")[0] if l.endswith("s0") else None)
            if key == "push_answer":
                vi = [r["push_imitation"] if r["push_imitation"] is not None else np.nan for r in res[l]["by_row"]]
                ax.plot(rows, vi, "--", lw=1, color=NET_COLOR[l.split("_")[0]], alpha=0.6)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks(rows)
        ax.set_xlabel("X's site row")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9)
        if k == 0:
            ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[1, 3])
    for l in labels:
        v = [r["early_share"] for r in res[l]["by_row"]]
        ax.plot(rows, v, "-o", ms=3, lw=1.2, color=NET_COLOR[l.split("_")[0]], alpha=0.85)
    ax.set_xticks(rows)
    ax.set_xlabel("X's site row")
    ax.set_ylabel("share answered early")
    ax.set_title("Early answers by X's row", fontsize=9)
    fig.suptitle("Why X on the top / bottom row makes B4 skip Y (v3-M4; 1920 B4 episodes per network; the training's "
                 "gradients computed on the same episodes, no update)", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.savefig(out / "v3_an_m4_edge.png")
    plt.close(fig)
    print(f"figures in {out}")


def fig_n(run: Path, plt):
    res = json.loads((run / "results.json").read_text())
    labels = list(res)
    sits = ("arrived", "walk_last", "walk_blank", "walk_next", "stopped")
    names = {"arrived": "right after a jump", "walk_last": "walking, still\nreads the last one",
             "walk_blank": "walking,\nreads nothing", "walk_next": "walking, reads\nthe next one",
             "stopped": "stopped"}
    out = run / "figures"
    out.mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    xs = np.arange(len(sits))
    ax = axs[0]
    for i, l in enumerate(labels):
        q = np.array([res[l][s]["n_q"] if s in res[l] else [np.nan] * 3 for s in sits])
        col = SERIES[0] if l.startswith("main") else SERIES[1]
        off = (i - len(labels) / 2) * 0.06
        ax.vlines(xs + off, q[:, 0], q[:, 2], color=col, lw=1, alpha=0.7)
        ax.plot(xs + off, q[:, 1], "o", color=col, ms=3, label=("v3-M3 main" if l == "main_s0" else
                                                                 "v3-M4 x32" if l == "x32_s0" else None))
    ax.set_xticks(xs, [names[s] for s in sits], fontsize=7)
    ax.set_ylabel("n (median, 5-95%)")
    ax.set_title("What n is in each situation of the query", fontsize=9)
    ax.legend(fontsize=7)
    for ax, key, title in ((axs[1], "set1", "set n = 1 (\"it is not what I cued\")"),
                           (axs[2], "set0", "set n = 0 (\"it is what I cued\")")):
        for i, l in enumerate(labels):
            v = [res[l][s][key]["cmd_changed"] if s in res[l] else np.nan for s in sits]
            col = SERIES[0] if l.startswith("main") else SERIES[1]
            ax.plot(xs + (i - len(labels) / 2) * 0.06, v, "o", color=col, ms=4)
        for k, s in enumerate(sits):
            dz = np.mean([res[l][s][key]["dz_over_step"] for l in labels if s in res[l]])
            ax.text(k, 1.02, f"|dz| {dz:.2f}", ha="center", fontsize=7, color=INK2)
        ax.set_xticks(xs, [names[s] for s in sits], fontsize=7)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("share of steps whose command changes")
        ax.set_title(f"One step, open loop: {title}", fontsize=9)
    axs[1].text(0.15, 0.3, "every change is\nwalk / stay -> jump", fontsize=7, color=INK2)
    fig.suptitle("How the mismatch n acts on PFC (|dz|: change of z relative to a normal step; route rules, "
                 "from t_act on)", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.savefig(out / "v3_an_n.png")
    plt.close(fig)
    print(f"figures in {out}")


def fig_region(run: Path, plt):
    res = json.loads((run / "results.json").read_text())
    labels = list(res)
    feats = ("z", "x", "untrained")
    out = run / "figures"
    out.mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.4), layout="constrained")
    xs = np.arange(len(labels))
    for ax, key, title, ylabel in ((axs[0], "off_pc", "Leaving the training half's subspace",
                                    "variance outside the 95% PCs:\ntest half / held-out training half"),
                                   (axs[1], "nn", "Distance to the nearest training-half state",
                                    "median nearest-neighbour distance:\ntest half / held-out training half")):
        for k, f in enumerate(feats):
            v = [res[l][f][key]["all"]["ratio"] if key == "off_pc" else res[l][f][key]["ratio"] for l in labels]
            ax.bar(xs + (k - 1) * 0.26, v, width=0.24, color=FEAT_COLOR[f], label=FEAT_LABEL[f])
        ax.axhline(1.0, color=INK2, lw=0.8, ls="--")
        ax.set_xticks(xs, labels, fontsize=7, rotation=30)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9)
    axs[0].legend(fontsize=7, loc="upper left")
    ax = axs[2]
    for k, f in enumerate(("z", "x")):
        held = [res[l][f]["position"]["held_x"] for l in labels]
        test = [res[l][f]["position"]["test_x"] for l in labels]
        ax.bar(xs + (k - 0.5) * 0.36, test, width=0.34, color=FEAT_COLOR[f], label=f"{FEAT_LABEL[f]}: test half")
        ax.plot(xs + (k - 0.5) * 0.36, held, "_", ms=12, mew=2, color=INK2,
                label="held-out training half" if k == 0 else None)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(xs, labels, fontsize=7, rotation=30)
    ax.set_ylabel("R² of the pointer's x (within its half)")
    ax.set_title("Is a test-half place read as the same\ntraining-half place? (decoder fitted on the training half)",
                 fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    ax = axs[3]
    for l in labels:
        tc = res[l]["z"]["time"]
        v = [np.nan if a is None else a for a in tc["study"]] + [np.nan] + \
            [np.nan if a is None else a for a in tc["query"][:8]]
        ax.plot(range(len(v)), v, "-o", ms=3, color=NET_COLOR[l.split("_")[0]], lw=1.2,
                label=l.split("_")[0] if l.endswith("s0") else None)
    ax.axhline(1.0, color=INK2, lw=0.8, ls="--")
    n_s = len(res[labels[0]]["z"]["time"]["study"])
    ax.set_xticks(list(range(0, n_s, 2)) + [n_s + 1 + i for i in range(0, 8, 2)],
                  [f"S{i}" for i in range(0, n_s, 2)] + [f"Q{2 * i}" for i in range(0, 8, 2)], fontsize=7)
    ax.set_xlabel("study: landmarks seen (S)  |  query: steps from its start (Q)")
    ax.set_ylabel("off-subspace ratio, trained z")
    ax.set_title("When z drifts off (test / training half)", fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle("v3-M4 with the learned exit 1: the test half, against x32 (r the same in both halves); "
                 "1740 episodes per network, every rule, both halves", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.savefig(out / "v3_an_m4_region.png")
    plt.close(fig)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
