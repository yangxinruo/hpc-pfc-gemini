"""Figures of scripts/v3_an_slots.py (v3.x direction 1, step 4). Only plotting: reads results.json and matrices.npz
of a slots run and writes PNGs to <run>/figures/.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_plot_slots --run <run dir of v3_an_slots>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hpcpfc_lab.analysis.plotstyle import GROUP_COLOR, GROUP_NAME, GROUPS, INK2, SERIES, group_of, setup

FEATS = ("z", "x", "untrained")
FEAT_LABEL = {"z": "trained z", "x": "input x, same step", "untrained": "untrained z, same inputs"}
FEAT_LS = {"z": "-", "x": ":", "untrained": "--"}


def groups_of(labels):
    out = {g: [lab for lab in labels if group_of(lab) == g] for g in GROUPS}
    return {g: v for g, v in out.items() if v}


def curve(nets, labs, part, keys, feat, field="acc"):
    vals = np.array([[nets[lab][part].get(str(k), {}).get(feat, {}).get(field, np.nan) for k in keys]
                     for lab in labs])
    return vals


def fig_content(res: dict, out: Path, plt):
    nets = res["networks"]
    G = groups_of(res["labels"])
    fig, axs = plt.subplots(3, len(G), figsize=(3.4 * len(G), 9.2), squeeze=False, sharey="row")
    lags_s = list(range(8))
    lags_r = list(range(-4, 5))
    for c, (g, labs) in enumerate(G.items()):
        ax = axs[0, c]
        for f in FEATS:
            v = curve(nets, labs, "study_lag", lags_s, f)
            ax.plot(lags_s, np.nanmean(v, 0), FEAT_LS[f], color=GROUP_COLOR[g] if f != "x" else INK2, marker="o",
                    ms=3, mfc="white" if f != "z" else None, label=FEAT_LABEL[f])
        ch = np.nanmean(curve(nets, labs, "study_lag", lags_s, "z", "chance"), 0)
        ax.plot(lags_s, ch, color=INK2, lw=0.8, ls="-.", label="chance (1 / L)")
        ax.set_title(f"{GROUP_NAME[g]}\nstudy, between landmarks", fontsize=9)
        ax.annotate("lag 0: a 2% trace\nis still in the input", (0, 0.97), (1.2, 0.86), fontsize=7, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
        ax.set_xlabel("landmarks back (0 = the one just passed)")
        ax = axs[1, c]
        for k, L in enumerate((4, 6, 8)):
            keys = [f"L{L}_j{j}" for j in range(1, L + 1)]
            v = np.array([[nets[lab]["query_start"][key]["z"]["acc"] for key in keys] for lab in labs])
            u = np.array([[nets[lab]["query_start"][key]["untrained"]["acc"] for key in keys] for lab in labs])
            col = SERIES[4 + k]
            ax.plot(range(1, L + 1), v.mean(0), "-o", ms=3, color=col, label=f"L = {L}, trained z")
            ax.plot(range(1, L + 1), u.mean(0), "--", lw=1, color=col, label=f"L = {L}, untrained z")
            ax.plot([1, L], [1 / L, 1 / L], color=col, lw=0.8, ls="-.")
        ax.set_title("query start (first step PFC drives)", fontsize=9)
        ax.set_xlabel("object slot on the route (1 = first)")
        ax = axs[2, c]
        for f in FEATS:
            v = curve(nets, labs, "replay_lag", lags_r, f)
            ax.plot(lags_r, np.nanmean(v, 0), FEAT_LS[f], color=GROUP_COLOR[g] if f != "x" else INK2, marker="o",
                    ms=3, mfc="white" if f != "z" else None)
        ch = np.nanmean(curve(nets, labs, "replay_lag", lags_r, "z", "chance"), 0)
        ax.plot(lags_r, ch, color=INK2, lw=0.8, ls="-.")
        ax.axvline(0, color=INK2, lw=0.5)
        ax.set_title("replay, on each scored answer", fontsize=9)
        ax.set_xlabel("objects ahead in the replay (0 = due now)")
    for r in range(3):
        axs[r, 0].set_ylabel("object identified (held-out episodes)")
        for ax in axs[r]:
            ax.set_ylim(0, 1.02)
    axs[0, 0].legend(loc="upper right", fontsize=7)
    axs[1, -1].legend(loc="upper right", fontsize=6)
    fig.suptitle("Which objects of the route can be read out of PFC's state (A1 + A5, L 2-8; mean of 3 seeds)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "v3_an_slots_content.png")
    plt.close(fig)


def frame_summary(M: np.ndarray, chance: float) -> tuple[float, float]:
    """Above-chance accuracy on the diagonal (same time bin) and on the adjacent bins (|a - b| = 1) of the cross-time
    matrices (n_coord, nb, nb), NaN-aware."""
    nb = M.shape[1]
    adj = np.abs(np.subtract.outer(np.arange(nb), np.arange(nb))) == 1
    d = np.nanmean(np.stack([np.diag(m) for m in M])) - chance
    o = np.nanmean(np.stack([m[adj] for m in M])) - chance
    return float(d), float(o)


def fig_frames(res: dict, mats: dict, out: Path, plt):
    G = groups_of(res["labels"])
    phases = (("study", 1 / 8, "between landmarks, L = 8, objects 1+ back", "landmark just passed"),
              ("replay", 1 / 6, "on the scored answers, L = 6", "answer index"))
    fig, axs = plt.subplots(2, 3, figsize=(12.8, 7.6), layout="constrained")
    for r, (phase, chance, what, unit) in enumerate(phases):
        ax = axs[r, 0]
        names = [g for g in G if not (phase == "replay" and g == "main")]
        xs = np.arange(len(names))
        for k, frame in enumerate(("absolute", "relative")):
            dd, oo = [], []
            for g in names:
                s = [frame_summary(mats[f"{lab}__frame_{phase}_{frame}"], chance) for lab in G[g]]
                dd.append(np.mean([a for a, _ in s]))
                oo.append(np.mean([b for _, b in s]))
            col = SERIES[0] if frame == "absolute" else SERIES[1]
            ax.bar(xs + (k - 0.5) * 0.38, oo, width=0.36, color=col, label=f"{frame}: next / previous bin")
            ax.plot(xs + (k - 0.5) * 0.38, dd, "_", ms=14, mew=2, color=INK2,
                    label="same bin (diagonal)" if k == 0 else None)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks(xs, [GROUP_NAME[g].replace("PFC alone ", "alone ") for g in names], fontsize=8)
        ax.set_ylabel("object identified, above chance")
        ax.set_title(f"{phase} ({what}):\ndoes a decoder carry over to the next bin?", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        for c, frame in enumerate(("absolute", "relative")):
            ax = axs[r, c + 1]
            lab = "alone512_s0"
            M = np.nanmean(mats[f"{lab}__frame_{phase}_{frame}"], axis=0)
            im = ax.imshow(M, origin="lower", cmap="Blues", vmin=0, vmax=0.8)
            ax.grid(False)
            b0 = 2 if phase == "study" else 1
            ax.set_xticks(range(M.shape[0]), range(b0, b0 + M.shape[0]))
            ax.set_yticks(range(M.shape[0]), range(b0, b0 + M.shape[0]))
            ax.set_xlabel(f"test bin ({unit})")
            ax.set_ylabel(f"train bin ({unit})")
            fixed = "route slot fixed" if frame == "absolute" else "lag from the current position fixed"
            ax.set_title(f"{lab}, {phase}: {frame}\n({fixed}; mean over coordinates)", fontsize=8)
    fig.colorbar(im, ax=axs[:, 1:], fraction=0.03, pad=0.02, label="object identified")
    fig.suptitle("Absolute vs relative slots: content decoders (trained z) tested in other time bins, held-out "
                 "episodes", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.savefig(out / "v3_an_slots_frames.png")
    plt.close(fig)


def fig_encoding(res: dict, mats: dict, out: Path, plt):
    nets = res["networks"]
    G = groups_of(res["labels"])
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.0), gridspec_kw={"width_ratios": [1.6, 1, 1, 1]},
                            layout="constrained")
    ax = axs[0]
    for g, labs in G.items():
        for k, L in enumerate((4, 6, 8)):
            v = np.array([nets[lab]["encoding"][f"L{L}"]["share"] for lab in labs]).mean(0)
            off = {4: 0, 6: 5, 8: 12}[L]
            ax.plot(np.arange(1, L + 1) + off, v, "-o", ms=3, color=GROUP_COLOR[g],
                    label=GROUP_NAME[g] if k == 0 else None)
    for L, off in ((4, 0), (6, 5), (8, 12)):
        ax.text(off + (L + 1) / 2, ax.get_ylim()[1] * 0.98 if ax.get_ylim()[1] > 0 else 0.1, f"L = {L}",
                ha="center", va="top", fontsize=8, color=INK2)
    ax.set_xticks([])
    ax.set_xlabel("object slot 1 .. L, for L = 4, 6, 8")
    ax.set_ylabel("share of z's held-out variance (query start)")
    ax.set_title("Encoding model z = Σ A_j R_p e_j, cross-validated", fontsize=9)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    for ax, lab in zip(axs[1:], ("alone128_s0", "alone256_s0", "alone512_s0")):     # main: share 0, no subspace
        key = f"{lab}__encoding_overlap_L6"
        if key not in mats:
            ax.axis("off")
            continue
        im = ax.imshow(mats[key], cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(6), range(1, 7))
        ax.set_yticks(range(6), range(1, 7))
        rnd = nets[lab]["encoding"]["L6"]["random_overlap"]
        share = np.mean(nets[lab]["encoding"]["L6"]["share"])
        ax.set_title(f"{lab}, L = 6\nsubspace overlap (random {rnd:.3f})\nmean share {share:.3f}", fontsize=8)
        ax.set_xlabel("slot")
    fig.colorbar(im, ax=axs[1:], fraction=0.02, pad=0.02)
    fig.savefig(out / "v3_an_slots_encoding.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run).expanduser().resolve()
    res = json.loads((run / "results.json").read_text())
    res["labels"] = [lab for lab in res["labels"] if lab in res["networks"]]
    mats = dict(np.load(run / "matrices.npz"))
    out = run / "figures"
    out.mkdir(exist_ok=True)
    plt = setup()
    fig_content(res, out, plt)
    fig_frames(res, mats, out, plt)
    fig_encoding(res, mats, out, plt)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
