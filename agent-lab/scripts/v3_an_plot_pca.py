"""Figures of scripts/v3_an_pca.py (v3.x direction 1, step 2). Only plotting: reads results.json and
trajectories.npz of a PCA run and writes PNGs to <run>/figures/.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_plot_pca --run <run dir of v3_an_pca>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hpcpfc_lab.analysis.plotstyle import (FEAT_NAME, GROUP_COLOR, GROUP_NAME, GROUPS, INK2, PHASE_COLOR, SERIES,
                                           group_of, setup)

PHASES = ("study", "delay", "query")


def by_group(labels):
    out = {g: [] for g in GROUPS}
    for lab in labels:
        out[group_of(lab)].append(lab)
    return out


def fig_dims(res: dict, out: Path, plt):
    labels, dims = res["labels"], res["dims"]
    groups = by_group(labels)
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ax = axs[0]
    for g, labs in groups.items():
        for feat, ls in (("z", "-"), ("untrained", "--")):
            curves = [np.cumsum(dims[lab][feat]["all"]["var_frac"]) for lab in labs]
            n = min(len(c) for c in curves)
            m = np.mean([c[:n] for c in curves], axis=0)
            ax.plot(np.arange(1, n + 1), m, ls=ls, color=GROUP_COLOR[g],
                    label=f"{GROUP_NAME[g]}" if feat == "z" else None)
    xc = [np.cumsum(dims[lab]["x"]["all"]["var_frac"]) for lab in labels]
    n = min(len(c) for c in xc)
    ax.plot(np.arange(1, n + 1), np.mean([c[:n] for c in xc], axis=0), ls=":", color=INK2, label="input x")
    ax.plot([], [], ls="--", color=INK2, label="untrained z (same inputs)")
    ax.set_xscale("log")
    ax.set_xlabel("principal components")
    ax.set_ylabel("cumulative variance explained")
    ax.set_title("Spectrum of z over all steps")
    ax.legend(loc="lower right")

    ax = axs[1]
    for gi, (g, labs) in enumerate(groups.items()):
        for feat, mk, fill in (("z", "o", True), ("untrained", "^", False)):
            vals = np.array([[dims[lab][feat].get(ph, {}).get("signal_pr", np.nan) for ph in PHASES]
                             for lab in labs])
            xs = np.arange(3) + (gi - 1.5) * 0.12
            ax.plot(xs, vals.mean(0), color=GROUP_COLOR[g], ls="-" if feat == "z" else "--", lw=1.2)
            for v in vals:
                ax.plot(xs, v, ls="none", marker=mk, color=GROUP_COLOR[g], mfc=GROUP_COLOR[g] if fill else "none",
                        ms=4, alpha=0.8)
    ax.set_xticks(range(3), PHASES)
    ax.set_ylabel("participation ratio of cov(z) - cov(noise)")
    ax.set_title("Effective dimension by phase (noise removed)")
    ax.plot([], [], "o-", color=INK2, label="trained z")
    ax.plot([], [], "^--", color=INK2, mfc="none", label="untrained z")
    ax.legend(loc="upper right")

    ax = axs[2]
    for g, labs in groups.items():
        lab = labs[0]
        d = dims[lab]["z"]["all"]
        v = np.asarray(d["var_frac"]) * d["total_var"]
        nv = np.asarray(d["noise_var_on_pcs"])[:len(v)]
        k = np.arange(1, len(v) + 1)
        ax.plot(k, v, color=GROUP_COLOR[g], label=f"{lab}: z")
        ax.plot(k, nv, color=GROUP_COLOR[g], ls=":", lw=1.2)
    ax.plot([], [], ls=":", color=INK2, label="PFC's own noise along the same PCs")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("principal component of z")
    ax.set_ylabel("variance")
    ax.set_title("Variance per PC vs the noise (seed 0)")
    ax.legend(loc="lower left", fontsize=7)
    fig.suptitle("v3-M3 PFC states (survey set: 6 rules, L 2-8, 3 delays, both regions; 3 seeds per group)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "v3_an_dims.png")
    plt.close(fig)


def fig_similarity(res: dict, out: Path, plt):
    labels = res["labels"]
    pairs = res["pairs"]
    n = len(labels)
    M = np.full((n, n), np.nan)
    U = np.full((n, n), np.nan)
    for i, a in enumerate(labels):
        M[i, i] = 1.0
        for j, b in enumerate(labels):
            k = f"{a}|{b}|study_delay"
            if k in pairs:
                M[i, j] = M[j, i] = pairs[k]["cka"]
                U[i, j] = U[j, i] = pairs[k]["untrained_cka"]
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0, 0.8]})
    ax = axs[0]
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, f"{M[i, j]:.2f}"[1:], ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] > 0.6 else INK2)
    short = [lab.replace("alone", "a").replace("main", "main") for lab in labels]
    ax.set_xticks(range(n), short, rotation=90, fontsize=7)
    ax.set_yticks(range(n), short, fontsize=7)
    ax.grid(False)
    ax.set_title("Linear CKA of z, study + delay steps")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    ax = axs[1]
    cats = {"main vs main": [], "alone vs alone\nsame width": [], "alone vs alone\nother width": [],
            "main vs alone": []}
    ucats = {k: [] for k in cats}
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            if j <= i:
                continue
            ga, gb = group_of(a), group_of(b)
            if ga == "main" and gb == "main":
                c = "main vs main"
            elif "main" in (ga, gb):
                c = "main vs alone"
            elif ga == gb:
                c = "alone vs alone\nsame width"
            else:
                c = "alone vs alone\nother width"
            cats[c].append(M[i, j])
            if a.split("_s")[-1] != b.split("_s")[-1]:          # untrained pairs of the same seed share their init
                ucats[c].append(U[i, j])
    for k, (c, vals) in enumerate(cats.items()):
        ax.bar(k, np.mean(vals), width=0.6, color=SERIES[0])
        ax.plot(np.full(len(vals), k) + np.linspace(-0.15, 0.15, len(vals)), vals, "o", color=INK2, ms=2.5)
        ax.plot(k + 0.38, np.mean(ucats[c]), marker="_", ms=16, mew=2, color=SERIES[1])
    ax.plot([], [], marker="_", ls="none", ms=12, mew=2, color=SERIES[1],
            label="untrained z, same pairs\n(different seeds only)")
    ax.bar([], [], color=SERIES[0], label="trained z")
    ax.set_xticks(range(len(cats)), list(cats), fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("linear CKA (study + delay)")
    ax.set_title("Who is similar to whom")
    ax.legend(loc="upper right", fontsize=7)

    ax = axs[2]
    for gi, g in enumerate(GROUPS):
        labs = [lab for lab in labels if group_of(lab) == g]
        vals = [pairs[f"{lab}|{lab}:untrained|all"]["cka"] for lab in labs]
        ax.bar(gi, np.mean(vals), color=GROUP_COLOR[g], width=0.6)
        ax.plot(np.full(len(vals), gi), vals, "o", color=INK2, ms=3)
    ax.set_xticks(range(len(GROUPS)), [GROUP_NAME[g].replace("PFC alone ", "alone ") for g in GROUPS], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("linear CKA, all steps")
    ax.set_title("Trained z vs its untrained z\n(same seed, same inputs)")
    fig.tight_layout()
    fig.savefig(out / "v3_an_similarity.png")
    plt.close(fig)


def fig_trajectories(tr, out: Path, plt, labels=("main_s0", "alone128_s0", "alone512_s0"),
                     rules=("A1", "A5", "A3", "B2", "B0")):
    fig, axs = plt.subplots(len(labels), len(rules), figsize=(3.0 * len(rules), 2.9 * len(labels)))
    for i, lab in enumerate(labels):
        for j, r in enumerate(rules):
            ax = axs[i, j]
            key = f"{lab}__{r}_proj"
            if key not in tr:
                ax.axis("off")
                continue
            P, ph = tr[key], tr[f"{lab}__{r}_phase"]
            for k, name in enumerate(PHASES):
                m = ph == k
                if m.any():
                    idx = np.flatnonzero(m)
                    idx = np.concatenate([[max(idx[0] - 1, 0)], idx])     # connect to the previous phase
                    ax.plot(P[idx, 0], P[idx, 1], color=PHASE_COLOR[name], lw=1.0,
                            label=name if (i == 0 and j == 0) else None)
            pc = tr[f"{lab}__{r}_percept"]
            ax.plot(P[pc, 0], P[pc, 1], "o", ms=4, mfc="white", mec=PHASE_COLOR["study"], mew=1.2,
                    label="landmark seen" if (i == 0 and j == 0) else None)
            jm = tr[f"{lab}__{r}_jump"]
            ax.plot(P[jm, 0], P[jm, 1], "D", ms=4, color=PHASE_COLOR["query"],
                    label="jump" if (i == 0 and j == 0) else None)
            sc = tr[f"{lab}__{r}_scored"]
            ax.plot(P[sc, 0], P[sc, 1], "*", ms=9, color=SERIES[3], mec=INK2, mew=0.4,
                    label="scored answer" if (i == 0 and j == 0) else None)
            ax.plot(P[0, 0], P[0, 1], "s", ms=5, color=INK2)
            info = tr[f"{lab}__{r}_info"]
            ax.set_title(f"{lab}  {r}  ({'right' if info[3] else 'wrong'})", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel("PC2")
            if i == len(labels) - 1:
                ax.set_xlabel("PC1")
    fig.legend(loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Single episodes (L = 4, delay 20) on each network's own PC1-PC2 (square: t = 0)", y=1.06,
                 fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "v3_an_trajectories.png")
    plt.close(fig)


def fig_study_means(tr, out: Path, plt, labels=("main_s0", "alone128_s0", "alone256_s0", "alone512_s0"), L=8):
    fig, axs = plt.subplots(1, len(labels), figsize=(3.4 * len(labels), 3.3))
    cmap = plt.get_cmap("Blues")
    for ax, lab in zip(axs, labels):
        keys, P = tr[f"{lab}__study_keys"], tr[f"{lab}__study_means_proj"]
        m = keys[:, 0] == L
        k, p = keys[m], P[m]
        order = np.lexsort((k[:, 2], k[:, 1]))
        k, p = k[order], p[order]
        ax.plot(p[:, 0], p[:, 1], color=INK2, lw=0.6, alpha=0.6)
        sc = ax.scatter(p[:, 0], p[:, 1], c=k[:, 1], cmap=cmap, vmin=-1, vmax=L + 2, s=14, edgecolor="none")
        first = k[:, 2] == 0
        ax.scatter(p[first, 0], p[first, 1], s=40, facecolor="none", edgecolor=SERIES[1], lw=1.2)
        ax.set_title(lab, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    cb = fig.colorbar(sc, ax=axs, fraction=0.02, pad=0.01)
    cb.set_label("landmarks seen")
    fig.suptitle(f"Study phase, mean z per (landmarks seen, steps since the last one), L = {L}; orange ring: the step "
                 "a landmark is read", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.savefig(out / "v3_an_study_means.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run).expanduser().resolve()
    res = json.loads((run / "results.json").read_text())
    tr = dict(np.load(run / "trajectories.npz"))
    out = run / "figures"
    out.mkdir(exist_ok=True)
    plt = setup()
    fig_dims(res, out, plt)
    fig_similarity(res, out, plt)
    fig_trajectories(tr, out, plt)
    fig_study_means(tr, out, plt)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
