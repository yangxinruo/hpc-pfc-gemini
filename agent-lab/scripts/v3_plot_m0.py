"""Figures of the v3-M0 checks (scripts/v3_m0_check.py, scripts/v3_m0_exit1.py). Plotting only: reads a run directory.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_m0 --run <run directory of v3_m0_check>
    .venv/bin/python -m scripts.v3_plot_m0 --run <run directory> --exit1 <run directory of v3_m0_exit1>

Writes <run>/figures/: v3_m0_code.png (place fields, key similarity, key Jacobian), v3_m0_sparse.png (sparse storage:
reads between landmarks, capacity, noise, the gradient between landmarks), v3_m0_dense.png (the dense stress test),
v3_m0_step.png (jumps, overwrites, Turing machines, gradients through step()), v3_m0_routes.png (headings and route
following), v3_m0_verdicts.png (pass / fail of every criterion) and, with --exit1, v3_m0_exit1.png. Values are means
over seeds unless a panel says otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Colours: one fixed categorical slot per code (never by rank), a one-hue ramp for magnitudes, status colours with a
# text label for pass / fail. Text is always in the ink colours, never in a series colour.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
GOOD, BAD, NEUTRAL = "#0ca30c", "#d03b3b", "#b9b8b2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2.0, "lines.markersize": 6.5, "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 1.2,
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 150,
})


class Run:
    def __init__(self, run_dir: Path):
        raw = json.loads((run_dir / "results.json").read_text())
        self.dir = run_dir
        self.codes = [c["name"] for c in raw["codes"]]
        self.meta = {c["name"]: c for c in raw["codes"]}
        self.prm = raw["params"]
        self.res = raw["results"]
        self.verdicts = raw["verdicts"]
        self.seeds = [str(s) for s in raw["seeds"]]
        self.arrays = np.load(run_dir / "arrays.npz")
        self.color = {n: SLOTS[i % len(SLOTS)] for i, n in enumerate(self.codes)}
        self.marker = {n: MARKERS[i % len(MARKERS)] for i, n in enumerate(self.codes)}

    def has(self, code: str, check: str) -> bool:
        return all(check in self.res[code][s] for s in self.seeds)

    def get(self, code: str, check: str, fn) -> np.ndarray:
        """fn(result of one seed) for every seed, stacked: (n_seeds, ...)."""
        return np.array([fn(self.res[code][s][check]) for s in self.seeds], dtype=float)

    def arr(self, code: str, seed: str, *path: str) -> np.ndarray:
        return self.arrays["|".join([code, seed, *path])]

    def slot_codes(self):
        return [c for c in self.codes if self.meta[c]["model"]["memory"] == "slots"]


def threshold(ax, y, label, side="right", below=False):
    """A criterion line with its label at one end, above or below the line."""
    ax.axhline(y, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    x, ha, dx = (1.0, "right", -2) if side == "right" else (0.0, "left", 3)
    ax.annotate(label, (x, y), xycoords=("axes fraction", "data"), xytext=(dx, -3 if below else 3),
                textcoords="offset points", ha=ha, va="top" if below else "bottom", fontsize=7.5, color=INK2)


def tick(code: str, layout: str | None = None) -> str:
    """Axis label of a code (and layout) on at most three short lines."""
    base = code.replace(" dense switch", "\ndense switch")
    return base if layout is None else f"{base}\n{layout}"


def bar_groups(ax, labels, series: dict, colors: dict, value_fmt="{:.2f}", width=0.8, label_below=None):
    """Grouped thin bars; series: name -> values (len(labels), nan = absent). Values are written at the tip of the
    bars below `label_below` only (None: every bar): the bars that miss a criterion, not every bar."""
    n = len(series)
    w = min(width / max(n, 1), 0.22)
    for i, (name, vals) in enumerate(series.items()):
        x = np.arange(len(labels)) + (i - (n - 1) / 2) * (w + 0.03)
        vals = np.asarray(vals, dtype=float)
        ok = ~np.isnan(vals)
        ax.bar(x[ok], vals[ok], w, color=colors[name], label=name, zorder=2)
        for xi, v in zip(x[ok], vals[ok]):
            if label_below is None or v < label_below:
                ax.annotate(value_fmt.format(v), (xi, v), xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.grid(axis="x", visible=False)


# --- figure 1: the code ---------------------------------------------------------

def fig_code(run: Run, out: Path):
    lattice = [c for c in run.codes if run.meta[c]["model"]["ca3_code"] == "lattice"
               and "dense" not in c][:2] or run.codes[:2]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    s0 = run.seeds[0]
    for col, code in enumerate(lattice):
        ax = axes[0, col]
        maps = run.arr(code, s0, "fields", "ratemaps")
        im = ax.imshow(maps[..., 0].T, origin="lower", cmap=BLUES, vmin=0, vmax=float(maps.max()))
        ax.set_title(f"A{col + 1}  One CA3 cell over the square: {code}")
        ax.set_xlabel("x (cells)")
        ax.set_ylabel("y (cells)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="activity h")
    # B: which cells fire at one position
    ax = axes[0, 2]
    for code in lattice:
        key = "|".join([code, s0, "fields", "centres"])
        if key not in run.arrays:
            continue
        cen, pop = run.arrays[key], run.arr(code, s0, "fields", "population_at_centre")
        on = pop > 0
        ax.scatter(cen[on, 0], cen[on, 1], s=30 + 900 * pop[on], color=run.color[code], alpha=0.55,
                   edgecolor=SURFACE, linewidth=1.2, label=f"{code}: {int(on.sum())} cells fire", zorder=3)
    ax.plot([30], [30], marker="x", color=INK, ms=9, mew=2, ls="none", label="the position (30, 30)", zorder=4)
    ax.set_xlim(23, 37)
    ax.set_ylim(23, 37)
    ax.set_aspect("equal")
    ax.set_title("B  Cells firing at one position\n(dot = field centre, size = activity)")
    ax.set_xlabel("x (cells)")
    ax.set_ylabel("y (cells)")
    ax.legend(loc="upper right")
    # C: key cosine against distance
    ax = axes[1, 0]
    done = set()
    for code in run.codes:
        m = run.meta[code]["model"]
        sig = (m["ca3_code"], tuple(m["phasor_periods"]), m["ca3_margin"] if m["ca3_code"] == "lattice" else 0)
        if sig in done:                       # codes that share the CA3 code have the same curve
            continue
        done.add(sig)
        x = np.array(run.res[code][s0]["keys"]["ring_centres"])
        mean = run.get(code, "keys", lambda r: r["ring_mean"]).mean(0)
        mx = run.get(code, "keys", lambda r: r["ring_max"]).max(0)
        ax.plot(x, mean, color=run.color[code], marker=run.marker[code], label=f"{code}: mean")
        ax.plot(x, mx, color=run.color[code], lw=1.0, ls=(0, (2, 2)), label=f"{code}: largest pair")
    ax.set_xlim(0.5, 20)
    ax.set_title("C  Cosine of two keys h / |h|\nagainst their distance (check 1'')")
    ax.set_xlabel("distance between the two positions (cells)")
    ax.set_ylabel("cosine")
    ax.legend(ncol=2)
    # D: fields per cell and active cells per position
    ax = axes[1, 1]
    names = [c for c in run.codes if run.has(c, "fields")]
    act = {c: run.get(c, "fields", lambda r: r["active_mean"]).mean() for c in names}
    lo = {c: run.get(c, "fields", lambda r: r["active_min"]).min() for c in names}
    hi = {c: run.get(c, "fields", lambda r: r["active_max"]).max() for c in names}
    for i, c in enumerate(names):
        ax.bar(i, act[c], 0.22, color=run.color[c], zorder=2)
        ax.errorbar(i, act[c], yerr=[[act[c] - lo[c]], [hi[c] - act[c]]], color=INK2, lw=1.2, capsize=3, zorder=3)
        fpc = run.get(c, "fields", lambda r: r["fields_per_cell"]).mean()
        ax.annotate(f"{act[c]:.1f}\n({lo[c]:.0f} - {hi[c]:.0f})\n{fpc:.2f} fields\nper cell", (i, hi[c]),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(names)), [tick(c) for c in names])
    ax.set_ylim(0, max(hi.values()) * 1.4)
    ax.grid(axis="x", visible=False)
    ax.set_title("D  Active CA3 cells per position (check 12)\n(bar: mean; whisker and brackets: min - max)")
    ax.set_ylabel("cells above 5% of the strongest")
    # E: key Jacobian
    ax = axes[1, 2]
    names = [c for c in run.codes if run.has(c, "jacobian")]
    smin = [run.get(c, "jacobian", lambda r: r["sv_min"]).min() for c in names]
    smed = [run.get(c, "jacobian", lambda r: r["sv_median"]).mean() for c in names]
    x = np.arange(len(names))
    ax.bar(x - 0.13, smin, 0.22, color=[run.color[c] for c in names], zorder=2)
    ax.bar(x + 0.13, smed, 0.22, color=[run.color[c] for c in names], alpha=0.45, zorder=2)
    for xi, a, b in zip(x, smin, smed):
        ax.annotate(f"min\n{a:.2f}", (xi - 0.13, a), xytext=(0, 2), textcoords="offset points", ha="center",
                    va="bottom", fontsize=7, color=INK2)
        ax.annotate(f"median\n{b:.2f}", (xi + 0.13, b), xytext=(0, 2), textcoords="offset points", ha="center",
                    va="bottom", fontsize=7, color=INK2)
    ax.axhline(run.prm["tol_jacobian"], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=3)
    ax.set_xticks(x, [tick(c) for c in names])
    ax.set_ylim(0, max(smed) * 1.3)
    ax.grid(axis="x", visible=False)
    ax.set_title("E  How much the key moves per cell of distance\n"
                 f"(check 13; dashed: criterion, min >= {run.prm['tol_jacobian']:g})")
    ax.set_ylabel("smallest singular value of d key / d position")
    fig.suptitle("v3-M0: the CA3 code (construction, not a finding: lattice, threshold and grid periods set it)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "v3_m0_code.png")
    plt.close(fig)


# --- figure 2: sparse storage ----------------------------------------------------

def fig_sparse(run: Run, out: Path):
    prm = run.prm
    slot = [c for c in run.slot_codes() if run.has(c, "sparse")]
    main = slot[0]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.6))
    gap = prm["site_gap"]
    # A, B: what is read between two landmarks
    for ax, code, tag in ((axes[0, 0], main, "A"), (axes[0, 1], slot[1] if len(slot) > 1 else main, "B")):
        prof = [run.res[code][s]["sparse"]["profile"]["fine"] for s in run.seeds]
        x = np.array(prof[0]["x"])
        for key, color, label, ls in (("behind", SLOTS[0], "landmark at 0", "-"), ("next", SLOTS[1], f"landmark at {gap}", "-"),
                                      ("a0", INK2, "a_0: nothing stored here", (0, (2, 2)))):
            ax.plot(x, np.mean([p[key] for p in prof], axis=0), color=color, ls=ls, label=label)
        ax.axhline(0.5, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        m = run.meta[code]["model"]
        ax.set_title(f"{tag}  Read between two landmarks: {code}\n"
                     f"(beta_h {m['slot_beta_h']:g}, tau_h {m['slot_tau_h']:g}; READ says BLANK when a_0 > 0.5)")
        ax.set_xlabel("position along the line through two landmarks (cells)")
        ax.set_ylabel("weight in the query by position")
        ax.set_xticks(np.arange(-gap // 2, gap + gap // 2 + 1, 2))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    # C: the four directions
    ax = axes[0, 2]
    ks = np.arange(gap // 2 + 1)
    for i, d in enumerate(("+x", "-x", "+y", "-y")):
        w = run.get(main, "sparse", lambda r, d=d: [row["weight_min"] for row in r["profile"]["by_direction"][d]["rows"]])
        if d.endswith("x"):
            ax.plot(ks, w.mean(0), color=SLOTS[i], marker=MARKERS[i], label=f"read towards {d}")
        else:                                 # the y directions fall on the x ones: open markers on top, no line
            ax.plot(ks, w.mean(0), color=SLOTS[i], marker=MARKERS[i], ls="none", ms=11, mfc="none", mec=SLOTS[i],
                    mew=1.6, label=f"read towards {d}")
    w3 = {d: run.get(main, "sparse", lambda r, d=d: r["profile"]["by_direction"][d]["rows"][3]["weight_min"]).mean()
          for d in ("+x", "-x")}
    ax.annotate(f"3 cells away:\n{w3['+x']:.2f} towards +x, +y\n{w3['-x']:.2f} towards -x, -y", (3, w3["+x"]),
                xytext=(18, 26), textcoords="offset points", fontsize=8, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    threshold(ax, 0.5, "readable above 0.5", side="left")
    ax.set_title(f"C  A landmark read k cells away: {main}\n(by direction; min over landmarks; check 1'')")
    ax.set_xlabel("k: cells from the landmark")
    ax.set_ylabel("weight of the landmark's own cell")
    ax.set_xticks(ks)
    ax.legend(loc="lower left")
    # D: hit and blank against the number of stored items
    ax = axes[1, 0]
    Ms = prm["sparse_counts"]
    for code in slot:
        hit = run.get(code, "sparse", lambda r: [row["hit_min"] for row in r["rows"]]).min(0)
        blank = run.get(code, "sparse", lambda r: [row.get("blank_min", np.nan) for row in r["rows"]]).min(0)
        ax.plot(Ms, hit, color=run.color[code], marker=run.marker[code], label=f"{code}: stored site, own weight")
        ax.plot(Ms, blank, color=run.color[code], marker=run.marker[code], ls=(0, (2, 2)), mfc=SURFACE,
                mec=run.color[code], label=f"{code}: empty site, a_0")
    threshold(ax, prm["tol_hit_sparse"], f"criterion: stored >= {prm['tol_hit_sparse']:g}", below=True)
    threshold(ax, prm["tol_blank_sparse"], f"criterion: empty >= {prm['tol_blank_sparse']:g}")
    ax.set_ylim(0.94, 1.004)
    ax.set_xticks(Ms)
    ax.set_title(f"D  Sites every {gap} cells: the worst stored\nand the worst empty site (check 1'')")
    ax.set_xlabel(f"items stored (of {prm['n_sites'] ** 2} sites; {prm['sparse_empty']} held empty)")
    ax.set_ylabel("weight (min over sites and seeds)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5)
    # E: noise
    ax = axes[1, 1]
    labels = ["none"] + [f"jitter\n{j:g}" for j in prm["noise_jitter"]] + [f"phase\n{p:g}" for p in prm["noise_phase"]]
    noisy = [c for c in slot if run.has(c, "noise")]
    bar_groups(ax, labels, {c: run.get(c, "noise", lambda r: [row["hit"] for row in r["rows"]]).mean(0) for c in noisy},
               run.color, label_below=prm["tol_noise"])
    ax.axhline(prm["tol_noise"], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=3)
    ax.set_ylim(0, 1.22)
    ax.set_title("E  Stored sites read right under noise (check 14)\n"
                 f"(noise at write and at read; dashed: criterion {prm['tol_noise']:g})")
    ax.set_ylabel("fraction of stored sites read as themselves")
    ax.set_xlabel("position jitter (cells) or phase noise on every grid wave (rad)")
    ax.legend(ncol=len(noisy), loc="upper right")
    # F: the gradient between landmarks
    ax = axes[1, 2]
    offs = np.arange(1, gap)
    for code in [c for c in slot if run.has(c, "slope")][:1]:
        lo = run.get(code, "slope", lambda r: [row["ratio_min"] for row in r["rows"]]).min(0)[1:]
        hi = run.get(code, "slope", lambda r: [row["ratio_max"] for row in r["rows"]]).max(0)[1:]
        med = run.get(code, "slope", lambda r: [row["ratio_median"] for row in r["rows"]]).mean(0)[1:]
        cos = run.get(code, "slope", lambda r: [row["cos_min"] for row in r["rows"]]).min(0)[1:]
        ax.errorbar(offs, med, yerr=[med - lo, hi - med], color=run.color[code], marker=run.marker[code], capsize=3,
                    label=f"{code}: predicted / true size")
        for o, m_, c_ in zip(offs, med, cos):
            ax.annotate(f"{m_:.2g}\ncos {c_:.2f}", (o, m_), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=7, color=INK2)
    ax.set_yscale("log")
    lo_t, hi_t = prm["tol_slope_ratio"]
    ax.axhspan(lo_t, hi_t, color=GOOD, alpha=0.07, zorder=0)
    ax.annotate(f"criterion: ratio between {lo_t:g} and {hi_t:g} (shaded)", (0.02, hi_t),
                xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_ylim(0.02, 60)
    ax.set_xticks(offs)
    ax.set_title("F  Does the gradient predict a real one-cell move?\n(check 19; numbers: ratio and the worst "
                 "cosine)")
    ax.set_xlabel("cells past a landmark, on the way to the next")
    ax.set_ylabel("predicted change / true change")
    ax.legend(loc="lower right")
    fig.suptitle("v3-M0: sparse storage (items only on landmark sites, 8 cells apart)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.0)
    fig.savefig(out / "v3_m0_sparse.png")
    plt.close(fig)


# --- figure 3: the dense stress test --------------------------------------------

def fig_dense(run: Run, out: Path):
    prm = run.prm
    dense = [c for c in run.slot_codes() if run.has(c, "dense")]
    if not dense:
        return
    main = dense[0]
    pats = [p for p in run.res[main][run.seeds[0]]["dense"]["patterns"] if p != "full"]
    fig = plt.figure(figsize=(13.5, 8.0))
    gs = fig.add_gridspec(2, len(pats), height_ratios=[1, 1.15])
    for i, p in enumerate(pats):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(run.arr(main, run.seeds[0], "dense", "maps", p).T, origin="lower", cmap=BLUES, vmin=0, vmax=1)
        ax.set_title(f"A{i + 1}  {p}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    cax = fig.add_axes([0.93, 0.58, 0.012, 0.3])
    fig.colorbar(im, cax=cax, label="a_0 (1 = nothing stored here)")
    fig.text(0.01, 0.955, f"A  {main}: a_0 on every cell of a {prm['room_side']} x {prm['room_side']} room after "
             "writing a pattern of cells (dark = reads blank, light = reads a stored item)", fontsize=9.5,
             fontweight="bold")
    ax = fig.add_subplot(gs[1, :len(pats) // 2 + 1])
    all_pats = pats + ["full"]
    hit = {c: [run.get(c, "dense", lambda r, p=p: r["patterns"][p]["hit_min"]).min() for p in all_pats] for c in dense}
    bar_groups(ax, all_pats, hit, run.color, label_below=prm["tol_hit_dense"])
    ax.axhline(prm["tol_hit_dense"], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=3)
    ax.set_ylim(0, 1.2)
    ax.set_title("B  Written cells: weight of the cell's own CA1 cell (check 1''')\n"
                 f"(worst cell, worst seed; dashed: criterion {prm['tol_hit_dense']:g})")
    ax.set_ylabel("weight")
    ax.legend(ncol=len(dense), loc="upper right")
    ax = fig.add_subplot(gs[1, len(pats) // 2 + 1:])
    blank = {c: [min(run.get(c, "dense", lambda r, p=p, k=k: r["patterns"][p]["blank"][k]["min"]).min()
                     for k in run.res[c][run.seeds[0]]["dense"]["patterns"][p]["blank"]) for p in pats] for c in dense}
    bar_groups(ax, pats, blank, run.color, label_below=prm["tol_blank_dense"])
    ax.axhline(prm["tol_blank_dense"], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=3)
    ax.set_ylim(0, 1.2)
    ax.set_title("C  Blank cells next to written ones: a_0\n"
                 f"(worst cell, worst seed; dashed: criterion {prm['tol_blank_dense']:g})")
    ax.set_ylabel("a_0")
    ax.legend(ncol=len(dense), loc="upper right")
    fig.suptitle("v3-M0: the dense stress test (every cell a landmark; no-training only)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.05, right=0.91, top=0.9, bottom=0.07, hspace=0.3, wspace=0.25)
    fig.savefig(out / "v3_m0_dense.png")
    plt.close(fig)


# --- figure 4: through step() ----------------------------------------------------

def _layout_cases(run: Run, check: str):
    """(label, code, key) of every code x layout that ran a by-layout check."""
    out = []
    for c in run.codes:
        for layout in run.meta[c]["layouts"]:
            if run.has(c, f"{check}/{layout}"):
                out.append((tick(c, layout if len(run.meta[c]["layouts"]) > 1 else None), c, f"{check}/{layout}"))
    return out


def fig_step(run: Run, out: Path):
    prm = run.prm
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.4))
    # A: distance of the jump from the code manifold
    ax = axes[0, 0]
    cases = _layout_cases(run, "jumps")
    vals = [max(run.get(c, k, lambda r: max(row["off_manifold_max"] for row in r["rows"])).max(), 1e-16)
            for _, c, k in cases]
    ax.bar(range(len(cases)), vals, 0.3, color=[run.color[c] for _, c, _ in cases], zorder=2)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.0e}", (i, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(1e-13, 30)
    threshold(ax, prm["tol_manifold"], f"criterion < {prm['tol_manifold']:g}", side="left")
    ax.set_xticks(range(len(cases)), [lab for lab, _, _ in cases], fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set_title("A  Jump: distance of the landing state from\nthe code manifold (worst jump) (check 4)")
    ax.set_ylabel("|g - nearest code|")
    # B: mismatch at the jump target, wrong jumps
    ax = axes[0, 1]
    vals = [run.get(c, k, lambda r: max(row["n_target_max"] for row in r["rows"])).max() for _, c, k in cases]
    wrong = [int(run.get(c, k, lambda r: sum(row["n_wrong"] for row in r["rows"])).sum()) for _, c, k in cases]
    moved = [int(run.get(c, k, lambda r: sum(row["unbound_moved"] for row in r["rows"])).sum()) for _, c, k in cases]
    ax.bar(range(len(cases)), vals, 0.3, color=[run.color[c] for _, c, _ in cases], zorder=2)
    for i, (v, w, m) in enumerate(zip(vals, wrong, moved)):
        extra = "".join(f"\n{k} {what}" for k, what in ((w, "wrong"), (m, "strays")) if k)
        ax.annotate(f"{v:.2g}{extra}", (i, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7,
                    color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 300)
    threshold(ax, prm["tol_n_target"], f"criterion < {prm['tol_n_target']:g}", side="left")
    ax.set_xticks(range(len(cases)), [lab for lab, _, _ in cases], fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set_title("B  Jump: mismatch n at the target (worst jump)\n(wrong = lands elsewhere; strays = unbound "
                 "cues that moved it)")
    ax.set_ylabel("n (slot units)")
    # C: overwrites
    ax = axes[0, 2]
    cases = _layout_cases(run, "overwrite")
    frac = [run.get(c, k, lambda r: r["read_back_right"] / r["random_rewrites"]).mean() for _, c, k in cases]
    ax.bar(range(len(cases)), frac, 0.3, color=[run.color[c] for _, c, _ in cases], zorder=2)
    for i, v in enumerate(frac):
        if v < 1:
            ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7,
                        color=INK2)
    threshold(ax, 1.0, "criterion: all read back")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(range(len(cases)), [lab for lab, _, _ in cases], fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"C  {prm['ow_random']} random rewrites: latest content read back\n(check 5; v2.0's RLS cannot "
                 "overwrite)")
    ax.set_ylabel("fraction read back right")
    # D: Turing machines
    ax = axes[1, 0]
    cases = _layout_cases(run, "turing")
    labels = [f"{2 ** prm['tm_bits'] - 1}\nincrements"] + [f"palindromes\nL = {L}" for L in prm["tm_lengths"]]
    series = {}
    colors = {}
    for lab, c, k in cases:
        name = lab.replace("\n", ", ")
        series[name] = np.concatenate([[run.get(c, k, lambda r: r["counter"]["right"] / r["counter"]["increments"]).min()],
                                       run.get(c, k, lambda r: [p["acc"] for p in r["palindromes"]]).min(0)])
        colors[name] = run.color[c]
    n = len(series)
    for i, (name, v) in enumerate(series.items()):
        xs = np.arange(len(labels)) + (i - (n - 1) / 2) * 0.09
        ax.plot(xs, v, color=colors[name], marker=MARKERS[i % 8], ls="none", label=name)
        for xi, vi in zip(xs, v):
            if vi < 1:
                ax.annotate(f"{name}: {vi:.2f}", (xi, vi), xytext=(-6, -4), textcoords="offset points", ha="right",
                            va="top", fontsize=7, color=INK2)
    threshold(ax, 1.0, "criterion: all right", side="left")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(range(len(labels)), labels, fontsize=7.5)
    ax.set_title("D  Two Turing machines with PFC's write,\nthe memory as the tape (worst seed) (check 6)")
    ax.set_ylabel("fraction right")
    ax.legend(ncol=2, loc="lower left", fontsize=7)
    # E: gradients on the commands, hard forward
    ax = axes[1, 1]
    for lab, c, k in _layout_cases(run, "gradients"):
        if not k.endswith("sites"):
            continue
        g = run.get(c, k, lambda r: r["hard_cmd_norm"])
        ax.plot(range(g.shape[1]), np.maximum(g.mean(0), 1e-20), color=run.color[c], marker=run.marker[c], label=c)
    ax.set_yscale("log")
    ax.set_title("E  Sites: answer gradient on each command (check 7)\n(hard forward; step 0 jumps, then six "
                 "moves +x)")
    ax.set_xlabel("query step")
    ax.set_ylabel("|d loss / d command logits|")
    ax.legend(ncol=2)
    # F: FD check
    ax = axes[1, 2]
    cases = _layout_cases(run, "gradients")
    raw = [run.get(c, k, lambda r: max(r["fd"]["cmd"]["rel_err"], r["fd"]["cue"]["rel_err"])).max() for _, c, k in cases]
    vals = [min(max(v, 2e-12), 1.0) for v in raw]
    ax.bar(range(len(cases)), vals, 0.3, color=[run.color[c] for _, c, _ in cases], zorder=2)
    for i, (v, r) in enumerate(zip(vals, raw)):
        ax.annotate("0" if r == 0 else f"{r:.0e}", (i, v), xytext=(0, 2), textcoords="offset points", ha="center",
                    fontsize=7, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(1e-12, 30)
    threshold(ax, prm["tol_fd"], f"criterion < {prm['tol_fd']:g}", side="left")
    ax.set_xticks(range(len(cases)), [lab for lab, _, _ in cases], fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set_title("F  Autograd against finite differences, relaxed\nforward (error relative to the largest "
                 "gradient)")
    ax.set_ylabel("relative error")
    fig.suptitle("v3-M0: checks through the complete step()", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.0)
    fig.savefig(out / "v3_m0_step.png")
    plt.close(fig)


# --- figure 5: headings and routes ------------------------------------------------

def fig_routes(run: Run, out: Path):
    from hpcpfc_lab.model.v3_m0_step_check import random_route

    prm = run.prm
    code = next((c for c in run.codes if run.has(c, "routes")), None)
    if code is None:
        return
    Ls, noises = prm["route_lengths"], prm["route_noise"]
    fig = plt.figure(figsize=(15.5, 5.2))
    gs = fig.add_gridspec(1, len(Ls) + 1, width_ratios=[1.25] + [1] * len(Ls))
    # A: the first route of check 17, seed 0
    ax = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng([int(run.seeds[0]), 17])
    route = prm["site_origin"] + prm["site_gap"] * random_route(rng, prm["heading_len"], prm["n_sites"])
    t = prm["site_origin"] + prm["site_gap"] * np.arange(prm["n_sites"])
    gx, gy = np.meshgrid(t, t, indexing="ij")
    ax.plot(gx.ravel(), gy.ravel(), ls="none", marker="o", ms=4, color=NEUTRAL, mew=0, label="landmark sites")
    ax.plot(route[:, 0], route[:, 1], color=SLOTS[0], lw=2, zorder=3)
    ax.plot(route[:, 0], route[:, 1], ls="none", marker="o", color=SLOTS[0], zorder=4, label="landmarks of the route")
    for a, b in zip(route[:-1], route[1:]):
        d = (b - a) / prm["site_gap"]
        ax.annotate("", a + 3.2 * d, a + 0.9 * d, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.1}, zorder=5)
    ax.annotate("first", route[0], xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.annotate("last", route[-1], xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlim(-1, 61)
    ax.set_ylim(-1, 61)
    ax.set_aspect("equal")
    ax.set_title(f"A  One route, {prm['heading_len']} landmarks\n(arrows: stored departure headings)")
    ax.set_xlabel("x (cells)")
    ax.set_ylabel("y (cells)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    modes = (("snap_forward", "align by a jump, forward"), ("snap_backward", "align by a jump, backward"),
             ("no_snap_forward", "no alignment, forward"), ("no_snap_backward", "no alignment, backward"))
    rows = [run.res[code][s]["routes"]["rows"] for s in run.seeds]
    for j, L in enumerate(Ls):
        ax = fig.add_subplot(gs[0, j + 1])
        for i, (key, label) in enumerate(modes):
            v = np.array([[r[key] for r in rs if r["L"] == L] for rs in rows])       # (seeds, noises)
            ax.plot(range(len(noises)), v.mean(0), color=SLOTS[i], marker=MARKERS[i], label=label)
            if key.startswith("snap"):
                ax.annotate(f"{'fwd' if i == 0 else 'back'} {v.min(0)[-1]:.3f}", (len(noises) - 1, v.mean(0)[-1]),
                            xytext=(-2, 6 + 10 * (1 - i)), textcoords="offset points", ha="right", fontsize=7,
                            color=INK2)
        threshold(ax, prm["tol_route_noise"], f"criterion: >= {prm['tol_route_noise']:g} when aligned", side="left",
                  below=True)
        ax.set_ylim(0, 1.12)
        ax.set_xticks(range(len(noises)), [f"{n:g}" for n in noises])
        ax.set_title(f"B{j + 1}  {L} landmarks")
        ax.set_xlabel("position noise per step (cells)")
        if j == 0:
            ax.set_ylabel("routes recalled in full and in order")
            ax.legend(loc="lower left", fontsize=7.5)
    fig.suptitle(f"v3-M0: headings on landmarks and route following through step() ({code}; checks 17, 18; "
                 f"{prm['route_n']} routes per point and seed; numbers: aligned, worst seed at the largest noise)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    fig.savefig(out / "v3_m0_routes.png")
    plt.close(fig)


# --- figure 6: pass / fail --------------------------------------------------------

def fig_verdicts(run: Run, out: Path):
    keys = []
    for c in run.codes:
        for s in run.seeds:
            keys += [k for k in run.verdicts[c][s] if k not in keys]
    order = {k: i for i, k in enumerate(keys)}

    def check_no(k: str):                     # "1''_..." -> (1, 2), "12_..." -> (12, 0): the specs' numbering
        head = k.split("_")[0]
        return int(head.rstrip("'")), head.count("'"), k.endswith("dense"), order[k]

    keys.sort(key=check_no)
    n_seeds = len(run.seeds)
    fig, ax = plt.subplots(figsize=(3.6 + 1.5 * len(run.codes), 0.27 * len(keys) + 1.6))
    ax.set_xlim(-0.5, len(run.codes) - 0.5)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    for i, k in enumerate(keys):
        for j, c in enumerate(run.codes):
            got = [run.verdicts[c][s].get(k) for s in run.seeds]
            if all(g is None for g in got):
                continue
            n_ok = sum(bool(g) for g in got)
            ok = n_ok == n_seeds
            judged = run.meta[c]["judged"]
            color = (GOOD if ok else BAD) if judged else NEUTRAL
            ax.add_patch(plt.Rectangle((j - 0.46, i - 0.4), 0.92, 0.8, color=color, alpha=0.22 if judged else 0.3, lw=0))
            text = ("pass" if ok else "FAIL") + f" {n_ok}/{n_seeds}"
            ax.text(j, i, text if judged else f"({text})", ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if (judged and not ok) else "normal", color=INK)
    ax.set_yticks(range(len(keys)), keys, fontsize=7.5)
    ax.set_xticks(range(len(run.codes)), [f"{c}\n{'judged' if run.meta[c]['judged'] else 'control'}" for c in run.codes])
    ax.xaxis.tick_top()
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"v3-M0: pass / fail of every criterion ({n_seeds} seeds; controls in brackets, not judged)", pad=34)
    fig.tight_layout()
    fig.savefig(out / "v3_m0_verdicts.png")
    plt.close(fig)


# --- figure 7: exit 1 --------------------------------------------------------------

def fig_exit1(exit_dir: Path, out: Path, run: Run | None = None):
    """run: the main run, so that each code keeps the colour and marker it has in the other figures."""
    raw = json.loads((exit_dir / "results.json").read_text())
    prm, results = raw["exit1"], raw["results"]
    stages = (("whole", "P_r and reader trained\non the whole square"),
              ("reader", "that P_r frozen, a new reader\ntrained in the training region"),
              ("region_only", "P_r and reader trained\nin the training region only"))
    codes = list(results)
    color = {c: (run.color[c] if run and c in run.color else SLOTS[i]) for i, c in enumerate(codes)}
    marker = {c: (run.marker[c] if run and c in run.marker else MARKERS[i]) for i, c in enumerate(codes)}
    fig, axes = plt.subplots(1, len(stages), figsize=(4.4 * len(stages), 4.3), sharey=True)
    chance = 1 / (2 * prm["disp_max"] + 1) ** 2
    for ax, (stage, title) in zip(axes, stages):
        for i, code in enumerate(codes):
            v = results[code]["summary"][stage]
            jitter = np.linspace(-0.12, 0.12, len(v["test"])) if len(v["test"]) > 1 else np.zeros(1)
            ax.plot(i + jitter, v["test"], ls="none", marker=marker[code], color=color[code],
                    label=code if stage == "whole" else None)
            ax.plot([i - 0.2, i + 0.2], [np.median(v["test"])] * 2, color=INK, lw=1.4, zorder=4)
            ax.annotate(f"median {np.median(v['test']):.2f}\nmin {min(v['test']):.2f}", (i, 1.02), ha="center",
                        va="bottom", fontsize=7.5, color=INK2)
        ax.axhline(chance, color=INK2, lw=0.9, ls=(0, (4, 3)))
        ax.set_xticks(range(len(codes)), codes)
        ax.set_xlim(-0.6, len(codes) - 0.4)
        ax.set_ylim(-0.03, 1.2)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("displacement accuracy in the TEST region")
    axes[0].annotate(f"chance {chance:.3f}", (0.99, chance), xycoords=("axes fraction", "data"), xytext=(0, 3),
                     textcoords="offset points", ha="right", fontsize=7.5, color=INK2)
    axes[0].legend(loc="center left")
    fig.suptitle(f"v3-M0 check 15 (report only): exit 1, one dot per P_r seed ({len(prm['p_seeds'])} seeds; bar = "
                 "median)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "v3_m0_exit1.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory of scripts.v3_m0_check")
    ap.add_argument("--exit1", default=None, help="run directory of scripts.v3_m0_exit1")
    args = ap.parse_args()
    run_dir = Path(args.run).expanduser()
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    run = Run(run_dir)
    for fn in (fig_code, fig_sparse, fig_dense, fig_step, fig_routes, fig_verdicts):
        fn(run, out)
    if args.exit1:
        fig_exit1(Path(args.exit1).expanduser(), out, run)
    print(f"figures in {out}: {sorted(p.name for p in out.glob('*.png'))}")


if __name__ == "__main__":
    main()
