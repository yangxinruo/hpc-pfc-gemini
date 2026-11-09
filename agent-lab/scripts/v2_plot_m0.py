"""Figures for scripts/v2_m0_check.py runs (reads results.json and arrays.npz only; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v2_plot_m0 --run-dir <run dir>

Writes into <run dir>/figures/ (or --out); every figure puts all codes side by side (v1.2 one-hot and the phasors):
    v2m0_path.png         check 1: |g - encode(true position)| along 1000-step walks, and loop return errors
    v2m0_fields.png       check 2: ratemaps (seed 0), fields per cell, PV cosine vs distance
    v2m0_memory.png       check 3: recall vs bindings (RLS, Hebbian), jumps vs bindings
    v2m0_blank_maps.png   check 4: nu over the room for the four write patterns (seed 0, exact addresses)
    v2m0_blank.png        check 4: separation margins vs address offset, and AUC vs velocity noise
    v2m0_jumps.png        check 5: jump accuracy, CA1 mismatch at the target vs unbound cues, position error,
                          scaffold self-consistency vs CA3 active fraction
    v2m0_grad.png         check 6: hard-forward gradient size on each logit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-4 in fixed order (validated, light mode), text and surface
# tokens, and the blue ramp for sequential maps.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]
LINES = ["-", "--", "-.", ":"]
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp", [SURFACE, "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def style(ax, xlabel, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")


def legend(ax, **kw):
    return ax.legend(**{"frameon": False, "fontsize": 8, "labelcolor": TEXT_2, **kw})


def per_seed(R, code, get):
    """Values of get(result of one seed) for every seed of a code (missing -> nan)."""
    out = []
    for r in R[code].values():
        try:
            out.append(get(r))
        except (KeyError, TypeError):
            out.append(np.nan)
    return np.asarray(out, dtype=float)


def save(fig, out: Path, name: str):
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(out / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out / name}")


# --- check 1 ---------------------------------------------------------------------

def fig_path(R, codes, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    floor = 1e-17
    for i, c in enumerate(codes):
        errs = np.array([r["path"]["real"]["err_by_step"] for r in R[c].values()])
        m = np.maximum(errs.max(0), floor)
        ax.plot(np.arange(1, len(m) + 1), m, color=SERIES[i], ls=LINES[i], lw=2, label=c)
    ax.axhline(1e-10, color=TEXT_2, lw=1, ls=":")
    ax.text(5, 1.4e-10, "criterion 1e-10", color=TEXT_2, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(floor / 3, 1e-8)
    ax.text(5, floor * 1.5, "one-hot: exactly 0 (drawn at 1e-17)", color=TEXT_2, fontsize=8)
    style(ax, "step", "max |g - encode(true pos)| (max over walkers, seeds)", "Random walks, real moves")
    legend(ax, loc="upper left")
    ax = axes[1]
    loops = [lp["loop"] for lp in next(iter(R[codes[0]].values()))["path"]["loops"]]
    w = 0.8 / len(codes)
    for i, c in enumerate(codes):
        v = [max(per_seed(R, c, lambda r, j=j: r["path"]["loops"][j]["return_err"]).max(), floor) for j in range(len(loops))]
        ax.bar(np.arange(len(loops)) + (i - (len(codes) - 1) / 2) * w, v, w * 0.9, color=SERIES[i], label=c)
    ax.set_yscale("log")
    ax.set_ylim(floor / 3, 1e-8)
    ax.set_xticks(np.arange(len(loops)), loops, fontsize=8)
    style(ax, "", "|g_end - g_start|", "Closed loops: return error")
    save(fig, out, "v2m0_path.png")


# --- check 2 ---------------------------------------------------------------------

def fig_fields(R, codes, refs, arrays, seeds, out):
    n_cells = max(arrays[f"{c}|{seeds[0]}|ratemaps"].shape[-1] for c in codes)
    fig = plt.figure(figsize=(13, 2.0 * len(codes) + 3.6))
    gs = fig.add_gridspec(len(codes) + 1, n_cells + 1, height_ratios=[1] * len(codes) + [1.6],
                          width_ratios=[0.25] + [1] * n_cells, hspace=0.35, wspace=0.08)
    for i, c in enumerate(codes):
        maps = arrays[f"{c}|{seeds[0]}|ratemaps"]
        lo = R[c][str(seeds[0])]["fields"]["room_lower"]
        ax = fig.add_subplot(gs[i, 0])
        ax.axis("off")
        ax.text(0.9, 0.5, c.replace(", ", ",\n").replace(" (diag", "\n(diag"), color=SERIES[i], fontsize=8,
                ha="right", va="center", rotation=90, fontweight="bold")
        for j in range(maps.shape[-1]):
            ax = fig.add_subplot(gs[i, j + 1])
            ax.imshow(maps[..., j].T, origin="lower", cmap=BLUE_RAMP, interpolation="nearest")
            ax.add_patch(plt.Rectangle((lo[0] - 0.5, lo[1] - 0.5), 15, 15, fill=False, ec=SERIES[1 if i == 0 else 0],
                                       lw=0.8, ls="--"))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
            if i == 0 and j == 0:
                ax.set_title("ratemaps over the 60 x 60 square (seed 0); dashed: the 15 x 15 room", loc="left",
                             fontsize=9, color=TEXT)
    bottom = gs[len(codes), :].subgridspec(1, 3, wspace=0.35)
    ax = fig.add_subplot(bottom[0])
    ds = sorted(int(d) for d in next(iter(R[codes[0]].values()))["fields"]["pv_x"])
    for i, c in enumerate(codes):
        v = np.array([per_seed(R, c, lambda r, d=d: r["fields"]["pv_x"][str(d)]) for d in ds])
        ax.errorbar(ds, v.mean(1), yerr=v.std(1), color=SERIES[i], marker=MARKERS[i], ms=6, lw=2, ls=LINES[i],
                    capsize=2, label=c)
        if refs[c]:
            ax.plot([1], [refs[c]["pv_cos_d1"]], marker="x", color=SERIES[i], ms=9, mew=2)
    style(ax, "distance along x (cells)", "PV cosine", "Population-vector similarity (x: 11-08 reference)")
    ax = fig.add_subplot(bottom[1])
    bins = ["0", "1", "2", "3", "4", "5", "6+"]
    for i, c in enumerate(codes):
        h = np.array([r["fields"]["room"]["fields_hist"] for r in R[c].values()], dtype=float)
        h = h / h.sum(1, keepdims=True)
        ax.plot(np.arange(len(bins)), h.mean(0), color=SERIES[i], marker=MARKERS[i], ms=6, lw=2, ls=LINES[i], label=c)
    ax.set_xticks(np.arange(len(bins)), bins)
    style(ax, "fields per cell in the room", "fraction of cells", "Fields per cell (15 x 15 room)")
    legend(ax, loc="upper right")
    ax = fig.add_subplot(bottom[2])
    keys = [("fields_per_active_cell", "fields / active cell", "fields_per_cell"),
            ("single_frac", "single-field frac.", "single_frac"), ("silent_frac", "silent frac.", None)]
    phasors = [c for c in codes if refs[c] or "phasor" in c]
    w = 0.8 / len(phasors)
    for i, c in enumerate(phasors):
        k_i = codes.index(c)
        for j, (k, _, rk) in enumerate(keys):
            v = per_seed(R, c, lambda r, k=k: r["fields"]["room"][k])
            x = j + (i - (len(phasors) - 1) / 2) * w
            ax.bar(x, v.mean(), w * 0.9, color=SERIES[k_i], label=c if j == 0 else None)
            ax.plot([x] * len(v), v, "o", color=TEXT_2, ms=3)
            if rk and refs[c]:
                ax.plot([x - w * 0.45, x + w * 0.45], [refs[c][rk]] * 2, color=TEXT, lw=2)
    ax.set_xticks(np.arange(len(keys)), [k[1] for k in keys], fontsize=8)
    style(ax, "", "", "Phasor codes (bar: mean, dots: seeds,\nblack line: 11-08 reference)")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.07)
    save(fig, out, "v2m0_fields.png")


# --- check 3 ---------------------------------------------------------------------

def fig_memory(R, codes, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for key, ax, title in (("recall", axes[0], "Address -> object (objects with replacement)"),
                           ("jump", axes[1], "Object -> address, jump (distinct objects)")):
        rows = next(iter(R[codes[0]].values()))["memory"][key]
        for i, c in enumerate(codes):
            for rule, ls in (("rls", "-"), ("hebb", "--")):
                idx = [j for j, r in enumerate(rows) if r["rule"] == rule]
                L = [rows[j]["L"] for j in idx]
                v = np.array([per_seed(R, c, lambda r, j=j: r["memory"][key][j]["acc"]) for j in idx])
                ax.plot(L, v.mean(1), color=SERIES[i], ls=ls, marker=MARKERS[i], ms=5, lw=2,
                        label=f"{c}, {'RLS' if rule == 'rls' else 'Hebbian'}")
        if key == "recall":
            ax.axvline(400, color=TEXT_2, lw=1, ls=":")
            ax.text(410, 0.05, "L = N_h", color=TEXT_2, fontsize=8)
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.03)
        style(ax, "bindings L", "accuracy (mean over seeds, 4 rooms each)", title)
    legend(axes[0], loc="lower left", ncol=1, fontsize=7)
    save(fig, out, "v2m0_memory.png")


# --- check 4 ---------------------------------------------------------------------

def fig_blank_maps(R, codes, arrays, seeds, out):
    pats = ["tape", "gap", "block", "half"]
    fig, axes = plt.subplots(len(codes), len(pats), figsize=(10.5, 2.5 * len(codes) + 0.6), squeeze=False)
    norm = LogNorm(1e-4, 1)
    for i, c in enumerate(codes):
        for j, p in enumerate(pats):
            ax = axes[i, j]
            m = arrays[f"{c}|{seeds[0]}|nu_{p}"]
            im = ax.imshow(np.clip(m, 1e-4, 1).T, origin="lower", cmap=BLUE_RAMP.reversed(), norm=norm,
                           interpolation="nearest")
            written = m < 1e-3
            ys, xs = np.nonzero(written.T)
            ax.plot(xs, ys, ".", color=SERIES[1], ms=2.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(p, color=TEXT, fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel(c, color=SERIES[i], fontsize=8, fontweight="bold")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("nu (dark = new address)", color=TEXT_2, fontsize=9)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8)
    fig.suptitle("Address novelty nu over the 15 x 15 room (seed 0, exact addresses, delta 1e-4); "
                 "orange dots: nu < 1e-3 (written)", color=TEXT, fontsize=10, x=0.02, ha="left")
    save(fig, out, "v2m0_blank_maps.png")


def fig_blank(R, codes, out):
    b0 = next(iter(R[codes[0]].values()))["blank"]
    deltas = list(b0["exact"])
    cases = [("tape", "end", "tape end"), ("gap", "gap", "gap in a row"), ("block", "ring", "ring around block"),
             ("half", "other", "unwritten half")]
    fig, axes = plt.subplots(len(deltas), len(cases) + 1, figsize=(17, 3.6 * len(deltas)), squeeze=False)
    offsets = [0.0] + [float(o) for o in b0["offset"][deltas[0]]["tape"]]
    for di, dk in enumerate(deltas):
        for j, (pat, cat, label) in enumerate(cases):
            ax = axes[di, j]
            for i, c in enumerate(codes):
                ratio = []
                for o in offsets:
                    if o == 0:
                        get = lambda r: r["blank"]["exact"][dk][pat][cat]
                    else:
                        get = lambda r, o=o: r["blank"]["offset"][dk][pat][f"{o:g}"][cat]
                    ratio.append(per_seed(R, c, lambda r, get=get: get(r)["blank_min"] / get(r)["written_max"]))
                ratio = np.array(ratio)
                ax.plot(offsets, ratio.min(1), color=SERIES[i], marker=MARKERS[i], ms=6, lw=2, ls=LINES[i], label=c)
            ax.axhline(1, color=TEXT, lw=1.2)
            ax.text(0.5, 1.15, "separable above", color=TEXT_2, fontsize=7, ha="right")
            ax.axvspan(-0.02, 0.1, color=GRID, alpha=0.5, lw=0)
            ax.set_yscale("log")
            style(ax, "read offset r (cells along a unit move)", "min blank nu / max written nu (worst seed)",
                  f"{label}, delta {dk}")
        ax = axes[di, -1]
        qs = list(b0["noise"][dk]["tape"])
        for i, c in enumerate(codes):
            for (pat, cat, label), ls in zip(cases[:2], ("-", "--")):
                v = np.array([per_seed(R, c, lambda r, q=q: r["blank"]["noise"][dk][pat][q][cat]["auc"]) for q in qs])
                ax.plot([float(q) for q in qs], v.mean(1), color=SERIES[i], marker=MARKERS[i], ms=5, lw=2, ls=ls,
                        label=f"{c}, {label}" if di == 0 else None)
        ax.set_xscale("log")
        ax.set_ylim(0.4, 1.02)
        style(ax, "velocity-noise q per step", "AUC blank vs written (mean)",
              f"v1.2 velocity noise, delta {dk}\n(solid: tape end, dashed: gap)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(codes), frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.suptitle("Blank detection: shaded = the criterion's range (exact and r <= 0.1, tape end and gap)",
                 color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "v2m0_blank.png")


# --- check 5 ---------------------------------------------------------------------

def fig_jumps(R, codes, out):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    rooms = next(iter(R[codes[0]].values()))["jumps"]["rooms"]
    Ls = [r["L"] for r in rooms]
    ax = axes[0]
    w = 0.8 / len(codes)
    for i, c in enumerate(codes):
        acc = np.array([per_seed(R, c, lambda r, j=j: 1 - r["jumps"]["rooms"][j]["n_wrong"] / Ls[j])
                        for j in range(len(Ls))])
        x = np.arange(len(Ls)) + (i - (len(codes) - 1) / 2) * w
        ax.bar(x, acc.mean(1), w * 0.9, color=SERIES[i], label=c)
        for k in range(acc.shape[1]):
            ax.plot(x, acc[:, k], "o", color=TEXT_2, ms=3)
    ax.set_xticks(np.arange(len(Ls)), [f"L = {L}" for L in Ls])
    ax.set_ylim(0.7, 1.01)
    style(ax, "", "fraction of bound objects landing on their cell", "Jumps: right cell (dots: seeds)")
    ax = axes[1]
    rng = np.random.default_rng(0)
    for i, c in enumerate(codes):
        for k, (nm, key) in enumerate((("target", "n_target"), ("unbound", "n_unbound"))):
            v = np.concatenate([np.asarray(row[key]) for r in R[c].values() for row in r["jumps"]["rooms"]])
            x = 2 * i + k + rng.uniform(-0.25, 0.25, len(v))
            ax.plot(x, np.maximum(v, 1e-12), ".", color=SERIES[i], ms=2.5, alpha=0.5 if k == 0 else 0.25)
            ax.plot([2 * i + k - 0.3, 2 * i + k + 0.3], [np.median(np.maximum(v, 1e-12))] * 2, color=TEXT, lw=2)
    ax.set_xticks(np.arange(2 * len(codes)), [("bound" if k == 0 else "unbound") for _ in codes for k in range(2)],
                  fontsize=7, rotation=30)
    ax.set_yscale("log")
    style(ax, "cue (colour = code)", "CA1 mismatch n after the jump", "Mismatch: bound vs unbound cues (line: median)")
    ax = axes[2]
    bins = np.linspace(0, 1, 21)
    for i, c in enumerate(codes):
        rows = [row for r in R[c].values() for row in r["jumps"]["rooms"]]
        if "pos_err" not in rows[0]:
            continue
        pe = np.concatenate([np.asarray(row["pos_err"])[np.asarray(row["right"])] for row in rows])
        ax.hist(pe, bins=bins, histtype="step", color=SERIES[i], lw=2, ls=LINES[i], label=c, density=True)
    style(ax, "position error of the jumped state (cells; right jumps)", "density",
          "Phasor jumps land off-lattice")
    legend(ax, loc="upper right", fontsize=7)
    ax = axes[3]
    for i, c in enumerate(codes):
        sw = [r["jumps"].get("active_sweep") for r in R[c].values()]
        if not sw[0] or "diagnostic" in c:
            continue
        a = [s["active"] for s in sw[0]]
        v = np.array([[s[j]["frac"] for j in range(len(a))] for s in sw])
        ax.plot(np.array(a) * 100, v.mean(0), color=SERIES[i], marker=MARKERS[i], ms=6, lw=2, ls=LINES[i], label=c)
    oh = per_seed(R, codes[0], lambda r: r["jumps"]["scaffold"]["frac"])
    ax.axhline(oh.mean(), color=SERIES[0], lw=2, label=f"{codes[0]} (Vector-HaSH scaffold)")
    ax.axvline(3, color=TEXT_2, lw=1, ls=":")
    ax.text(3.2, 0.82, "default 3%", color=TEXT_2, fontsize=8)
    style(ax, "CA3 active fraction (%)", "lattice points with decode(jump(W_gh h(x))) = x",
          "Scaffold self-consistency vs sparsity")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(codes), frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, out, "v2m0_jumps.png")


# --- check 6 ---------------------------------------------------------------------

def fig_grad(R, codes, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = ["cmd0", "cue0", "cmd1"]
    labels = ["command, step 0 (jump)", "cue, step 0 (via the jump)", "command, step 1 (+x)"]
    w = 0.8 / len(codes)
    for ax, key, title in ((axes[0], "x_rec", "Answer read from x_rec = clean(s_hat) (the model)"),
                           (axes[1], "s_hat", "Answer read from s_hat (comparison)")):
        for i, c in enumerate(codes):
            get = (lambda r, k: r["gradients"]["hard"][k]["norm"]) if key == "x_rec" else \
                  (lambda r, k: r["gradients"]["hard_s_hat_readout_norm"][k])
            v = np.array([per_seed(R, c, lambda r, k=k: get(r, k)) for k in names])
            x = np.arange(len(names)) + (i - (len(codes) - 1) / 2) * w
            ax.bar(x, np.exp(np.log(np.maximum(v, 1e-30)).mean(1)), w * 0.9, color=SERIES[i], label=c)
            for k in range(v.shape[1]):
                ax.plot(x, v[:, k], "o", color=TEXT_2, ms=3)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(names)), labels, fontsize=8)
        style(ax, "", "|d loss / d logits|, hard forward", title + "\n(bar: geometric mean, dots: seeds)")
    legend(axes[0], loc="upper right", fontsize=7)
    fig.tight_layout()
    save(fig, out, "v2m0_grad.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run_dir)
    data = json.loads((run / "results.json").read_text())
    arrays = dict(np.load(run / "arrays.npz"))
    R = data["results"]
    codes = [c["name"] for c in data["codes"]]
    refs = {c["name"]: c["reference"] for c in data["codes"]}
    seeds = [str(s) for s in data["seeds"]]
    out = Path(args.out) if args.out else run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    first = next(iter(R[codes[0]].values()))
    if "path" in first:
        fig_path(R, codes, out)
    if "fields" in first:
        fig_fields(R, codes, refs, arrays, seeds, out)
    if "memory" in first:
        fig_memory(R, codes, out)
    if "blank" in first:
        fig_blank_maps(R, codes, arrays, seeds, out)
        fig_blank(R, codes, out)
    if "jumps" in first:
        fig_jumps(R, codes, out)
    if "gradients" in first:
        fig_grad(R, codes, out)


if __name__ == "__main__":
    main()
