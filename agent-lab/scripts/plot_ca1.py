"""Figures for scripts/ca1_check.py runs (reads summary.json and outputs_seed*.npz; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_ca1 --run-dirs <1D run dir> <2D run dir>

Writes into <first run dir>/figures/ (or --out); 1D solid / 2D dashed where both are drawn:
    ca1_familiar_new.png  check 1. (a) 1D: e along the ring around the track; (b) 2D: e map around the room
                          (seed 0, main size); (c) familiar e max and new e min / median vs L / Np
    ca1_drift.png         check 2. (a) P(e != 0) vs step for each velocity-noise level q;
                          (b) share of the errors whose estimate is still inside the environment
                          (s_hat is then a clean stored item)
    ca1_s_hat_e.png       s_hat alone vs [s_hat, e]. (a) AUC familiar vs new by L / Np for e and for two
                          readouts of s_hat alone; (b) seed 0, main size: shat_off vs e for familiar
                          positions, new positions, and drifted estimates inside / outside the environment
    ca1_retrieval.png     check 3. (a, b) e along the imagined walk aligned to arrival, one line per target
                          noise f (median, band = 25-75 %); (c) e at the goal vs the smallest e away from it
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# Reference palette (dataviz skill): categorical slots in fixed order, the blue ordinal ramp,
# text, grid and surface tokens. VIOLET / GREEN / YELLOW (slots 7, 6, 4) are a separate measure
# palette for the AUC panel (validated all-pairs; yellow is below 3:1, so those lines are labelled).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
VIOLET, GREEN, YELLOW = "#4a3aa7", "#008300", "#eda100"
TEXT, TEXT_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a9a8a2", "#e4e3df", "#fcfcfb"
BLUE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
             "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#eef4fc"] + BLUE_RAMP)
FLOOR = 1e-20          # e_mse below this is drawn at the floor and labelled exact
DIM_STYLE = {1: "-", 2: "--"}


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=9.5, color=TEXT)


def labels(ax, x, y):
    ax.set_xlabel(x, fontsize=8.5, color=TEXT_2)
    ax.set_ylabel(y, fontsize=8.5, color=TEXT_2)


def ramp(n: int, colors=BLUE_RAMP) -> list[str]:
    """n ordinal steps spread over a ramp, light to dark."""
    return [colors[int(round(i))] for i in np.linspace(2, len(colors) - 1, n)]


def load(run_dir: Path) -> dict:
    data = json.loads((run_dir / "summary.json").read_text())
    data["dim"] = data["config"]["hpc"]["dim"]
    data["label"] = f"{data['dim']}D"
    data["npz"] = [np.load(run_dir / f"outputs_seed{s}.npz") for s in data["seeds"]]
    data["ca1"] = data["config"]["ca1"]
    data["S"] = [data["per_seed"][str(s)] for s in data["seeds"]]
    return data


def mean_over_seeds(run: dict, f) -> np.ndarray:
    return np.mean([f(s) for s in run["S"]], axis=0)


def dim_legend(ax, runs, loc="lower right"):
    handles = [Line2D([], [], color=TEXT_2, linestyle=DIM_STYLE[r["dim"]], label=r["label"]) for r in runs]
    return ax.legend(handles=handles, fontsize=7.5, frameon=False, loc=loc)


# --- figure 1: familiar vs new ----------------------------------------------------------------

def plot_familiar_new(runs: list[dict], out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.3, 1, 1.2]})
    fig.patch.set_facecolor(SURFACE)
    r1 = next((r for r in runs if r["dim"] == 1), None)
    r2 = next((r for r in runs if r["dim"] == 2), None)

    ax = axes[0]
    style(ax)
    if r1 is not None:
        size, lo = r1["ca1"]["env_size"], r1["ca1"]["env_lower"][0]
        z = r1["npz"][0]
        e, fam = z[f"fam/{size}/e_mse"], z[f"fam/{size}/in_env"]
        x = np.arange(lo - size // 2, lo + size + size // 2)
        idx = x % len(e)
        ax.axvspan(lo - 0.5, lo + size - 0.5, color=GRID, alpha=0.6, linewidth=0)
        for mask, c, lab in ((fam[idx], BLUE, "familiar (bound)"), (~fam[idx], ORANGE, "new (never bound)")):
            ax.scatter(x[mask], e[idx][mask], s=9, color=c, label=lab, linewidths=0)
        ax.text(lo + size / 2, 0.08, "track: e = 0", ha="center", fontsize=8, color=TEXT_2)
        ax.set_ylim(-0.1, max(3.0, float(np.max(e[idx])) * 1.05))
        ax.legend(fontsize=7.5, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.45))
    labels(ax, "position x on the ring", "e_mse = ||x - s_hat||² / Ns")
    title(ax, f"(a) 1D, seed 0: error around the encoded track (L = {r1['ca1']['env_size'] if r1 else '-'})")

    ax = axes[1]
    if r2 is not None:
        size, lo = r2["ca1"]["env_size"], r2["ca1"]["env_lower"]
        lo = (lo * 2)[:2] if len(lo) == 1 else lo
        z = r2["npz"][0]
        e = z[f"fam/{size}/e_mse"]
        side = int(round(np.sqrt(len(e))))
        pad = size // 2 + 2
        xs = np.arange(lo[0] - pad, lo[0] + size + pad)
        ys = np.arange(lo[1] - pad, lo[1] + size + pad)
        grid = e.reshape(side, side)[np.ix_(xs % side, ys % side)]          # [x, y]
        im = ax.imshow(grid.T, origin="lower", cmap=SEQ, vmin=0, vmax=3,
                       extent=(xs[0] - 0.5, xs[-1] + 0.5, ys[0] - 0.5, ys[-1] + 0.5))
        ax.add_patch(Rectangle((lo[0] - 0.5, lo[1] - 0.5), size, size, fill=False, edgecolor=ORANGE, linewidth=1.5))
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("e_mse (clipped at 3)", fontsize=8, color=TEXT_2)
        cb.ax.tick_params(labelsize=7, colors=TEXT_2)
        ax.text(lo[0] + size / 2, lo[1] + size / 2, "room\ne = 0", ha="center", va="center", fontsize=8, color=TEXT_2)
        ax.tick_params(colors=TEXT_2, labelsize=8)
    labels(ax, "x", "y")
    side2 = r2["ca1"]["env_size"] if r2 else "-"
    title(ax, f"(b) 2D, seed 0: error around the encoded room ({side2} x {side2})")

    ax = axes[2]
    style(ax)
    for r in runs:
        ls = DIM_STYLE[r["dim"]]
        xr = [row["env_over_Np"] for row in r["S"][0]["familiar_vs_new"]]
        fam_max = mean_over_seeds(r, lambda s: [row["fam_e_mse"]["max"] for row in s["familiar_vs_new"]])
        new_min = mean_over_seeds(r, lambda s: [row["new_e_mse"]["min"] for row in s["familiar_vs_new"]])
        new_med = mean_over_seeds(r, lambda s: [row["new_e_mse"]["median"] for row in s["familiar_vs_new"]])
        ax.plot(xr, np.maximum(fam_max, FLOOR), ls, color=BLUE, marker="o", markersize=6)
        ax.plot(xr, new_min, ls, color=ORANGE, marker="o", markersize=6)
        ax.plot(xr, new_med, ls, color=ORANGE, marker="s", markersize=6, markerfacecolor=SURFACE)
    ax.set_yscale("log")
    ax.axvline(1, color=MUTED, linewidth=1)
    ax.text(1.03, 1e-3, "L = Np", fontsize=7.5, color=TEXT_2)
    ax.text(0.25, 1e-18, f"familiar max <= {FLOOR:g} (exact)", fontsize=7.5, color=BLUE)
    handles = [Line2D([], [], color=BLUE, marker="o", label="familiar: max e"),
               Line2D([], [], color=ORANGE, marker="o", label="new: min e"),
               Line2D([], [], color=ORANGE, marker="s", markerfacecolor=SURFACE, label="new: median e")]
    leg = ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="center right")
    ax.add_artist(leg)
    dim_legend(ax, runs, loc="lower right")
    labels(ax, "environment size L / Np", "e_mse (log; mean over seeds)")
    title(ax, "(c) familiar vs new across environment sizes")
    fig.tight_layout()
    fig.savefig(out / "ca1_familiar_new.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# --- figure 2: drift -------------------------------------------------------------------------

def drift_curves(run: dict, q: float):
    tol = run["ca1"]["e_zero_tol"]
    nz, share = [], []
    for z in run["npz"]:
        e = z[f"drift/{q:g}/e_mse"] > tol
        inside = e & z[f"drift/{q:g}/est_in_env"]
        nz.append(e.mean(axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            share.append(np.where(e.sum(axis=1) > 0, inside.sum(axis=1) / e.sum(axis=1), np.nan))
    return np.mean(nz, axis=0), np.nanmean(np.array(share), axis=0)


def plot_drift(runs: list[dict], out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    fig.patch.set_facecolor(SURFACE)
    qs = [q for q in runs[0]["ca1"]["drift_q"] if q > 0]
    colors = ramp(len(qs))
    for r in runs:
        ls = DIM_STYLE[r["dim"]]
        for q, c in zip(qs, colors):
            nz, share = drift_curves(r, q)
            t = np.arange(len(nz))
            axes[0].plot(t, nz, ls, color=c, linewidth=2)
            axes[1].plot(t[1:], share[1:], ls, color=c, linewidth=2)
    for ax in axes:
        style(ax)
        ax.set_ylim(-0.02, 1.02)
    handles = [Line2D([], [], color=c, linewidth=2, label=f"q = {q:g}") for q, c in zip(qs, colors)]
    leg = axes[0].legend(handles=handles, fontsize=7.5, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.12))
    axes[0].add_artist(leg)
    dim_legend(axes[0], runs, loc="lower right")
    labels(axes[0], "step t of the walk", "P(e != 0)  (mean over trials and seeds)")
    title(axes[0], "(a) velocity noise: the fraction of steps with e != 0 grows with time")
    axes[0].text(0.98, 0.42, "q = 0: e = 0 at every step (K2)", transform=axes[0].transAxes, ha="right",
                 fontsize=7.5, color=TEXT_2)
    labels(axes[1], "step t of the walk", "share of e != 0 with the estimate inside the environment")
    title(axes[1], "(b) errors where s_hat is a clean stored item (invisible without x)")
    fig.tight_layout()
    fig.savefig(out / "ca1_drift.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# --- figure 3: s_hat alone vs [s_hat, e] -------------------------------------------------------

def plot_s_hat_e(runs: list[dict], out: Path, q_scatter: float, n_points: int):
    fig, axes = plt.subplots(1, 1 + len(runs), figsize=(5.2 * (1 + len(runs)), 4.4))
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]
    style(ax)
    measures = [("auc_e", VIOLET, "o", "e (needs x)"), ("auc_shat_off", GREEN, "s", "||s_hat - sign s_hat||²"),
                ("auc_shat_sq", YELLOW, "^", "||s_hat||²")]
    for r in runs:
        ls = DIM_STYLE[r["dim"]]
        xr = [row["env_over_Np"] for row in r["S"][0]["familiar_vs_new"]]
        for key, c, m, lab in measures:
            y = mean_over_seeds(r, lambda s: [row[key] for row in s["familiar_vs_new"]])
            ax.plot(xr, y, ls, color=c, marker=m, markersize=6 if key != "auc_e" else 8,
                    zorder=3 if key == "auc_e" else 2, markerfacecolor=SURFACE if key == "auc_e" else c)
    ax.axhline(0.5, color=MUTED, linewidth=1)
    ax.axvline(1, color=MUTED, linewidth=1)
    ax.set_ylim(-0.03, 1.05)
    handles = [Line2D([], [], color=c, marker=m, markerfacecolor=SURFACE if key == "auc_e" else c, label=lab)
               for key, c, m, lab in measures]
    leg = ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))
    ax.add_artist(leg)
    dim_legend(ax, runs, loc="lower right")
    labels(ax, "environment size L / Np", "AUC: P(new > familiar)  (0 or 1 = separable, 0.5 = chance)")
    title(ax, "(a) telling new from familiar: e vs s_hat alone")

    rng = np.random.default_rng(0)
    for ax, r in zip(axes[1:], runs):
        style(ax)
        z = r["npz"][0]
        size = r["ca1"]["env_size"]
        tol = r["ca1"]["e_zero_tol"]
        fam = z[f"fam/{size}/in_env"]
        e1, off1 = z[f"fam/{size}/e_mse"], z[f"fam/{size}/shat_off"]
        e2, off2 = z[f"drift/{q_scatter:g}/e_mse"].ravel(), z[f"drift/{q_scatter:g}/shat_off"].ravel()
        inside = z[f"drift/{q_scatter:g}/est_in_env"].ravel()
        wrong = e2 > tol

        def pick(mask):
            idx = np.flatnonzero(mask)
            return idx if len(idx) <= n_points else rng.choice(idx, n_points, replace=False)

        out_idx, in_idx = pick(wrong & ~inside), pick(wrong & inside)       # one sample for both axes
        groups = [(off2[out_idx], e2[out_idx], MUTED, "drifted, estimate outside env"),
                  (off1[~fam], e1[~fam], ORANGE, "new positions (check 1)"),
                  (off2[in_idx], e2[in_idx], AQUA, "drifted, estimate inside env"),
                  (off1[fam], e1[fam], BLUE, "familiar (check 1)")]
        for x, y, c, lab in groups:
            ax.scatter(x, y, s=10, color=c, alpha=0.7, linewidths=0, label=f"{lab} (n = {len(x)})")
        labels(ax, "||s_hat - sign(s_hat)||² / Ns  (s_hat alone)", "e_mse  (needs x)")
        title(ax, f"({'bc'[runs.index(r)]}) {r['label']}, seed 0: [s_hat, e] (drift q = {q_scatter:g})")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "ca1_s_hat_e.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# --- figure 4: retrieval -----------------------------------------------------------------------

def aligned(run: dict, i_f: int, rel_min: int):
    """Median and quartiles of e over trials and seeds at each step relative to arrival."""
    n_over = run["ca1"]["n_overshoot"]
    rels = np.arange(rel_min, n_over + 1)
    vals = [[] for _ in rels]
    for z in run["npz"]:
        rel, e = z["retr/rel"], z["retr/e_mse"][i_f]
        for k, d in enumerate(rels):
            vals[k].append(e[rel == d])
    vals = [np.concatenate(v) for v in vals]
    ok = np.array([len(v) > 0 for v in vals])
    q = np.array([np.quantile(v, [0.25, 0.5, 0.75]) if len(v) else [np.nan] * 3 for v in vals])
    return rels[ok], q[ok]


def plot_retrieval(runs: list[dict], out: Path):
    fig, axes = plt.subplots(1, 1 + len(runs), figsize=(5.2 * (1 + len(runs)), 4.3))
    fig.patch.set_facecolor(SURFACE)
    fs = runs[0]["ca1"]["flip_fracs"]
    colors = ramp(len(fs))
    for ax, r in zip(axes[:-1], runs):
        style(ax)
        rel_min = -30 if r["dim"] == 1 else -12
        for i, (f, c) in enumerate(zip(fs, colors)):
            rels, q = aligned(r, i, rel_min)
            ax.fill_between(rels, q[:, 0], q[:, 2], color=c, alpha=0.18, linewidth=0)
            ax.plot(rels, q[:, 1], color=c, linewidth=2, label=f"f = {f:g}")
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.text(0.5, 0.05, "goal", fontsize=7.5, color=TEXT_2)
        ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2)
        labels(ax, "imagined step relative to arrival at the goal", "e_mse = ||x - s_hat||² / Ns")
        title(ax, f"({'ab'[runs.index(r)]}) {r['label']}: e along the imagined walk")
        ax.set_ylim(-0.05, None)

    ax = axes[-1]
    style(ax)
    for r in runs:
        ls = DIM_STYLE[r["dim"]]
        R = [s["retrieval"]["rows"] for s in r["S"]]
        g = lambda key, stat: np.mean([[row[key][stat] if row[key] else np.nan for row in rows] for rows in R], axis=0)
        ax.plot(fs, g("goal_e", "median"), ls, color=BLUE, marker="o", markersize=6)
        ax.fill_between(fs, g("goal_e", "min"), g("goal_e", "max"), color=BLUE, alpha=0.12, linewidth=0)
        ax.plot(fs, g("other_in_env_e", "min"), ls, color=ORANGE, marker="o", markersize=6)
        ax.plot(fs, g("other_out_env_e", "min"), ls, color=AQUA, marker="o", markersize=6)
    ax.plot(fs, 4 * np.asarray(fs), ":", color=TEXT_2, linewidth=1)
    ax.text(fs[1], 4 * fs[1] + 0.12, "4f", fontsize=7.5, color=TEXT_2)
    handles = [Line2D([], [], color=BLUE, marker="o", label="at the goal: median (band = min-max)"),
               Line2D([], [], color=ORANGE, marker="o", label="away, inside env: min"),
               Line2D([], [], color=AQUA, marker="o", label="away, outside env (overshoot): min")]
    leg = ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.66))
    ax.add_artist(leg)
    dim_legend(ax, runs, loc="lower right")
    labels(ax, "target noise f (fraction of goal bits flipped)", "e_mse (mean over seeds)")
    title(ax, f"({'abc'[len(runs)]}) arrival vs not arrived, by target noise")
    fig.tight_layout()
    fig.savefig(out / "ca1_retrieval.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: <first run dir>/figures")
    ap.add_argument("--q-scatter", type=float, default=0.01, help="drift level shown in the [s_hat, e] scatter")
    ap.add_argument("--n-points", type=int, default=3000, help="max drifted points per group in the scatter")
    args = ap.parse_args()
    runs = sorted((load(d) for d in args.run_dirs), key=lambda r: r["dim"])
    out = args.out or args.run_dirs[0] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot_familiar_new(runs, out)
    plot_drift(runs, out)
    plot_s_hat_e(runs, out, args.q_scatter, args.n_points)
    plot_retrieval(runs, out)
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
