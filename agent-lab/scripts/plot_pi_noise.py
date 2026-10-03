"""Figures for scripts/pi_noise_check.py runs (reads summary.json and outputs_seed*.npz; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_pi_noise --run-dirs <1D run dir> <2D run dir>

Writes into <first run dir>/figures/ (or --out):
    pi_noise_position.png    one column per noise kind:
                             (row 1) P(position estimate correct) vs step, 1D solid / 2D dashed
                             (row 2) where the estimate is at step --at-step: correct / local error /
                                     elsewhere in the environment / outside the environment
                             (row 3) number of modules whose phase is off at --at-step
    pi_noise_correction.png  (a) noise per module and step: module-wise argmax vs scaffold cleanup
                             (b, c) the model vs the ideal environment decoder, 1D and 2D
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from hpcpfc_lab.hpc.pi_noise import argmax_error_rate  # noqa: E402

# Reference palette (dataviz skill): categorical slots in fixed order, the blue / orange ordinal
# ramps (steps 250-700), text, grid and surface tokens.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TEXT, TEXT_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a9a8a2", "#e4e3df", "#fcfcfb"
BLUE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
             "#104281", "#0d366b"]
ORANGE_RAMP = ["#f4a27f", "#eb6834", "#b8461b"]
WHERE = [("correct", BLUE), ("local error", AQUA), ("elsewhere in env", ORANGE), ("outside env", MUTED)]
KIND_TITLE = {
    "velocity": "velocity\n(common velocity error, all modules)",
    "module_slip": "module_slip\n(each module slips +-1 on its own)",
    "grid_gauss_argmax": "grid_gauss_argmax\n(noise on cells, module-wise argmax)",
    "grid_gauss_scaffold": "grid_gauss_scaffold\n(same noise, scaffold cleanup)",
}


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def ramp(n: int, colors=BLUE_RAMP) -> list[str]:
    """n ordinal steps spread over a ramp, light to dark."""
    return [colors[int(round(i))] for i in np.linspace(0, len(colors) - 1, n)]


def level_label(kind: str, level: float) -> str:
    return f"{'q' if kind in ('velocity', 'module_slip') else 'sigma'} = {level:g}"


def load(run_dir: Path) -> dict:
    data = json.loads((run_dir / "summary.json").read_text())
    data["label"] = f"{data['config']['hpc']['dim']}D"
    data["npz"] = [np.load(run_dir / f"outputs_seed{s}.npz") for s in data["seeds"]]
    data["noise"] = data["config"]["pi_noise"]["noise"]
    data["checkpoints"] = list(data["config"]["pi_noise"]["checkpoints"])
    return data


def key(kind: str, level: float) -> str:
    return f"{kind}/{level:g}"


def curve(run: dict, k: str, name: str) -> np.ndarray:
    return np.mean([z[f"{k}/curve_{name}"] for z in run["npz"]], axis=0)


def at(run: dict, k: str, name: str, t: int) -> np.ndarray:
    i = run["checkpoints"].index(t)
    return np.concatenate([z[f"{k}/at_{name}"][i] for z in run["npz"]])


# --- figure 1 ------------------------------------------------------------------------------

def panel_correct(ax, runs, kind):
    levels = runs[0]["noise"][kind]
    colors = ramp(len(levels))
    for run, ls in zip(runs, ("-", "--")):
        for level, color in zip(levels, colors):
            y = curve(run, key(kind, level), "correct")
            ax.plot(np.arange(len(y)), y, color=color, linestyle=ls, linewidth=1.8)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("step t", color=TEXT_2, fontsize=9)
    ax.set_title(KIND_TITLE[kind], color=TEXT, fontsize=9.5, loc="left")
    style(ax)
    handles = [Line2D([], [], color=c, linewidth=2, label=level_label(kind, x)) for x, c in zip(levels, colors)]
    handles += [Line2D([], [], color=TEXT_2, linestyle=ls, linewidth=1.5, label=r["label"])
                for r, ls in zip(runs, ("-", "--"))]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, labelcolor=TEXT_2, loc="center right")


def paired_bars(ax, runs, kind, t, fractions_of, colors):
    """Stacked bars: for each level, one bar per run (1D left, 2D right). fractions_of(run, k, t) -> list."""
    levels = runs[0]["noise"][kind]
    width = 0.36
    for j, run in enumerate(runs):
        x = np.arange(len(levels)) + (j - (len(runs) - 1) / 2) * (width + 0.05)
        parts = np.array([fractions_of(run, key(kind, lv), t) for lv in levels])   # (levels, categories)
        bottom = np.zeros(len(levels))
        for c in range(parts.shape[1]):
            ax.bar(x, parts[:, c], width, bottom=bottom, color=colors[c], edgecolor=SURFACE,
                   linewidth=1)
            bottom += parts[:, c]
        for xi in x:
            ax.text(xi, 1.01, run["label"], ha="center", va="bottom", color=TEXT_2, fontsize=6.5)
    ax.set_xticks(range(len(levels)), [f"{lv:g}" for lv in levels], fontsize=7.5)
    ax.set_xlabel("q (per step)" if kind in ("velocity", "module_slip") else "sigma", color=TEXT_2, fontsize=9)
    ax.set_ylim(0, 1.08)
    style(ax)
    ax.grid(False, axis="x")


def where_fractions(run, k, t, radius):
    dist, in_env = at(run, k, "dist", t), at(run, k, "in_env", t).astype(bool)
    wrong = dist > 0
    local = wrong & (dist <= radius)
    far = wrong & ~local
    return [np.mean(~wrong), np.mean(local), np.mean(far & in_env), np.mean(far & ~in_env)]


def modules_off_fractions(run, k, t, n_mod):
    w = at(run, k, "wrong_modules", t)
    return [np.mean(w == m) for m in range(n_mod + 1)]


def figure_position(runs, t, out: Path):
    kinds = list(runs[0]["noise"])
    n_mod = len(runs[0]["config"]["hpc"]["periods"])
    radius = runs[0]["config"]["pi_noise"].get("local_radius", 2)
    fig, axes = plt.subplots(3, len(kinds), figsize=(4.2 * len(kinds), 11.5), facecolor=SURFACE)
    for c, kind in enumerate(kinds):
        panel_correct(axes[0, c], runs, kind)
        paired_bars(axes[1, c], runs, kind, t, lambda r, k, tt: where_fractions(r, k, tt, radius),
                    [col for _, col in WHERE])
        paired_bars(axes[2, c], runs, kind, t, lambda r, k, tt: modules_off_fractions(r, k, tt, n_mod),
                    ramp(n_mod + 1))
    axes[0, 0].set_ylabel("P(position estimate correct)", color=TEXT_2)
    axes[1, 0].set_ylabel(f"fraction of walks at t = {t}", color=TEXT_2)
    axes[2, 0].set_ylabel(f"fraction of walks at t = {t}", color=TEXT_2)
    axes[1, -1].legend(handles=[Patch(color=col, label=lab if lab != "local error" else f"local error (L1 <= {radius})")
                                for lab, col in WHERE],
                       frameon=False, fontsize=7.5, labelcolor=TEXT_2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[2, -1].legend(handles=[Patch(color=col, label=f"{m} module{'' if m == 1 else 's'} off") for m, col in enumerate(ramp(n_mod + 1))],
                       frameon=False, fontsize=7.5, labelcolor=TEXT_2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[1, 0].set_title(f"where the estimate is at t = {t} (left bar 1D, right bar 2D)", color=TEXT,
                         fontsize=9.5, loc="left")
    axes[2, 0].set_title(f"how many grid modules are off at t = {t}", color=TEXT, fontsize=9.5, loc="left")
    hpc = [r["config"]["hpc"] for r in runs]
    pin = runs[0]["config"]["pi_noise"]
    fig.suptitle(f"Noisy path integration, no training: {pin['n_trials']} random walks x {len(runs[0]['seeds'])} seeds "
                 f"per condition; 1D periods {tuple(hpc[0]['periods'])}, track of {pin['env_size']}"
                 + (f"; 2D periods {tuple(hpc[1]['periods'])}, room {runs[1]['config']['pi_noise']['env_size']}^2"
                    if len(runs) > 1 else "") + f"; Np = {hpc[0]['n_place']}",
                 color=TEXT_2, fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "pi_noise_position.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {out / 'pi_noise_position.png'}")


# --- figure 2 ------------------------------------------------------------------------------

def panel_cleanup(ax, run):
    sizes = [p ** run["config"]["hpc"]["dim"] for p in run["config"]["hpc"]["periods"]]
    markers = ["o", "s", "^"]
    blues, oranges = ramp(len(sizes)), ramp(len(sizes), ORANGE_RAMP)
    sig_fine = np.linspace(0.08, 0.32, 200)
    rows = {(r["kind"], r["level"]): [] for r in run["per_seed"][str(run["seeds"][0])]["conditions"]}
    for s in run["seeds"]:
        for r in run["per_seed"][str(s)]["conditions"]:
            rows[(r["kind"], r["level"])].append(r["noise_rate_per_module"])
    for m, (n, mk) in enumerate(zip(sizes, markers)):
        ax.plot(sig_fine, [argmax_error_rate(n, s) for s in sig_fine], color=blues[m], linewidth=1.5)
        for kind, color in (("grid_gauss_argmax", blues[m]), ("grid_gauss_scaffold", oranges[m])):
            lv = run["noise"][kind]
            per_seed = np.array([rows[(kind, x)] for x in lv])[:, :, m]          # (levels, seeds)
            mean = per_seed.mean(axis=1)
            ok = mean > 0
            if kind == "grid_gauss_scaffold":
                ax.plot(np.array(lv)[ok], mean[ok], color=color, linewidth=1.5, linestyle="--")
                for j in range(per_seed.shape[1]):
                    pos = per_seed[:, j] > 0
                    ax.scatter(np.array(lv)[pos], per_seed[pos, j], color=color, s=10, alpha=0.6, linewidths=0)
            ax.scatter(np.array(lv)[ok], mean[ok], color=color, marker=mk, s=40, edgecolors=SURFACE, linewidths=1,
                       zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.set_xlabel("sigma (noise on one-hot grid activations)", color=TEXT_2)
    ax.set_ylabel("P(module phase changed by the noise) per step", color=TEXT_2)
    ax.text(0.02, 0.95, "measured 0 is not drawn (log axis)", transform=ax.transAxes, color=TEXT_2, fontsize=7.5)
    ax.set_title(f"(a) {run['label']}: the scaffold cleans up worse than a module-wise argmax",
                 color=TEXT, fontsize=10, loc="left")
    style(ax)
    handles = [Line2D([], [], color=BLUE, linewidth=1.5, label="module-wise argmax: analytic"),
               Line2D([], [], color=BLUE, marker="o", linestyle="", label="module-wise argmax: measured"),
               Line2D([], [], color=ORANGE, marker="o", linestyle="--", label="scaffold cleanup: measured\n(small dots: seeds)")]
    handles += [Line2D([], [], color=TEXT_2, marker=mk, linestyle="", label=f"module of {n} cells")
                for n, mk in zip(sizes, markers)]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, labelcolor=TEXT_2, loc="lower right")


def panel_ideal(ax, run, picks, letter):
    for (kind, level), color in zip(picks, (BLUE, ORANGE, AQUA)):
        k = key(kind, level)
        y_model, y_ideal = curve(run, k, "correct"), curve(run, k, "ideal_correct")
        t = np.arange(len(y_model))
        same = np.max(np.abs(y_model - y_ideal)) < 0.01
        ax.plot(t, y_model, color=color, linewidth=2,
                label=f"{kind} {level_label(kind, level)}" + (" (ideal = model)" if same else ""))
        ax.plot(t, y_ideal, color=color, linewidth=1.5, linestyle=":")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("step t", color=TEXT_2)
    ax.set_ylabel("P(position correct)", color=TEXT_2)
    ax.set_title(f"({letter}) {run['label']}: model vs ideal decoder that knows the environment",
                 color=TEXT, fontsize=10, loc="left")
    style(ax)
    handles, _ = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color=TEXT_2, linewidth=2, label="model (decoded grid state)"),
                Line2D([], [], color=TEXT_2, linewidth=1.5, linestyle=":",
                       label="ideal: nearest env position\nin phase distance (not the model)")]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, labelcolor=TEXT_2, loc="upper right")


def figure_correction(runs, picks, out: Path):
    fig, axes = plt.subplots(1, 1 + len(runs), figsize=(6.2 * (1 + len(runs)), 5.4), facecolor=SURFACE)
    panel_cleanup(axes[0], runs[0])
    for i, run in enumerate(runs):
        panel_ideal(axes[1 + i], run, picks, "bc"[i])
    changed = max(np.nanmax(z[f]) for r in runs for z in r["npz"] for f in z.files if f.endswith("curve_scaffold_changed"))
    to_true = max(np.nanmax(z[f]) for r in runs for z in r["npz"] for f in z.files if f.endswith("curve_scaffold_to_true"))
    fig.suptitle(f"Correction. One scaffold pass on a noisy (decoded) state, all conditions and steps: "
                 f"changed at most {changed:.2%} of the states, moved {to_true:.2%} back to the true state "
                 f"(the scaffold's fixed points are all positions but its 0-1 non-fixed points).",
                 color=TEXT_2, fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "pi_noise_correction.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {out / 'pi_noise_correction.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dirs", nargs="+", required=True, type=Path, help="1D run first, then 2D")
    ap.add_argument("--out", type=Path, default=None, help="default: <first run dir>/figures")
    ap.add_argument("--at-step", type=int, default=100, help="checkpoint for the bar rows of figure 1")
    ap.add_argument("--compare", nargs="*", default=["velocity:0.01", "module_slip:0.01", "grid_gauss_argmax:0.2"],
                    help="kind:level conditions for the model-vs-ideal panels (at most 3)")
    args = ap.parse_args()
    runs = [load(d) for d in args.run_dirs]
    out = args.out or args.run_dirs[0] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if args.at_step not in runs[0]["checkpoints"]:
        raise SystemExit(f"--at-step must be one of {runs[0]['checkpoints']}")
    picks = [(c.split(":")[0], float(c.split(":")[1])) for c in args.compare][:3]
    figure_position(runs, args.at_step, out)
    figure_correction(runs, picks, out)


if __name__ == "__main__":
    main()
