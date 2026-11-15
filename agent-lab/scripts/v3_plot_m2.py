"""Figures of v3-M2 (scripts/v3_m2_grad_diag.py and scripts/v3_m2_exit1.py). Plotting only: reads run directories.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_plot_m2 --grad <run directory of v3_m2_grad_diag>
    .venv/bin/python -m scripts.v3_plot_m2 --exit1 <run directory of v3_m2_exit1> [--exit1-control <run of the
        control question "shifts">]

Writes <run>/figures/:
    v3_m2_grad_commands.png   one episode step by step (what a changed command really does to the answer loss, and
                              what the gradient predicts); the share of steps on which the command matters; sign,
                              pick and fix against M2d's line; by the steps to the next answer; d against Delta;
                              pass / fail of every criterion
    v3_m2_grad_cues.png       cues: the true effect against a gradient that is 0; the backward-only soft gains
    v3_m2_exit1.png           test-region accuracy of the readers per P_r seed and target (and of the control
                              question); the fixed formats; the format of r against the carry-over; r along x for the
                              best and the worst seed
Values are means over seeds with the seeds as dots unless a panel says otherwise.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from hpcpfc_lab.model.mec import JUMP, STAY  # noqa: E402

# Colours (as scripts/v3_plot_m0.py and v3_plot_m1.py): fixed categorical slots, a one-hue ramp for ordered series,
# status colours with a text label for pass / fail. Text is always in the ink colours, never in a series colour.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
ORDINAL = ["#86b6ef", "#3987e5", "#1c5cab"]
GOOD, BAD, NEUTRAL = "#0ca30c", "#d03b3b", "#c9c8c2"

ALIGN_NAME = {"jump": "task's walk (jumps onto each landmark)", "none": "variant: no aligning jump"}
ALIGN_SHORT = {"jump": "task's walk", "none": "no aligning jump"}
ALIGN_COLOR = {"jump": BLUE, "none": ORANGE}
ARROW = {0: "→", 1: "←", 2: "↑", 3: "↓", STAY: "·", JUMP: "J"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2.0, "lines.markersize": 6.5, "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 1.2,
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 150,
})


def note(ax, text: str, y: float = -0.2, width: int = 78):
    """Expected / measured lines under a panel, wrapped to `width` characters."""
    ax.text(0.0, y, textwrap.fill(text, width), transform=ax.transAxes, fontsize=7.6, color=INK2, va="top", ha="left",
            linespacing=1.25)


def seeds_and_mean(ax, y: float, values: list, color: str, height: float = 0.56):
    """A horizontal bar at the mean with one dot per seed; nothing if no seed has a value."""
    vals = [v for v in values if v is not None]
    if not vals:
        ax.text(0.01, y, "no step matters", va="center", ha="left", fontsize=7.6, color=MUTED)
        return None
    m = float(np.mean(vals))
    ax.barh(y, m, height=height, color=color, edgecolor=SURFACE, linewidth=1.0)
    ax.plot(vals, [y] * len(vals), "o", color=INK2, markersize=3.6, markeredgewidth=0.6, zorder=3)
    ax.text(min(m, 1.0) + 0.02, y, f"{m:.2f}", va="center", ha="left", fontsize=7.6, color=INK)
    return m


# ---- gradient diagnostic --------------------------------------------------------------------------------------------

class GradRun:
    def __init__(self, run_dir: Path):
        raw = json.loads((run_dir / "results.json").read_text())
        meta = json.loads((run_dir / "run_meta.json").read_text())
        self.dir = run_dir
        self.seeds = [str(s) for s in raw["seeds"]]
        self.res = raw["results"]
        self.cfg = meta["config"]["v3_m2_grad"]
        self.aligns = list(self.cfg["aligns"])
        self.rules = sorted({p["rule"] for p in self.cfg["probes"]})
        self.line = float(self.cfg["pass_line"])
        self.floor = float(self.cfg["d_floor"])
        self.tau = float(self.cfg["tau"])

    def pooled(self, key: tuple, name: str, by_rule: bool = False) -> list:
        """One value per seed of a pooled summary (None where it does not exist)."""
        table = "pooled_by_rule" if by_rule else "pooled"
        return [self.res[s][table].get("|".join(key), {}).get(name) for s in self.seeds]

    def arrays(self, seed: str):
        return np.load(self.dir / f"arrays_seed{seed}.npz")


def size_ratios(run: GradRun, align: str = "none", traj: str = "own") -> dict:
    """|d| / |Delta| (exact gradient) over the alternatives that change the loss on walking steps, pooled over the
    probes of each seed: quantiles and the share below 0.1 and within a factor 10 of 1; then the mean over seeds."""
    per_seed = []
    for s in run.seeds:
        A = run.arrays(s)
        ratios = []
        for key in A.files:
            if not key.endswith(f"/{align}/{traj}/delta_cmd"):
                continue
            pre = key[:-len(f"{traj}/delta_cmd")]
            act = A[pre + "active"] & (A[pre + "cmd"] < STAY)
            delta = A[key][act].astype(np.float64)
            d = A[pre + f"{traj}/d_cmd/exact"][act].astype(np.float64)
            rel = np.abs(delta) > run.tau
            ratios.append(np.abs(d[rel]) / np.abs(delta[rel]))
        if not ratios:
            continue
        r = np.concatenate(ratios)
        q = np.quantile(r, [0.1, 0.5, 0.9])
        per_seed.append({"n": int(len(r)), "q10": float(q[0]), "q50": float(q[1]), "q90": float(q[2]),
                         "below_0.1": float((r < 0.1).mean()), "within_10x": float(((r >= 0.1) & (r <= 10)).mean())})
    if not per_seed:
        return {}
    out = {k: float(np.mean([p[k] for p in per_seed])) for k in per_seed[0]}
    out["per_seed"] = per_seed
    return out


def _pick_episode(A, probe: str, align: str, lo: float, hi: float) -> int | None:
    """The first valid episode of a probe whose own loss lies in [lo, hi)."""
    pre = f"{probe}/{align}/"
    ok = A[pre + "valid"] & (A[pre + "own/loss"] >= lo) & (A[pre + "own/loss"] < hi)
    return int(np.flatnonzero(ok)[0]) if ok.any() else None


def _episode_panel(ax, A, probe: str, align: str, floor: float, b: int, label: str, n_steps: int):
    """One episode: per step, the largest true change of the answer loss over the five other commands (dark) and the
    largest change the gradient predicts (colour), on a symlog axis (0 at the bottom)."""
    pre = f"{probe}/{align}/"
    last = int(A[pre + "last_event"][b])
    cmd = A[pre + "cmd"][:last, b]
    delta = np.abs(A[pre + "own/delta_cmd"][:last, b]).max(axis=1)
    d = np.abs(A[pre + "own/d_cmd/exact"][:last, b].astype(np.float64))
    d = np.where(d < floor, 0.0, d).max(axis=1)
    x = np.arange(last)
    ax.plot(x - 0.13, delta, "o", color=INK2, markersize=7.5, label="true (rerun)")
    ax.plot(x + 0.13, d, "s", color=ALIGN_COLOR[align], markersize=6.5, label="predicted by the gradient")
    ax.set_yscale("symlog", linthresh=1e-3, linscale=0.6)
    ax.set_ylim(-3e-4, 300)
    ax.set_yticks([0, 1e-2, 1, 100])
    ax.set_yticklabels(["0", "0.01", "1", "100"])
    ax.set_xticks(x)
    ax.set_xticklabels([ARROW[int(c)] for c in cmd], fontsize=10)
    ax.set_xlim(-0.6, n_steps + 5.2)
    ax.axvline(last - 0.5, color=INK2, linewidth=1.0, linestyle=(0, (2, 2)))
    ax.text(0.995, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=8, color=INK)


def plot_grad_commands(run: GradRun) -> Path:
    fig = plt.figure(figsize=(15.5, 14.6))
    top = fig.add_gridspec(1, 3, left=0.065, right=0.985, top=0.925, bottom=0.752, wspace=0.42)
    mid = fig.add_gridspec(1, 3, left=0.2, right=0.985, top=0.622, bottom=0.362, wspace=0.1)
    low = fig.add_gridspec(1, 3, left=0.065, right=0.985, top=0.282, bottom=0.095, wspace=0.26)
    fig.suptitle("v3-M2 gradient diagnostic, commands: does the answer loss, sent back through HPC, say which command "
                 "is right?\nNo PFC is trained: a fixed reader stands for the answer head; the commands are the "
                 f"scripted controller's, executed open loop. {len(run.seeds)} seeds; rules {', '.join(run.rules)}; "
                 "L = 2, 4, 8.", fontsize=11, fontweight="bold", x=0.012, y=0.985, ha="left")

    # (a) one episode per regime, step by step
    A = run.arrays(run.seeds[0])
    probe = "A2_L4" if "A2_L4/jump/cmd" in A.files else sorted(A.files)[0].split("/")[0]
    picks = [("jump", _pick_episode(A, probe, "jump", 0.0, np.inf), "task's walk: jump onto the next landmark, answer")]
    if "none" in run.aligns:
        picks += [("none", _pick_episode(A, probe, "none", 0.0, 0.05),
                   "no aligning jump, answer read 2 cells before\nthe landmark (its weight 0.97: a plateau)"),
                  ("none", _pick_episode(A, probe, "none", 0.2, np.inf),
                   "no aligning jump, answer read 3 cells before\nthe landmark (weight 0.56: the slope)")]
    picks = [p for p in picks if p[1] is not None]
    sub = top[0, :2].subgridspec(len(picks), 1, hspace=0.12)
    axes = [fig.add_subplot(sub[i]) for i in range(len(picks))]
    n_steps = max(int(A[f"{probe}/{a}/last_event"][b]) for a, b, _ in picks)
    for ax, (align, b, label) in zip(axes, picks):
        _episode_panel(ax, A, probe, align, run.floor, b, label, n_steps)
    axes[0].set_title(f"a  One episode each ({probe.replace('_', ', ')}: \"what comes after X\"): the largest change "
                      "of the answer loss (nats)\nwhen the command of one step is replaced by another")
    axes[0].legend(loc="upper left", fontsize=7.4, ncol=2, handletextpad=0.3, borderaxespad=0.2)
    axes[-1].set_xlabel("command executed at each step of the query  (J: jump to the cued item; arrows: one cell; "
                        "dotted line: the answer is read after this step)")
    note(axes[-1], "Expected: with the task's walk, a walking step changes nothing (the next jump lands on the landmark "
         "anyway). Found, not predicted: the jump's own gradient is 0 too (on a landmark the position match is at "
         "its maximum). Without the aligning jump every walking step changes the answer; the gradient is small on "
         "the plateau of a landmark's field.", y=-0.7, width=150)

    # (b) on which steps does the command matter
    ax = fig.add_subplot(top[0, 2])
    rows = [(a, sk) for a in run.aligns for sk in ("walk", "jump")]
    for i, (align, sk) in enumerate(rows):
        vals = run.pooled((align, "own", "cmd", sk, "exact"), "matters")
        m = float(np.mean([v for v in vals if v is not None]))
        ax.barh(i, m, height=0.56, color=ALIGN_COLOR[align], edgecolor=SURFACE, linewidth=1.0)
        ax.plot(vals, [i] * len(vals), "o", color=INK2, markersize=3.6, markeredgewidth=0.6, zorder=3)
        ax.text(m + 0.02, i, f"{m:.2f}", va="center", fontsize=7.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{ALIGN_SHORT[a]}\n{'walking steps' if sk == 'walk' else 'jump steps'}" for a, sk in rows],
                       fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel(f"share of steps whose command changes the answer loss")
    ax.set_title("b  Steps the answer can teach at all")
    ax.grid(axis="y", visible=False)
    note(ax, f"A change counts above {run.tau:g} nats. Expected: 0 for the task's walking steps (by construction).",
         y=-0.3, width=60)

    # (c) sign, pick, fix
    rows = [("jump", "jump", None, "task's walk · jump steps"), ("none", "walk", None, "no aligning jump · walking steps")]
    rows += [("none", "walk", r, f"      {r}") for r in run.rules]
    rows.append(("none", "jump", None, "no aligning jump · the first jump"))
    measures = [("sign", "own", "c  sign: the gradient has the sign of the true\nchange (own run; a gradient of 0 "
                                "counts as wrong)"),
                ("pick", "own", "d  pick: the gradient's choice is within 0.01 nats\nof the best option (own run; "
                                "black tick: by chance)"),
                ("fix", "wrong_cmd", "e  fix: after one wrong command, the gradient\nsays to take the controller's "
                                     "command again")]
    for j, (name, traj, title) in enumerate(measures):
        ax = fig.add_subplot(mid[0, j])
        for i, (align, sk, rule, _) in enumerate(rows):
            key = ((rule,) if rule else ()) + (align, traj, "cmd", sk, "exact")
            vals = run.pooled(key, name, by_rule=rule is not None)
            seeds_and_mean(ax, i, vals, ALIGN_COLOR[align] if rule is None else "#f3a583")
            if name == "pick":
                ch = [v for v in run.pooled(key, "chance", by_rule=rule is not None) if v is not None]
                if ch:
                    ax.plot([np.mean(ch)] * 2, [i - 0.32, i + 0.32], color=INK, linewidth=1.4)
            if name == "sign":
                dz = [v for v in run.pooled(key, "d_zero", by_rule=rule is not None) if v is not None]
                if dz and np.mean(dz) > 0.5:
                    ax.text(0.2, i, f"gradient is 0 on {np.mean(dz):.0%} of the alternatives", va="center",
                            fontsize=7.4, color=INK2)
        ax.axvline(run.line, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[3] for r in rows] if j == 0 else [""] * len(rows), fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.15)
        ax.set_title(title, fontsize=9.2)
        ax.grid(axis="y", visible=False)
    note(fig.axes[-3], f"Dots: seeds. Dashed: M2d's line, {run.line:g}. Reference, M2d (v1.2, a trained PFC in the loop): A4 start pick "
         "0.26-0.28 (chance 0.23); after a wrong command pick 0.42 / 0.33 on A2 / A3.", y=-0.08, width=200)

    # (f) by the steps to the next answer
    ax = fig.add_subplot(low[0, 0])
    gaps = sorted({g["gap"] for s in run.seeds for g in run.res[s]["gap_rows"] if g["align"] == "none"})

    def gap_mean(name):
        out = []
        for gap in gaps:
            per_seed = []
            for s in run.seeds:
                rows_g = [g for g in run.res[s]["gap_rows"] if g["align"] == "none" and g["gap"] == gap
                          and g.get(name) is not None and g.get("n_rows", 0) > 0]
                w = sum(g["n_rows"] for g in rows_g)
                if w:
                    per_seed.append(sum(g[name] * g["n_rows"] for g in rows_g) / w)
            out.append(np.mean(per_seed) if per_seed else np.nan)
        return out

    ax.plot(gaps, gap_mean("sign"), "-o", color=ORANGE, label="sign")
    ax.plot(gaps, gap_mean("pick"), "-s", color=AQUA, label="pick")
    ax.plot(gaps, gap_mean("chance"), "-", color=MUTED, linewidth=1.2, label="pick by chance")
    ax.axhline(run.line, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("steps from the command to the next answer it can change")
    ax.set_ylabel("share")
    ax.set_title("f  No aligning jump, walking steps: how far back\nfrom an answer the gradient still points right")
    ax.legend(loc="lower left", ncol=3)
    note(ax, "Expected: best next to the answer, lower further back. Measured: the lines.", y=-0.2, width=60)

    # (g) d against Delta
    ax = fig.add_subplot(low[0, 1])
    xs, ys, same = [], [], []
    for key in A.files:
        if not key.endswith("/none/own/delta_cmd"):
            continue
        pre = key[:-len("own/delta_cmd")]
        act = A[pre + "active"] & (A[pre + "cmd"] < STAY)
        delta = A[key][act]
        d = A[pre + "own/d_cmd/exact"][act].astype(np.float64)
        rel = np.abs(delta) > run.tau
        xs.append(np.abs(delta[rel]))
        ys.append(np.abs(d[rel]))
        same.append(np.sign(d[rel]) == np.sign(delta[rel]))
    if xs:
        x, y, ok = np.concatenate(xs), np.concatenate(ys), np.concatenate(same)
        pick = np.random.default_rng(0).permutation(len(x))[:6000]
        for flag, color, label in ((True, ORANGE, "same sign"), (False, INK2, "opposite sign")):
            sel = pick[ok[pick] == flag]
            ax.plot(x[sel], np.maximum(y[sel], 1e-4), "o", color=color, markersize=2.6, markeredgewidth=0, alpha=0.35,
                    label=f"{label} ({(ok == flag).mean():.0%})")
        lim = [1e-2, 1e2]
        ax.plot(lim, lim, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(1e-4, 3e2)
        leg = ax.legend(loc="lower right", markerscale=3)
        for h in leg.legend_handles:
            h.set_alpha(1.0)
    ax.set_xlabel("|true change| of the answer loss (nats)")
    ax.set_ylabel("|change predicted by the gradient|")
    ax.set_title(f"g  No aligning jump, walking steps (seed {run.seeds[0]}):\npredicted against true, one dot per "
                 "alternative")
    sz = size_ratios(run)
    if sz:
        (run.dir / "figures").mkdir(exist_ok=True)
        (run.dir / "figures" / "v3_m2_grad_sizes.json").write_text(json.dumps(sz, indent=1))
        note(ax, f"Dashed: predicted = true. |predicted| / |true| over all seeds: median {sz['q50']:.2f}, 10% below "
             f"{sz['q10']:.3f}, 10% above {sz['q90']:.1f}; {sz['below_0.1']:.0%} are below a tenth (the lower cloud: "
             "answers read on the plateau of a landmark's field).", y=-0.2, width=78)

    # (h) criteria
    ax = fig.add_subplot(low[0, 2])
    ax.axis("off")
    ax.set_title("h  Criteria on the exact gradient (M2d's line), per seed")
    names = list(run.res[run.seeds[0]]["criteria"])
    for i, n in enumerate(names):
        y = 0.95 - i * (0.92 / len(names))
        ax.text(0.0, y, n.replace(f" >= {run.line:g}", "").replace("jump:", "task's walk:").replace(
            "none:", "no aligning jump:"), fontsize=7.2, va="center", transform=ax.transAxes)
        for k, s in enumerate(run.seeds):
            ok = run.res[s]["criteria"][n]
            ax.text(0.78 + 0.085 * k, y, "pass" if ok else "FAIL", fontsize=7.0, va="center", ha="center",
                    transform=ax.transAxes, color=INK,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=GOOD if ok else BAD, alpha=0.28, linewidth=0))
    out = run.dir / "figures" / "v3_m2_grad_commands.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_grad_cues(run: GradRun) -> Path:
    fig = plt.figure(figsize=(15.5, 9.8))
    gs = fig.add_gridspec(2, 3, left=0.16, right=0.985, top=0.9, bottom=0.17, hspace=0.66, wspace=0.26)
    fig.suptitle("v3-M2 gradient diagnostic, cues and the backward-only soft gains (the forward pass is unchanged; the "
                 "backward pass uses the same softmax at a lower gain)", fontsize=11, fontweight="bold", x=0.012,
                 y=0.975, ha="left")
    bxs = [b for b in run.cfg["betas_x"]]
    bhs = [b for b in run.cfg["betas_h"]]
    key_of = lambda bx, bh: "_".join(([] if bx is None else [f"bx{bx:g}"]) + ([] if bh is None else [f"bh{bh:g}"])) \
        or "exact"
    x_lab = ["50\n(forward)" if b is None else f"{b:g}" for b in bxs]
    h_lab = lambda bh: "position gain 16 (forward)" if bh is None else f"position gain {bh:g} in the backward pass"

    # (a) the true effect against the gradient, exact
    ax = fig.add_subplot(gs[0, 0])
    y = 0
    ticks, labels = [], []
    for align in run.aligns:
        m = [v for v in run.pooled((align, "own", "cue", "jump", "exact"), "matters") if v is not None]
        dz = [v for v in run.pooled((align, "own", "cue", "jump", "exact"), "d_zero") if v is not None]
        for val, lab, color in ((np.mean(m), "jumps whose cue changes the answer", INK2),
                                (1 - np.mean(dz), "alternatives with a gradient ≠ 0", ALIGN_COLOR[align])):
            ax.barh(y, val, height=0.56, color=color, edgecolor=SURFACE, linewidth=1.0)
            ax.text(val + 0.02, y, f"{val:.2f}", va="center", fontsize=7.6)
            ticks.append(y)
            labels.append(f"{ALIGN_SHORT[align]}\n{lab}")
            y += 1
        y += 0.4
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("share")
    ax.set_title("a  Cues, exact gradient: the cue decides\nthe answer, and its gradient is 0")
    ax.grid(axis="y", visible=False)
    note(ax, "Expected (v3-M0): the query by content is saturated (gain 50), so the gradient through a jump is 0.",
         y=-0.22, width=64)

    # (b, c) fix at a wrong cue; (d, e) sign on the own run
    for row, (name, traj, what) in enumerate((("fix", "wrong_cue", "fix: after one wrong cue,\nthe gradient "
                                                                  "recommends the controller's cue"),
                                              ("sign", "own", "sign on the own run\n(0.5 = a coin; d = 0 counts as "
                                                              "wrong)"))):
        for col, align in enumerate(run.aligns[:2]):
            ax = fig.add_subplot(gs[row, col + 1]) if row == 0 else fig.add_subplot(gs[1, col])
            for bh, color in zip(bhs, ORDINAL[::-1]):
                vals = [np.mean([v if v is not None else 0.0 for v in
                                 run.pooled((align, traj, "cue", "jump", key_of(bx, bh)), name)]) for bx in bxs]
                ax.plot(range(len(bxs)), vals, "-o", color=color, label=h_lab(bh))
            ch = [v for v in run.pooled((align, traj, "cue", "jump", "exact"), "chance") if v is not None]
            if name == "fix" and ch:
                ax.axhline(np.mean(ch), color=MUTED, linewidth=1.2)
                ax.text(-0.15, np.mean(ch) - 0.02, "a random cue of the route", ha="left", va="top", fontsize=7.4,
                        color=INK2)
            ax.axhline(run.line, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
            ax.set_xticks(range(len(bxs)))
            ax.set_xticklabels(x_lab)
            ax.set_ylim(-0.08, 1.05)
            ax.set_xlabel("gain of the query by content (the jump) in the backward pass")
            ax.set_ylabel("share")
            ax.set_title(f"{'bc'[col] if row == 0 else 'de'[col]}  {ALIGN_SHORT[align]}, {what}", fontsize=9.3)
            if row == 0 and col == 0:
                ax.legend(loc="center left", fontsize=7.4)
    note(fig.axes[-1], "Expected: a softer backward gain gives the cue a gradient but no direction: two landmarks 8 "
         "cells apart share no active place cell, so the gradient cannot see what is stored elsewhere.", y=-0.4,
         width=80)

    # (f) commands under the backward gains of the query by position
    ax = fig.add_subplot(gs[1, 2])
    groups = [("sign", "own", "sign"), ("pick", "own", "pick"), ("fix", "wrong_cmd", "fix")]
    for gi, (name, traj, lab) in enumerate(groups):
        for bi, (bh, color) in enumerate(zip(bhs, ORDINAL[::-1])):
            vals = [v for v in run.pooled(("none", traj, "cmd", "walk", key_of(None, bh)), name) if v is not None]
            if not vals:
                continue
            xpos = gi + (bi - 1) * 0.26
            ax.bar(xpos, np.mean(vals), width=0.24, color=color, edgecolor=SURFACE, linewidth=1.0,
                   label=h_lab(bh) if gi == 0 else None)
            ax.plot([xpos] * len(vals), vals, "o", color=INK2, markersize=3.4, markeredgewidth=0.5, zorder=3)
            ax.text(xpos, np.mean(vals) + 0.035, f"{np.mean(vals):.2f}", ha="center", fontsize=6.8)
    ax.axhline(run.line, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[2] for g in groups])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("share")
    ax.set_title("f  Commands, no aligning jump, walking steps:\na softer backward gain of the query by position")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7.2)
    ax.grid(axis="x", visible=False)
    out = run.dir / "figures" / "v3_m2_grad_cues.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


# ---- exit 1 ---------------------------------------------------------------------------------------------------------

def plot_exit1(run_dir: Path, control_dir: Path | None = None) -> Path:
    raw = json.loads((run_dir / "results.json").read_text())
    prm, per, stats = raw["exit1"], raw["summary"]["per"], raw["format_stats"]
    seeds = raw["summary"]["learned_seeds"]
    targets, formats, line = prm["targets"], prm["formats"], prm["pass_acc"]
    maps = np.load(run_dir / "r_maps.npz")
    ctl = None if control_dir is None else json.loads((control_dir / "results.json").read_text())
    t_name = {"cells": "two cells ≤ 8 apart (v3-M0's question)", "sites": "two landmark sites (the tasks' geometry)",
              "shifts": "control: b's displacements, any two cells"}
    t_color = {"cells": BLUE, "sites": AQUA, "shifts": ORANGE}
    fig = plt.figure(figsize=(15.5, 10.6))
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.985, top=0.875, bottom=0.115, hspace=0.62, wspace=0.22)
    fig.suptitle("v3-M2 exit 1 (r = P_r h): P_r pretrained on the whole square and frozen; a reader that has seen only "
                 "the training half names displacements in the test half.\nReaders are MLPs (PFC's stand-in); "
                 f"{len(seeds)} P_r seeds, {prm['readers_per']} readers each.", fontsize=11, fontweight="bold", x=0.012,
                 y=0.975, ha="left")

    def dots(ax, x, e, color):
        ax.plot([x] * len(e["test"]), e["test"], "o", color=color, markersize=6, zorder=3)
        if e["ceiling_test"] is not None:
            ax.plot([x - 0.3, x + 0.3], [e["ceiling_test"]] * 2, color=INK, linewidth=1.4, zorder=2)

    def seed_panel(ax, letter, target, per_t, seeds_t, n_carry):
        for sd in seeds_t:
            e = per_t.get(f"learned|{sd}|{target}")
            if e:
                dots(ax, sd, e, t_color[target] if e["carries"] else BAD)
        ax.axhline(line, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.set_xticks(seeds_t)
        ax.set_ylim(-0.03, 1.06)
        ax.set_xlabel("P_r seed  (0-4: saved by v3-M0; 5-9: pretrained here the same way)")
        ax.set_ylabel("displacements named right, test half")
        ax.set_title(f"{letter}  {t_name[target]}:\n{n_carry} of {len(seeds_t)} P_r carry over (every reader ≥ "
                     f"{line:g})")
        ax.legend(handles=[Line2D([], [], marker="o", linestyle="", color=t_color[target],
                                  label="reader; its P_r carries over"),
                           Line2D([], [], marker="o", linestyle="", color=BAD, label="reader; it does not"),
                           Line2D([], [], color=INK, linewidth=1.4, label="ceiling reader (saw both halves)")],
                  loc="upper left", bbox_to_anchor=(-0.04, -0.17), ncol=3, fontsize=7.0, columnspacing=0.6,
                  handletextpad=0.2, handlelength=1.0)

    # (a, b) learned P_r per seed and target; (c) the control, if it was run
    for col, target in enumerate(targets[:2]):
        seed_panel(fig.add_subplot(gs[0, col]), "ab"[col], target, per, seeds, raw["summary"]["n_carry"].get(target, 0))
    note(fig.axes[0], "Expected: unknown (v3-M0: 3 of 5 carried over on the first question; the sites were not asked).",
         y=-0.3, width=95)
    ax = fig.add_subplot(gs[0, 2])
    if ctl is not None:
        ct = ctl["exit1"]["targets"][0]
        seed_panel(ax, "c", ct, ctl["summary"]["per"], ctl["summary"]["learned_seeds"],
                   ctl["summary"]["n_carry"].get(ct, 0))
        note(ax, "Same displacements as b (whole sites, up to 3 along x and 7 along y), but the reader is trained on "
             "every cell of the training half instead of its 32 sites.", y=-0.3, width=78)
    else:
        ax.axis("off")

    # (d) fixed formats
    ax = fig.add_subplot(gs[1, 0])
    xt, xl = [], []
    for i, f in enumerate(formats):
        for j, target in enumerate(targets):
            e = per.get(f"{f}|0|{target}")
            x = i * (len(targets) + 0.6) + j
            if e:
                dots(ax, x, e, t_color[target] if e["carries"] else BAD)
            xt.append(x)
            xl.append(f"{f}\n{target}")
    ax.axhline(line, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylim(-0.03, 1.06)
    ax.set_ylabel("displacements named right, test half")
    fit = ", ".join(f"{f}: {stats[f'{f}|0'].get('fit_r2', float('nan')):.3f}" for f in formats if f"{f}|0" in stats)
    ax.set_title("d  Two fixed formats of r, measured only (not adopted):\nlinear = (x, y); periodic = cos / sin, "
                 "periods ≤ 24 cells")
    note(ax, f"R² of the ridge fit of each format from h: {fit}. Black bar: ceiling reader.", y=-0.2, width=80)

    # (e) format of r against the carry-over
    ax = fig.add_subplot(gs[1, 1])
    for target, marker in zip(targets, ("o", "s")):
        for s in seeds:
            e, st = per.get(f"learned|{s}|{target}"), stats.get(f"learned|{s}")
            if e and st:
                ax.plot(st["new_codes"], e["test_min"], marker, color=t_color[target], markersize=7)
                if target == targets[0]:
                    ax.text(st["new_codes"], e["test_min"] + 0.035, str(s), ha="center", fontsize=7.2, color=INK2)
        for f in formats:
            e, st = per.get(f"{f}|0|{target}"), stats.get(f"{f}|0")
            if e and st:
                ax.plot(st["new_codes"], e["test_min"], marker, color=SURFACE, markeredgecolor=INK, markersize=7,
                        markeredgewidth=1.3)
                if target == targets[0]:
                    ax.text(st["new_codes"], e["test_min"] - 0.06, f, ha="center", fontsize=7.2, color=INK2)
    ax.axhline(line, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xticks([0, 1, 2, 3, 5, 10, 20])
    ax.set_xticklabels(["0", "1", "2", "3", "5", "10", "20"])
    ax.set_ylim(-0.03, 1.1)
    ax.set_xlabel("new_codes: how far the test half's r is from anything in the\ntraining half (in cells' worth of "
                  "change of r)")
    ax.set_ylabel("worst reader, test half")
    ax.set_title("e  Does the test half show the reader new codes?")
    ax.legend(handles=[Line2D([], [], marker=m, linestyle="", color=t_color[t], label=f"learned P_r, {t}")
                       for t, m in zip(targets, ("o", "s"))]
              + [Line2D([], [], marker="o", linestyle="", color=SURFACE, markeredgecolor=INK, label="fixed format")],
              loc="lower left", fontsize=7.4)
    note(ax, "Numbers: P_r seed. Guess to test: a P_r carries over when the test half shows the reader no new codes.",
         y=-0.24, width=80)

    # (f) r along x for the best and the worst learned seed
    sub = gs[1, 2].subgridspec(2, 1, hspace=0.1)
    have = [s for s in seeds if f"learned|{s}|{targets[0]}" in per and f"learned_{s}" in maps.files]
    if have:
        order = sorted(have, key=lambda s: per[f"learned|{s}|{targets[0]}"]["test_min"])
        split = prm["cells_regions"]["train"][1]
        for i, (s, lab) in enumerate(((order[-1], "carries over best"), (order[0], "carries over worst"))):
            ax = fig.add_subplot(sub[i])
            R = maps[f"learned_{s}"]
            line_x = R[:, R.shape[1] // 2, :]
            comp = np.argsort(line_x.var(axis=0))[::-1][:3]
            for c, color in zip(comp, (BLUE, ORANGE, AQUA)):
                ax.plot(np.arange(R.shape[0]), line_x[:, c], color=color, linewidth=1.6)
            ax.axvline(split - 0.5, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
            acc = per[f"learned|{s}|{targets[0]}"]["test_min"]
            ax.text(0.01, 0.97, f"P_r seed {s}: {lab} ({acc:.2f})", transform=ax.transAxes, va="top", fontsize=8)
            ax.set_ylabel("r", fontsize=8)
            if i == 0:
                ax.set_title("f  r along x (y = 30), its 3 most varying components;\ntraining half | test half")
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("x (cells)")
    out = run_dir / "figures" / "v3_m2_exit1.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grad", type=Path, help="run directory of scripts.v3_m2_grad_diag")
    ap.add_argument("--exit1", type=Path, help="run directory of scripts.v3_m2_exit1")
    ap.add_argument("--exit1-control", type=Path, help="run directory of scripts.v3_m2_exit1 --targets shifts")
    args = ap.parse_args()
    if args.grad is None and args.exit1 is None:
        ap.error("give --grad and / or --exit1")
    if args.grad is not None:
        run = GradRun(args.grad)
        for path in (plot_grad_commands(run), plot_grad_cues(run)):
            print(path)
    if args.exit1 is not None:
        print(plot_exit1(args.exit1, args.exit1_control))


if __name__ == "__main__":
    main()
