"""Figures and a summary table for the M2d gradient diagnostic (reads summary.json and arrays/ of
scripts/v11_m2d_grad_diag.py runs; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_plot_m2d --runs <run dirs> [--out <dir>]

Probes are pooled over L into five sets (A4 at its start; A2 and A3 on PFC's own run and perturbed); rates are
weighted by the number of probe rows (pick) or alternatives (sign) of each L. Backward betas on the x axis are the
pairs (beta_clean_bwd, beta_wta) = (1, 1), (3, 3), (10, 10), (20, 20) and the default (20, 30).

Writes into --out (default <first run>/figures/):
    m2d_pick.png       does the surrogate pick the right command / cue (closed and open), against chance and against
                       the secant reference (HPC exact, PFC linearized; no beta; not a strict bound)
    m2d_sign.png       sign agreement of d and Delta
    m2d_paths.png      d_open split by readout (x_rec, r, n): sign agreement where the path's d is not 0, and size
    m2d_scatter.png    d against Delta for commands (closed), default betas and beta 1
    m2d_magnitude.png  answer-loss gradient norms on W_cmd, U_c, GRU W_ih per beta; the imitation loss for reference
    m2d_a4.png         what PFC does on A4 at its start: commands per query step, the first jump's cue
    m2d_report.txt     the numbers behind the figures, per probe set and seed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.v11_plot_m2b import GRID, MUTED, SERIES, SURFACE, TEXT, TEXT_2, _legend, style  # noqa: E402

SETS = ("A4", "A2 own", "A2 perturbed", "A3 own", "A3 perturbed")
SET_TITLE = {"A4": "A4 at its start (W_y untrained)", "A2 own": "A2, PFC's own run", "A2 perturbed": "A2, one wrong command",
             "A3 own": "A3, PFC's own run", "A3 perturbed": "A3, one wrong command"}
PAIRS = ((1, 1), (3, 3), (10, 10), (20, 20), (20, 30))
PAIR_LABEL = ["1", "3", "10", "20", "20/30\ndefault"]
KIND_LABEL = {"cmd": "command", "cue": "cue"}
PATHS = ("x_rec", "r", "n")
CRITERION = 0.8


def probe_set(row) -> str:
    return row["rule"] if row["rule"] == "A4" else f"{row['rule']} {'perturbed' if row['perturb'] else 'own'}"


def key(mode: str, bc, bw, path: str | None = None) -> str:
    m = mode if path is None else f"{mode}[{path}]"
    return f"{m}_bc{bc:g}_bw{bw:g}"


def load(run_dirs) -> list[dict]:
    out = []
    for d in run_dirs:
        for r in json.loads((Path(d) / "summary.json").read_text()):
            out.append({**r, "dir": Path(d)})
    return out


def pooled(rows, seed, pset, variant, kind, metric, weight) -> float:
    """Rate over the L of a probe set, weighted by `weight` (n_rows or n_alts); nan if no rows."""
    sel = [r for r in rows if r["seed"] == seed and probe_set(r) == pset and r["variant"] == variant
           and r["kind"] == kind and r.get(metric) is not None and r.get(weight, 0) > 0]
    w = np.array([r[weight] for r in sel], dtype=float)
    return float((np.array([r[metric] for r in sel]) * w).sum() / w.sum()) if len(sel) else np.nan


def curves(rows, seeds, pset, mode, kind, metric, weight, path=None) -> np.ndarray:
    """(seeds, pairs) of a pooled rate."""
    return np.array([[pooled(rows, s, pset, key(mode, bc, bw, path), kind, metric, weight) for bc, bw in PAIRS]
                     for s in seeds])


def flat(rows, seeds, pset, variant, kind, metric, weight) -> np.ndarray:
    """(seeds,) of a pooled rate of a variant without betas (the secant reference)."""
    return np.array([pooled(rows, s, pset, variant, kind, metric, weight) for s in seeds])


def _seed_line(ax, x, Y, color, ls, label, dots=True):
    ax.plot(x, np.nanmean(Y, axis=0), color=color, lw=2, ls=ls, label=label, marker="o", ms=5, mec=SURFACE, mew=1)
    if dots:
        for y in Y:
            ax.plot(x, y, ls="none", marker="o", ms=3.5, color=color, alpha=0.45)


def _xaxis(ax):
    ax.set_xticks(range(len(PAIRS)))
    ax.set_xticklabels(PAIR_LABEL, fontsize=8.5)


def plot_rate(rows, seeds, metric, chance_metric, weight, ylabel, title, out: Path, criterion=True):
    fig, axes = plt.subplots(2, len(SETS), figsize=(19, 7.6), facecolor=SURFACE, sharey=True)
    x = np.arange(len(PAIRS))
    for i, kind in enumerate(("cmd", "cue")):
        for j, pset in enumerate(SETS):
            ax = axes[i, j]
            _seed_line(ax, x, curves(rows, seeds, pset, "closed", kind, metric, weight), SERIES[0], "-",
                       "closed (what training uses)")
            _seed_line(ax, x, curves(rows, seeds, pset, "open", kind, metric, weight), SERIES[1], "--",
                       "open (later choices fixed)")
            sec = np.nanmean(flat(rows, seeds, pset, "secant", kind, metric, weight))
            ax.plot(x, np.full(len(x), sec), color=SERIES[2], lw=2, ls="-.",
                    label="reference: HPC exact, PFC linearized (open)")
            if chance_metric is not None:
                ch = np.nanmean(curves(rows, seeds, pset, "closed", kind, chance_metric, weight), axis=0)
                ax.plot(x, ch, color=MUTED, lw=1.4, ls=":", label="random choice")
            else:
                ax.axhline(0.5, color=MUTED, lw=1.4, ls=":", label="coin flip")
            if criterion:
                ax.axhline(CRITERION, color=TEXT_2, lw=0.9, ls=(0, (6, 3)), label=f"criterion {CRITERION}")
            ax.set_ylim(-0.02, 1.02)
            _xaxis(ax)
            style(ax, "backward beta (clean / WTA)" if i == 1 else "", ylabel if j == 0 else "",
                  f"{SET_TITLE[pset]}\n{KIND_LABEL[kind]}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9.5, labelcolor=TEXT_2)
    fig.suptitle(title, color=TEXT, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_paths(rows, seeds, out: Path):
    fig, axes = plt.subplots(3, len(SETS), figsize=(19, 10.5), facecolor=SURFACE)
    x = np.arange(len(PAIRS))
    labels = {None: "all three (open)", "x_rec": "x_rec (through clean)", "r": "r = P_r h (exit 1)", "n": "mismatch n"}
    for j, pset in enumerate(SETS):
        for i, kind in enumerate(("cmd", "cue")):
            ax = axes[i, j]
            for c, path in enumerate((None,) + PATHS):
                Y = curves(rows, seeds, pset, "open", kind, "sign_nz", "n_nz", path)
                _seed_line(ax, x, Y, SERIES[c], "-" if path else "--", labels[path], dots=False)
            ax.axhline(0.5, color=MUTED, lw=1.4, ls=":", label="coin flip")
            ax.set_ylim(-0.02, 1.02)
            _xaxis(ax)
            style(ax, "", "sign agreement (d != 0)" if j == 0 else "", f"{SET_TITLE[pset]}\n{KIND_LABEL[kind]}")
        ax = axes[2, j]
        for c, path in enumerate((None,) + PATHS):
            Y = curves(rows, seeds, pset, "open", "cmd", "median_abs_d", "n_alts", path)
            _seed_line(ax, x, Y, SERIES[c], "-" if path else "--", labels[path], dots=False)
        dl = np.nanmean(curves(rows, seeds, pset, "open", "cmd", "median_abs_delta", "n_alts"), axis=0)
        ax.plot(x, dl, color=TEXT_2, lw=1.2, ls=(0, (6, 3)), label="|Delta| (true change)")
        ax.set_yscale("log")
        _xaxis(ax)
        style(ax, "backward beta (clean / WTA)", "median |d|, commands" if j == 0 else "",
              f"{SET_TITLE[pset]}\nsize of d (commands)")
    _legend(axes[0, 0], loc="lower left")
    _legend(axes[2, 0], loc="lower left")
    fig.suptitle("d_open split by the readout through which the change reaches PFC (sign agreement with Delta_open, "
                 "over alternatives where that path's d is not 0)",
                 color=TEXT, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def _arrays(runs, pset):
    for run in runs:
        for f in sorted((run["dir"] / "arrays").glob(f"s{run['seed']}_*.npz")):
            name = f.stem.split("_", 1)[1]
            rule, perturb = name.split("_")[0], name.endswith("_perturb")
            ps = rule if rule == "A4" else f"{rule} {'perturbed' if perturb else 'own'}"
            if ps == pset:
                yield np.load(f)


def plot_scatter(runs, out: Path, tau: float):
    sets = ("A4", "A2 perturbed", "A3 perturbed")
    fig, axes = plt.subplots(2, len(sets), figsize=(15, 9.5), facecolor=SURFACE)
    for i, (bc, bw) in enumerate(((20, 30), (1, 1))):
        for j, pset in enumerate(sets):
            ax = axes[i, j]
            ds, dl = [], []
            for a in _arrays(runs, pset):
                d, delta = a[f"d_{key('closed', bc, bw)}_cmd"], a["delta_closed_cmd"]
                alts = np.broadcast_to(a["alts_cmd"], d.shape)
                keep = (alts != a["fact_cmd"][..., None]) & (np.abs(delta) > tau)
                ds.append(d[keep])
                dl.append(delta[keep])
            ds, dl = np.concatenate(ds), np.concatenate(dl)
            agree = np.sign(ds) == np.sign(dl)
            for m, c, lab in ((agree, SERIES[0], "same sign"), (~agree, SERIES[1], "opposite sign")):
                ax.scatter(dl[m], ds[m], s=6, color=c, alpha=0.35, lw=0, label=f"{lab} ({m.mean():.2f})")
            ax.set_xscale("symlog", linthresh=0.01)
            ax.set_yscale("symlog", linthresh=1e-3)
            ax.axhline(0, color=MUTED, lw=0.8)
            ax.axvline(0, color=MUTED, lw=0.8)
            style(ax, "Delta (true change of the answer loss)", "d (predicted by the gradient)",
                  f"{SET_TITLE[pset]}\ncommands, backward beta {bc}/{bw}")
            _legend(ax, loc="upper left", markerscale=3)
    fig.suptitle(f"Every changed command with |Delta| > {tau} (3 seeds, every L)", color=TEXT, fontsize=13, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_magnitude(results, out: Path):
    params = ("pfc.W_cmd.weight", "pfc.U_c.weight", "pfc.gru.weight_ih")
    title = {"pfc.W_cmd.weight": "W_cmd (command head)", "pfc.U_c.weight": "U_c (cue head)",
             "pfc.gru.weight_ih": "GRU W_ih"}
    fig, axes = plt.subplots(1, len(params) + 1, figsize=(19, 4.8), facecolor=SURFACE)
    x = np.arange(len(PAIRS))
    for c, pset in enumerate(SETS):
        for i, p in enumerate(params):
            Y, A = [], []
            for r in results:
                for probe, nm in r["param_norms"].items():
                    rule = probe.split("_")[0]
                    ps = rule if rule == "A4" else f"{rule} {'perturbed' if probe.endswith('perturb') else 'own'}"
                    if ps != pset:
                        continue
                    Y.append([nm[key("closed", bc, bw)][p] for bc, bw in PAIRS])
                    A.append(nm["aux"][p])
            ax = axes[i]
            ax.plot(x, np.mean(Y, axis=0), color=SERIES[c], lw=2, marker="o", ms=5, mec=SURFACE, label=pset)
            ax.axhline(np.mean(A), color=SERIES[c], lw=1, ls=":")
        ax_p = axes[-1]
        med = [r["behavior"][pb]["p_cmd_executed_median"] for r in results for pb in r["behavior"]
               if (pb.split("_")[0] if pb.startswith("A4") else
                   f"{pb.split('_')[0]} {'perturbed' if pb.endswith('perturb') else 'own'}") == pset]
        ax_p.bar(c, np.median(med), color=SERIES[c], width=0.6)
    for i, p in enumerate(params):
        ax = axes[i]
        ax.set_yscale("log")
        _xaxis(ax)
        style(ax, "backward beta (clean / WTA)", "gradient norm (batch-mean answer CE)" if i == 0 else "",
              f"{title[p]} (dotted: imitation loss of training)")
    _legend(axes[0], loc="lower left")
    ax_p = axes[-1]
    ax_p.set_xticks(range(len(SETS)))
    ax_p.set_xticklabels([s.replace(" ", "\n") for s in SETS], fontsize=8.5)
    ax_p.set_ylim(0, 1.02)
    style(ax_p, "", "median softmax p of the executed command", "how peaked PFC's command choice is")
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_a4(results, out: Path):
    a4 = sorted({p for r in results for p in r["behavior"] if p.startswith("A4")}, key=lambda s: int(s.split("L")[1]))
    groups = (("+x", (0,)), ("-x", (1,)), ("+y / -y", (2, 3)), ("stay", (4,)), ("jump", (5,)))
    fig, axes = plt.subplots(2, len(a4), figsize=(4.8 * len(a4), 8), facecolor=SURFACE)
    for j, probe in enumerate(a4):
        counts = np.sum([np.array(r["behavior"][probe]["cmd_counts"]) for r in results], axis=0)
        frac = counts / counts.sum(axis=1, keepdims=True)
        ax = axes[0, j]
        bottom = np.zeros(len(frac))
        for c, (name, idx) in enumerate(groups):
            v = frac[:, list(idx)].sum(axis=1)
            ax.bar(np.arange(len(frac)), v, bottom=bottom, color=SERIES[c], width=0.8, label=name,
                   edgecolor=SURFACE, linewidth=1)
            bottom += v
        ax.set_ylim(0, 1)
        style(ax, "query step", "fraction of episodes" if j == 0 else "", f"{probe}: command per step (3 seeds)")
        ax = axes[1, j]
        cue = {}
        for r in results:
            for k, v in r["behavior"][probe]["first_jump_cue"].items():
                cue[k] = cue.get(k, 0) + v
        names = [k for k in ("X", "Y", "BEGIN", "END", "not in sequence", "none") if k in cue]
        tot = sum(cue.values())
        ax.barh(np.arange(len(names)), [cue[k] / tot for k in names], color=SERIES[0], height=0.6)
        ax.set_yticks(np.arange(len(names)))
        ax.set_yticklabels([f"{k}" for k in names])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        acc = np.mean([r["behavior"][probe]["correct"] for r in results])
        style(ax, "fraction of episodes", "", f"{probe}: cue of the first jump (accuracy {acc:.2f})")
    _legend(axes[0, 0], loc="upper right")
    fig.suptitle("What the M2c PFC does on A4 before any A4 training (rule token never seen, W_y untrained)",
                 color=TEXT, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def report(rows, results, seeds, out: Path):
    lines = ["M2d gradient diagnostic: rates pooled over L (weighted), per probe set; seeds " + str(seeds), ""]
    for kind in ("cmd", "cue"):
        for metric, chance, weight in (("pick", "chance", "n_rows"), ("sign", None, "n_alts"),
                                       ("pick_better", "chance_better", "n_better")):
            lines.append(f"{KIND_LABEL[kind]}, {metric} (closed / open; chance in brackets), mean over seeds:")
            lines.append("  set            " + "  ".join(f"{lab.replace(chr(10), ' '):>16s}" for lab in PAIR_LABEL))
            for pset in SETS:
                c = np.nanmean(curves(rows, seeds, pset, "closed", kind, metric, weight), axis=0)
                o = np.nanmean(curves(rows, seeds, pset, "open", kind, metric, weight), axis=0)
                ch = (np.nanmean(curves(rows, seeds, pset, "closed", kind, chance, weight), axis=0)
                      if chance else np.full(len(PAIRS), 0.5))
                lines.append(f"  {pset:14s} " + "  ".join(f"{a:.2f}/{b:.2f} ({h:.2f})" for a, b, h in zip(c, o, ch)))
            lines.append("")
    lines.append("open d by readout, sign agreement where d != 0 (commands / cues) [fraction of d = 0, cmd / cue], "
                 "mean over seeds:")
    for pset in SETS:
        for path in (None,) + PATHS:
            cm = np.nanmean(curves(rows, seeds, pset, "open", "cmd", "sign_nz", "n_nz", path), axis=0)
            cu = np.nanmean(curves(rows, seeds, pset, "open", "cue", "sign_nz", "n_nz", path), axis=0)
            zc = np.nanmean(curves(rows, seeds, pset, "open", "cmd", "frac_d_zero", "n_alts", path), axis=0)
            zu = np.nanmean(curves(rows, seeds, pset, "open", "cue", "frac_d_zero", "n_alts", path), axis=0)
            lines.append(f"  {pset:14s} {str(path or 'all'):6s} " + "  ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(cm, cu))
                         + f"   [{zc[0]:.2f}/{zu[0]:.2f}]")
    lines.append("")
    lines.append("secant reference (HPC exact, PFC linearized at the factual readouts; compared with Delta_open; "
                 "not a strict bound), mean over seeds:")
    for pset in SETS:
        for kind in ("cmd", "cue"):
            cells = []
            for path in (None,) + PATHS:
                v = "secant" if path is None else f"secant[{path}]"
                pk = np.nanmean(flat(rows, seeds, pset, v, kind, "pick", "n_rows"))
                ch = np.nanmean(flat(rows, seeds, pset, v, kind, "chance", "n_rows"))
                sg = np.nanmean(flat(rows, seeds, pset, v, kind, "sign_nz", "n_nz"))
                pb = np.nanmean(flat(rows, seeds, pset, v, kind, "pick_better", "n_better"))
                cells.append(f"{path or 'all'}: pick {pk:.2f} (chance {ch:.2f}), better {pb:.2f}, sign {sg:.2f}")
            lines.append(f"  {pset:14s} {kind}: " + "; ".join(cells))
    lines.append("")
    lines.append("oracle agreement (commands, closed): recommendation of d is the oracle's command / best Delta is it")
    for pset in SETS:
        od = np.nanmean(curves(rows, seeds, pset, "closed", "cmd", "oracle_d", "n_rows"), axis=0)
        ol = np.nanmean(curves(rows, seeds, pset, "closed", "cmd", "oracle_delta", "n_rows"), axis=0)
        off = np.nanmean(curves(rows, seeds, pset, "closed", "cmd", "oracle_d_off", "n_off_oracle"), axis=0)
        offl = np.nanmean(curves(rows, seeds, pset, "closed", "cmd", "oracle_delta_off", "n_off_oracle"), axis=0)
        lines.append(f"  {pset:14s} all rows d {np.round(od, 2)} Delta {np.round(ol, 2)}; "
                     f"rows where PFC is off the oracle: d {np.round(off, 2)} Delta {np.round(offl, 2)}")
    lines.append("")
    lines.append("rows and alternatives per probe (seed 0), closed default:")
    for r in rows:
        if r["seed"] == seeds[0] and r["variant"] == key("closed", 20, 30):
            lines.append(f"  {r['probe']:16s} {r['kind']}: rows {r['n_rows']}, alternatives {r['n_alts']}, "
                         f"better exists {r.get('n_better')}, median |Delta| {r.get('median_abs_delta', np.nan):.3g}, "
                         f"median |d| {r.get('median_abs_d', np.nan):.3g}")
    lines.append("")
    lines.append("accuracy and behaviour per probe and seed:")
    for res in results:
        for probe, b in res["behavior"].items():
            lines.append(f"  seed {res['seed']} {probe:16s} accuracy {b['correct']:.3f}, median p(executed command) "
                         f"{b['p_cmd_executed_median']:.3f}, first jump cue {b['first_jump_cue']}")
    out.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tau", type=float, default=0.01)
    args = ap.parse_args()
    results = load(args.runs)
    rows = [x for r in results for x in r["rows"]]
    seeds = sorted({r["seed"] for r in results})
    out = Path(args.out) if args.out else Path(args.runs[0]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot_rate(rows, seeds, "pick", "chance", "n_rows", "picks the right choice",
              "Does the gradient pick the alternative that really lowers the answer loss (or keep the executed one "
              "when none does)?", out / "m2d_pick.png")
    plot_rate(rows, seeds, "sign", None, "n_alts", "sign agreement",
              "Does d have the sign of the true change Delta (alternatives with |Delta| > 0.01)?", out / "m2d_sign.png")
    plot_paths(rows, seeds, out / "m2d_paths.png")
    plot_scatter(results, out / "m2d_scatter.png", args.tau)
    plot_magnitude(results, out / "m2d_magnitude.png")
    plot_a4(results, out / "m2d_a4.png")
    report(rows, results, seeds, out / "m2d_report.txt")
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
