"""Figures for T1's first form with the I-query interface (reads summary.json / outputs.npz / train_log.jsonl; no
simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_t1_query --check-dirs <1D check dir> [<2D check dir>] [--out DIR]

No-training check (scripts/t1_query_check.py; figures go to <first check dir>/figures/):
    t1_query_check.png    one row per room, mean over seeds (bars = sd). (a) full-rank hand-set address query vs beta
                          (the target's score): attention on the target (mean; dashed: min over slots) and the answer
                          of a matched filter on the soft read; (b) rank-r hand-set query B B^T g_target: share of the
                          slots it can select (argmax), B = random orthonormal (mean, bars = sd over draws and seeds),
                          the keys' top principal directions, and the cos / sin of the largest modules' phases;
                          (c) the scripted policy through the rollout: answer right per condition (bars) and answer =
                          the start's item (orange dots)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.plot_t1_handset import AQUA, BLUE, MUTED, ORANGE, TEXT, TEXT_2, axis_labels, style, title  # noqa: E402
from scripts.plot_t1_seek import legend  # noqa: E402

# scripted conditions in display order, with labels
SCRIPTED = [("teacher", "teacher (correct slots)"), ("closed", "closed, soft"), ("closed_hard", "closed, hard"),
            ("new_room", "closed, new room"), ("fourier", "rank {r} query (cos / sin)"),
            ("cut_readback", "cut item readback"), ("cut_address", "cut address readback"),
            ("cut_query", "query = 0"), ("freeze_query", "memory ignores query"),
            ("keys_item", "content-only keys")]


def _seeds(s: dict) -> list[dict]:
    return [s["per_seed"][k] for k in sorted(s["per_seed"], key=int)]


def _ms(vals) -> tuple[float, float]:
    v = np.asarray(vals, dtype=float)
    return float(v.mean()), float(v.std())


def plot_check(check_dirs: list[Path], out: Path):
    sums = [json.loads((d / "summary.json").read_text()) for d in check_dirs]
    fig, axes = plt.subplots(len(sums), 3, figsize=(17, 4.3 * len(sums)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for row, (ax_row, s) in enumerate(zip(axes, sums)):
        per = _seeds(s)
        dim = per[0]["dim"]
        tag = lambda j: f"({'abcdef'[3 * row + j]}) {dim}D"

        ax = ax_row[0]
        style(ax)
        betas = [r["beta"] for r in per[0]["beta"]]
        for key, color, ls, lab in (("att_target_mean", BLUE, "-", "attention on target (mean)"),
                                    ("att_target_min", BLUE, "--", "attention on target (min)"),
                                    ("answer_ok", ORANGE, "-", "soft read: answer right")):
            m = [np.mean([p["beta"][i][key] for p in per]) for i in range(len(betas))]
            ax.plot(betas, m, color=color, ls=ls, lw=2, marker="o", ms=4, label=lab)
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("beta (score of the target; a slot sharing m of M modules scores m/M beta)")
        ax.set_ylabel("share")
        axis_labels(ax)
        legend(ax, loc="lower right")
        title(ax, f"{tag(0)}: full-rank address query, {per[0]['n_slots']} slots")

        ax = ax_row[1]
        style(ax)
        rk = per[0]["rank"]
        x = [r["rank"] for r in rk["random"]]
        m = [np.mean([p["rank"]["random"][i]["frac"] for p in per]) for i in range(len(x))]
        sd = [np.sqrt(np.mean([p["rank"]["random"][i]["frac_sd"] ** 2 for p in per])
                      + np.var([p["rank"]["random"][i]["frac"] for p in per])) for i in range(len(x))]
        ax.errorbar(x, m, yerr=sd, color=BLUE, lw=2, marker="o", ms=4, capsize=2, label="random subspace")
        ax.plot(x, [np.mean([p["rank"]["pca"][i]["frac"] for p in per]) for i in range(len(x))], color=AQUA, lw=2,
                marker="s", ms=4, label="top principal directions")
        xf = [r["rank"] for r in rk["fourier"]]
        mf = [np.mean([p["rank"]["fourier"][i]["frac"] for p in per]) for i in range(len(xf))]
        ax.plot(xf, mf, color=ORANGE, lw=0, marker="D", ms=7, label="cos / sin of module phases")
        for xx, yy in zip(xf, mf):
            ax.annotate(f"{yy:.2f}", (xx, yy), textcoords="offset points", xytext=(6, -10), fontsize=7.5, color=TEXT)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in x])
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel(f"rank of the query (n_grid = {per[0]['n_grid']})")
        ax.set_ylabel("share of slots the query can select")
        axis_labels(ax)
        legend(ax, loc="center left")
        title(ax, f"{tag(1)}: hand-set rank-r address query")

        ax = ax_row[2]
        style(ax)
        labels, acc, acc_sd, start = [], [], [], []
        for key, lab in SCRIPTED:
            if key == "new_room":
                vals = [(p["new_room"]["acc"], p["new_room"]["answer_is_start_item"]) for p in per]
                lab = f"{lab} {per[0]['new_room']['lower']}"
                items = [(lab, vals)]
            elif key == "fourier":
                names = [n for n in per[0]["scripted"]["conditions"] if n.startswith("fourier_r")]
                items = [(lab.format(r=n.removeprefix("fourier_r")),
                          [(p["scripted"]["conditions"][n]["acc"], p["scripted"]["conditions"][n]["answer_is_start_item"])
                           for p in per]) for n in names]
            else:
                items = [(lab, [(p["scripted"]["conditions"][key]["acc"],
                                 p["scripted"]["conditions"][key]["answer_is_start_item"]) for p in per])]
            for lab_i, vals in items:
                labels.append(lab_i)
                a, asd = _ms([v[0] for v in vals])
                acc.append(a)
                acc_sd.append(asd)
                start.append(np.mean([v[1] for v in vals]))
        y = np.arange(len(labels))[::-1]
        ax.barh(y, acc, xerr=acc_sd, height=0.62, color=BLUE, edgecolor="white", linewidth=2,
                error_kw={"ecolor": TEXT_2, "capsize": 2}, label="answer right")
        ax.plot(start, y, lw=0, marker="o", ms=6, color=ORANGE, label="answer = start's item")
        for yy, a in zip(y, acc):
            ax.text(min(a, 1.0) + 0.02, yy, f"{a:.3f}", va="center", fontsize=7.5, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8, color=TEXT)
        ax.set_xlim(0, 1.15)
        ax.axvline(1.0 / per[0]["n_slots"], color=MUTED, lw=1, ls=":")
        ax.set_xlabel("share of queries (dotted: chance 1/L)")
        axis_labels(ax)
        legend(ax, loc="center", bbox_to_anchor=(0.6, 0.28))
        title(ax, f"{tag(2)}: scripted policy, {per[0]['n_trials']} queries per seed")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "t1_query_check.png", dpi=150, facecolor="white")
    plt.close(fig)
    print(f"wrote {out / 't1_query_check.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-dirs", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.check_dirs:
        plot_check(args.check_dirs, args.out or args.check_dirs[0] / "figures")


if __name__ == "__main__":
    main()
