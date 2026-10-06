"""Figures for T1's first form with the I-query interface (reads summary.json / outputs.npz / train_log.jsonl; no
simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_t1_query --check-dirs <1D check dir> [<2D check dir>] [--out DIR]
    .venv/bin/python -m scripts.plot_t1_query --run-dirs <run dir>                     # one trained model
    .venv/bin/python -m scripts.plot_t1_query --run-dirs <sweep dir>/q*_s[0-9] [...] [--ref-dirs <I-command runs>] \
        --out DIR

No-training check (scripts/t1_query_check.py; figures go to <first check dir>/figures/):
    t1_query_check.png    one row per room, mean over seeds (bars = sd). (a) full-rank hand-set address query vs beta
                          (the target's score): attention on the target (mean; dashed: min over slots) and the answer
                          of a matched filter on the soft read; (b) rank-r hand-set query B B^T g_target: share of the
                          slots it can select (argmax), B = random orthonormal (mean, bars = sd over draws and seeds),
                          the keys' top principal directions, and the cos / sin of the largest modules' phases;
                          (c) the scripted policy through the rollout: answer right per condition (bars) and answer =
                          the start's item (orange dots)
One run (figures go to <run dir>/figures/):
    t1_query_training.png (a) training losses (query: cross-entropy of the scores against the correct slot; answer)
                          vs step; (b) validation: closed-loop answer accuracy, last slot = destination, attention on the
                          destination, teacher-forced accuracy
    t1_query_test.png     test set, new placements. (a) answer accuracy vs k: teacher, closed (soft), closed (hard);
                          (b) answer right per condition (bars) and answer = the start's item (orange dots);
                          (c) closed loop: attention on the correct slot at each step, mean over trials, one line per k
A sweep (figures go to --out, default <first run dir>/../figures/; --ref-dirs: I-command runs of scripts.t1_rnn_train,
drawn as horizontal references, mean +- sd over seeds, one style per (address readback, readback rank)):
    t1_query_rank.png     by query rank ("full" at the right), mean over seeds (bars = sd), one row per room:
                          (a) closed-loop answer accuracy, soft (solid) and hard (dashed); (b) last slot = destination;
                          (c) answer right given the right last slot; (d) attention on the destination
    t1_query_curves.png   validation closed-loop accuracy vs step, mean over seeds, one line per query rank; the
                          I-command references in gray
OOD (figures go to --out):
    t1_query_newroom.png  --ood-dirs (scripts/t1_ood_eval.py outputs), one row per room: (a) closed-loop answer accuracy
                          in the training room and in the new room per model group, mean over seeds (bars = sd, dots =
                          seeds); (b) new room: accuracy by k, one line per group
    t1_query_heldk.png    --heldk-dirs (runs trained with split.train_k): closed-loop accuracy by k, one line per
                          group (mean over seeds, bars = sd); the held-out k shaded
    t1_query_envs.png     --envs-dirs (runs with split.n_train_envs, plus "fresh" runs): answer accuracy on the test set
                          (new placements) vs the number of training environments, closed loop (solid, bars = sd) and
                          teacher-forced (dotted), one line per group
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.plot_t1_handset import (AQUA, BLUE, BLUE_RAMP, MUTED, ORANGE, TEXT, TEXT_2, axis_labels, style,  # noqa: E402
                                     title)
from scripts.plot_t1_seek import cond, legend, load_run, rank_colors  # noqa: E402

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


# --- one run -------------------------------------------------------------------------------------

def _run_label(s: dict) -> str:
    c = s["config"]
    return (f"{c['hpc']['dim']}D, I-query (keys {c['query']['keys']}), query {s['query']}, readback {s['readback']}, "
            f"seed {s['seed']}; {c['train']['n_steps']} steps")


def plot_training(run: dict, out: Path):
    s, log = run["summary"], run["log"]
    steps = [e["step"] for e in log]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    ax = axes[0]
    style(ax)
    for key, color, lab in (("query", BLUE, "query (cross-entropy vs correct slot)"),
                            ("answer", ORANGE, "answer (cross-entropy)")):
        ax.plot(steps, [e["train"][key] for e in log], color=color, lw=2, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("training loss")
    axis_labels(ax)
    legend(ax, loc="upper right")
    title(ax, "(a) training losses (teacher forcing)")
    ax = axes[1]
    style(ax)
    ax.plot(steps, [e["val"]["closed"]["acc"] for e in log], color=BLUE, lw=2, label="closed: answer right")
    ax.plot(steps, [e["val"]["closed"]["addr_ok"] for e in log], color=BLUE, lw=1.5, ls="--",
            label="closed: last slot = destination")
    ax.plot(steps, [e["val"]["closed"]["att_final"] for e in log], color=AQUA, lw=1.5,
            label="closed: attention on destination")
    ax.plot(steps, [e["val"]["teacher"]["acc"] for e in log], color=MUTED, lw=1.5, label="teacher: answer right")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("validation, share of queries")
    axis_labels(ax)
    legend(ax, loc="lower right")
    title(ax, "(b) validation (new placements)")
    fig.suptitle(_run_label(s), x=0.01, ha="left", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "t1_query_training.png", dpi=150, facecolor="white")
    plt.close(fig)


TEST_CONDS = [("teacher", "teacher (correct slots)"), ("closed", "closed, soft"), ("closed_hard", "closed, hard"),
              ("cut_readback", "cut item readback"), ("cut_address", "cut address readback"),
              ("cut_query", "query = 0"), ("freeze_query", "memory ignores query")]


def plot_test(run: dict, out: Path):
    s, arr = run["summary"], run["arrays"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.2), gridspec_kw={"width_ratios": [1, 1.1, 1]})
    ax = axes[0]
    style(ax)
    ks = [r["k"] for r in cond(s, "closed")["by_k"]]
    for name, color, ls, lab in (("teacher", MUTED, "-", "teacher"), ("closed", BLUE, "-", "closed, soft"),
                                 ("closed_hard", BLUE, "--", "closed, hard")):
        ax.plot(ks, [r["acc"] for r in cond(s, name)["by_k"]], color=color, lw=2, ls=ls, marker="o", ms=3, label=lab)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("k (steps)")
    ax.set_ylabel("answer right")
    axis_labels(ax)
    legend(ax, loc="lower left")
    title(ax, "(a) answer accuracy by k")

    ax = axes[1]
    style(ax)
    names = [(n, lab) for n, lab in TEST_CONDS if any(c["name"] == n for c in s["conditions"])]
    y = np.arange(len(names))[::-1]
    acc = [cond(s, n)["overall"]["acc"] for n, _ in names]
    ax.barh(y, acc, height=0.62, color=BLUE, edgecolor="white", linewidth=2, label="answer right")
    ax.plot([cond(s, n)["overall"]["answer_is_start_item"] for n, _ in names], y, lw=0, marker="o", ms=6,
            color=ORANGE, label="answer = start's item")
    for yy, a in zip(y, acc):
        ax.text(a + 0.02, yy, f"{a:.3f}", va="center", fontsize=7.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in names], fontsize=8, color=TEXT)
    ax.set_xlim(0, 1.15)
    ax.axvline(s["chance"], color=MUTED, lw=1, ls=":")
    ax.set_xlabel(f"share of {s['n_test']} test queries (dotted: chance 1/L)")
    axis_labels(ax)
    legend(ax, loc="center", bbox_to_anchor=(0.6, 0.3))
    title(ax, "(b) conditions")

    ax = axes[2]
    style(ax)
    att, kk = arr["closed/att_target"], arr["test/k"]
    T = att.shape[0]
    show = sorted({ks[0], ks[len(ks) // 4], ks[len(ks) // 2], ks[3 * len(ks) // 4], ks[-1]})
    colors = {k: c for k, c in zip(show, [BLUE_RAMP[i] for i in np.linspace(1, len(BLUE_RAMP) - 1, len(show))
                                          .round().astype(int)])}
    for k in show:
        ax.plot(np.arange(1, T + 1), att[:, kk == k].mean(axis=1), color=colors[k], lw=2, marker="o", ms=3,
                label=f"k = {k}")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("step t")
    ax.set_ylabel("attention on the correct slot")
    axis_labels(ax)
    legend(ax, loc="lower left", ncol=2)
    title(ax, "(c) closed loop: attention on the correct slot")
    fig.suptitle(_run_label(s), x=0.01, ha="left", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "t1_query_test.png", dpi=150, facecolor="white")
    plt.close(fig)


# --- a sweep -------------------------------------------------------------------------------------

def _qrank(s: dict) -> float:
    r = s["config"]["pfc"]["query_rank"]
    return math.inf if r is None else r


def _ref_label(s: dict) -> str:
    c = s["config"]
    addr = " + address readback" if c["task"].get("address_readback") else ""
    return f"I-command{addr}, readback {s['readback']}"


REF_STYLE = [(ORANGE, "-"), (MUTED, "--"), (AQUA, "-."), (TEXT_2, ":")]


def _refs(refs: list[dict]) -> dict:
    """{(dim, label): [summaries]} of the I-command reference runs."""
    out = defaultdict(list)
    for r in refs:
        s = r["summary"]
        out[(s["config"]["hpc"]["dim"], _ref_label(s))].append(s)
    return out


def plot_rank(runs: list[dict], out: Path, refs: list[dict]):
    groups = defaultdict(list)
    for run in runs:
        s = run["summary"]
        groups[(s["config"]["hpc"]["dim"], _qrank(s))].append(s)
    ref = _refs(refs)
    ref_labels = sorted({lab for _, lab in ref})
    dims = sorted({k[0] for k in groups})
    fig, axes = plt.subplots(len(dims), 4, figsize=(23, 4.1 * len(dims)), squeeze=False)
    cols = [("acc", "answer right, closed loop"), ("addr_ok", "last slot = destination"),
            ("acc_given_addr_ok", "answer right | last slot right"), ("att_final", "attention on destination")]
    for row, (ax_row, dim) in enumerate(zip(axes, dims)):
        ranks = sorted(r for d, r in groups if d == dim)
        x = np.arange(len(ranks))
        labels = ["full" if r == math.inf else str(int(r)) for r in ranks]
        for j, (ax, (key, ylab)) in enumerate(zip(ax_row, cols)):
            style(ax)
            for name, ls, lab in (("closed", "-", "I-query, soft"), ("closed_hard", "--", "I-query, hard")):
                if key == "att_final" and name == "closed_hard":
                    continue
                vals = [[cond(s, name)["overall"][key] for s in groups[(dim, r)]] for r in ranks]
                m = [np.nanmean([np.nan if v is None else v for v in vv]) for vv in vals]
                sd = [np.nanstd([np.nan if v is None else v for v in vv]) for vv in vals]
                ax.errorbar(x, m, yerr=sd, color=BLUE, lw=2, ls=ls, marker="o", ms=4, capsize=2, label=lab)
            if key != "att_final":
                for (color, ls), lab in zip(REF_STYLE, ref_labels):
                    ss = ref.get((dim, lab))
                    if not ss:
                        continue
                    v = np.array([np.nan if cond(s, "closed")["overall"][key] is None
                                  else cond(s, "closed")["overall"][key] for s in ss])
                    ax.axhline(np.nanmean(v), color=color, lw=1.6, ls=ls, label=f"{lab} (n = {len(ss)})")
                    ax.axhspan(np.nanmean(v) - np.nanstd(v), np.nanmean(v) + np.nanstd(v), color=color, alpha=0.08,
                               lw=0)
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel("query rank")
            ax.set_ylabel(ylab)
            axis_labels(ax)
            title(ax, f"({'abcdefgh'[4 * row + j]}) {dim}D: {ylab}")
        handles, labs = ax_row[0].get_legend_handles_labels()
        ax_row[3].legend(handles, labs, frameon=False, fontsize=7.5, labelcolor=TEXT, loc="center left",
                         bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(out / "t1_query_rank.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_curves(runs: list[dict], out: Path, refs: list[dict]):
    dims = sorted({r["summary"]["config"]["hpc"]["dim"] for r in runs})
    color = rank_colors({_qrank(r["summary"]) for r in runs})
    fig, axes = plt.subplots(1, len(dims), figsize=(7 * len(dims), 4), squeeze=False)
    for ax, dim in zip(axes[0], dims):
        style(ax)
        curves = defaultdict(list)
        for run in runs:
            if run["summary"]["config"]["hpc"]["dim"] == dim:
                curves[_qrank(run["summary"])].append(
                    ([e["step"] for e in run["log"]], [e["val"]["closed"]["acc"] for e in run["log"]]))
        for rank in sorted(curves):
            n = min(len(c[1]) for c in curves[rank])
            ax.plot(curves[rank][0][0][:n], np.mean([c[1][:n] for c in curves[rank]], axis=0), color=color[rank], lw=2,
                    label="query full" if rank == math.inf else f"query r = {int(rank)}")
        rc = defaultdict(list)
        for r in refs:
            s = r["summary"]
            if s["config"]["hpc"]["dim"] == dim:
                rc[_ref_label(s)].append(([e["step"] for e in r["log"]], [e["val"]["closed"]["acc"] for e in r["log"]]))
        for (c, ls), (lab, cs) in zip(REF_STYLE[1:], sorted(rc.items())):
            n = min(len(x[1]) for x in cs)
            ax.plot(cs[0][0][:n], np.mean([x[1][:n] for x in cs], axis=0), color=MUTED, lw=1.6, ls=ls, label=lab)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("validation accuracy, closed loop")
        axis_labels(ax)
        legend(ax, loc="lower right", ncol=2)
        title(ax, f"{dim}D (mean over seeds)")
    fig.tight_layout()
    fig.savefig(out / "t1_query_curves.png", dpi=150, facecolor="white")
    plt.close(fig)


# --- OOD -----------------------------------------------------------------------------------------

def model_label(s: dict) -> str:
    """Model group of a summary: the interface and its settings."""
    c = s["config"]
    steps = "" if c["train"]["n_steps"] == 5000 else f", {c['train']['n_steps'] // 1000}k steps"
    if "query" in c:
        r = c["pfc"]["query_rank"]
        return f"I-query, query {'full' if r is None else r}{steps}"
    return "I-command" + (" + address" if c["task"].get("address_readback") else "") + f", {s['readback']}{steps}"


def _group_order(labels) -> list[str]:
    def key(lab):
        if lab.startswith("I-command"):
            return (0, "+ address" in lab, lab)
        r = lab.split("query ", 1)[1].split(",")[0]
        return (1, math.inf if r == "full" else int(r), lab)
    return sorted(set(labels), key=key)


def _group_color(lab: str, query_labels: list[str]) -> str:
    if lab.startswith("I-command"):
        return MUTED if "+ address" in lab else TEXT_2
    i = query_labels.index(lab)
    steps = np.linspace(2, len(BLUE_RAMP) - 1, max(len(query_labels), 1)).round().astype(int)
    return BLUE_RAMP[steps[i]]


def plot_newroom(ood_dirs: list[Path], out: Path):
    recs = [json.loads(f.read_text()) for d in ood_dirs for f in sorted(d.glob("[0-9][0-9][0-9]_*.json"))]
    by = defaultdict(list)
    for r in recs:
        by[(r["train_room"]["config"]["hpc"]["dim"], model_label(r["train_room"]))].append(r)
    dims = sorted({k[0] for k in by})
    fig, axes = plt.subplots(len(dims), 2, figsize=(20, 4.4 * len(dims)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for row, (ax_row, dim) in enumerate(zip(axes, dims)):
        labels = _group_order(lab for d, lab in by if d == dim)
        qlabs = [lab for lab in labels if lab.startswith("I-query")]
        ax = ax_row[0]
        style(ax)
        x = np.arange(len(labels))
        for dx, room, color, lab in ((-0.18, "train_room", BLUE, "training room"),
                                     (0.18, "new_room", ORANGE, "new room")):
            vals = [[cond(r[room], "closed")["overall"]["acc"] for r in by[(dim, l)]] for l in labels]
            ax.bar(x + dx, [np.mean(v) for v in vals], width=0.34, yerr=[np.std(v) for v in vals], color=color,
                   edgecolor="white", linewidth=2, error_kw={"ecolor": TEXT_2, "capsize": 2}, label=lab)
            for xi, v in zip(x, vals):
                ax.plot(np.full(len(v), xi + dx), v, lw=0, marker="o", ms=3, color=TEXT, alpha=0.6)
        lower = recs[0]["room_lower"] if recs else None
        lows = sorted({tuple(r["room_lower"]) for (d, _), rs in by.items() if d == dim for r in rs})
        ax.set_xticks(x)
        ax.set_xticklabels([lab.replace(", ", "\n", 1) for lab in labels], fontsize=7.5, color=TEXT)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("answer right, closed loop")
        axis_labels(ax)
        legend(ax, loc="lower left")
        title(ax, f"({'abcd'[2 * row]}) {dim}D: training room vs new room {list(lows[0]) if lows else lower}")
        ax = ax_row[1]
        style(ax)
        for lab in labels:
            rs = by[(dim, lab)]
            ks = [b["k"] for b in cond(rs[0]["new_room"], "closed")["by_k"]]
            m = np.mean([[b["acc"] for b in cond(r["new_room"], "closed")["by_k"]] for r in rs], axis=0)
            ax.plot(ks, m, color=_group_color(lab, qlabs), lw=2, ls="--" if lab.startswith("I-command") else "-",
                    marker="o", ms=3, label=lab)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("k (steps)")
        ax.set_ylabel("answer right in the new room")
        axis_labels(ax)
        legend(ax, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        title(ax, f"({'abcd'[2 * row + 1]}) {dim}D: new room, by k (mean over seeds)")
    fig.tight_layout()
    fig.savefig(out / "t1_query_newroom.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_heldk(runs: list[dict], out: Path):
    by = defaultdict(list)
    for r in runs:
        s = r["summary"]
        by[(s["config"]["hpc"]["dim"], model_label(s))].append(s)
    dims = sorted({k[0] for k in by})
    fig, axes = plt.subplots(1, len(dims), figsize=(8 * len(dims), 4.2), squeeze=False)
    for ax, dim in zip(axes[0], dims):
        style(ax)
        labels = _group_order(lab for d, lab in by if d == dim)
        qlabs = [lab for lab in labels if lab.startswith("I-query")]
        s0 = by[(dim, labels[0])][0]
        held = sorted(set(s0["config"]["resolved"]["test_k"]) - set(s0["config"]["resolved"]["train_k"]))
        for k in held:
            ax.axvspan(k - 0.4, k + 0.4, color=ORANGE, alpha=0.12, lw=0)
        for lab in labels:
            ss = by[(dim, lab)]
            ks = [b["k"] for b in cond(ss[0], "closed")["by_k"]]
            v = np.array([[b["acc"] for b in cond(s, "closed")["by_k"]] for s in ss])
            ax.errorbar(ks, v.mean(axis=0), yerr=v.std(axis=0), color=_group_color(lab, qlabs), lw=2, capsize=2,
                        ls="--" if lab.startswith("I-command") else "-", marker="o", ms=3,
                        label=f"{lab} (n = {len(ss)})")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel(f"k (shaded: held out in training, k = {', '.join(map(str, held))})")
        ax.set_ylabel("answer right, closed loop")
        axis_labels(ax)
        legend(ax, loc="lower left")
        title(ax, f"{dim}D: held-out k")
    fig.tight_layout()
    fig.savefig(out / "t1_query_heldk.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_envs(runs: list[dict], out: Path):
    by = defaultdict(lambda: defaultdict(list))
    for r in runs:
        s = r["summary"]
        n = s["config"]["split"]["n_train_envs"]
        by[(s["config"]["hpc"]["dim"], model_label(s))][math.inf if n is None else n].append(s)
    dims = sorted({k[0] for k in by})
    fig, axes = plt.subplots(1, len(dims), figsize=(8.5 * len(dims), 4.3), squeeze=False)
    for ax, dim in zip(axes[0], dims):
        style(ax)
        labels = _group_order(lab for d, lab in by if d == dim)
        qlabs = [lab for lab in labels if lab.startswith("I-query")]
        ns = sorted({n for lab in labels for n in by[(dim, lab)]})
        x = {n: i for i, n in enumerate(ns)}
        for lab in labels:
            g = by[(dim, lab)]
            xs = [x[n] for n in sorted(g)]
            color = _group_color(lab, qlabs)
            for name, ls, lw in (("closed", "-", 2), ("teacher", ":", 1.4)):
                v = [[cond(s, name)["overall"]["acc"] for s in g[n]] for n in sorted(g)]
                if name == "closed":
                    ax.errorbar(xs, [np.mean(a) for a in v], yerr=[np.std(a) for a in v], color=color, lw=lw, ls=ls,
                                marker="o", ms=4, capsize=2, label=lab)
                else:
                    ax.plot(xs, [np.mean(a) for a in v], color=color, lw=lw, ls=ls)
        ax.plot([], [], color=MUTED, ls=":", lw=1.4, label="teacher-forced (dotted)")
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels(["new every trial" if n == math.inf else str(n) for n in ns])
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("training environments (placements)")
        ax.set_ylabel("answer right on new placements")
        axis_labels(ax)
        legend(ax, loc="center right")
        title(ax, f"{dim}D: number of training environments (mean over seeds)")
    fig.tight_layout()
    fig.savefig(out / "t1_query_envs.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-dirs", nargs="*", type=Path, default=[])
    ap.add_argument("--run-dirs", nargs="*", type=Path, default=[])
    ap.add_argument("--ref-dirs", nargs="*", type=Path, default=[], help="I-command runs (scripts.t1_rnn_train)")
    ap.add_argument("--ood-dirs", nargs="*", type=Path, default=[], help="scripts/t1_ood_eval.py output directories")
    ap.add_argument("--heldk-dirs", nargs="*", type=Path, default=[], help="runs trained with split.train_k")
    ap.add_argument("--envs-dirs", nargs="*", type=Path, default=[], help="runs with split.n_train_envs (and fresh)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.ood_dirs or args.heldk_dirs or args.envs_dirs:
        out = args.out or (args.ood_dirs or args.heldk_dirs or args.envs_dirs)[0] / "figures"
        out.mkdir(parents=True, exist_ok=True)
        if args.ood_dirs:
            plot_newroom(args.ood_dirs, out)
        if args.heldk_dirs:
            plot_heldk([load_run(d) for d in args.heldk_dirs], out)
        if args.envs_dirs:
            plot_envs([load_run(d) for d in args.envs_dirs], out)
        print(f"wrote {out}")
    if args.check_dirs:
        plot_check(args.check_dirs, args.out or args.check_dirs[0] / "figures")
    runs = [load_run(d) for d in args.run_dirs]
    if len(runs) == 1 and not args.ref_dirs:
        out = args.out or runs[0]["dir"] / "figures"
        out.mkdir(parents=True, exist_ok=True)
        plot_training(runs[0], out)
        plot_test(runs[0], out)
        print(f"wrote {out}")
    elif runs:
        out = args.out or runs[0]["dir"].parent / "figures"
        out.mkdir(parents=True, exist_ok=True)
        refs = [load_run(d) for d in args.ref_dirs]
        plot_rank(runs, out, refs)
        plot_curves(runs, out, refs)
        (out / "SOURCES.txt").write_text("I-query runs:\n" + "\n".join(str(r["dir"]) for r in runs)
                                         + "\nI-command references:\n" + "\n".join(str(r["dir"]) for r in refs) + "\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
