"""Figures for multi-room T1 first form (reads the outputs of scripts/t1_rooms_check.py, scripts/t1_rooms_eval.py and
the runs' train_log.jsonl; no simulation).

Run from agent-lab/:
    .venv/bin/python -m scripts.plot_t1_rooms --check-dirs <1D check dir> [<2D check dir>] [--out DIR]
    .venv/bin/python -m scripts.plot_t1_rooms --eval-dirs <t1_rooms_eval dirs> ... --out DIR
    .venv/bin/python -m scripts.plot_t1_rooms --curve-dirs <run dirs> ... --out DIR

No-training check (figures go to <first check dir>/figures/ unless --out), one row per check dir (1D, 2D):
    t1_rooms_check.png    (a) the grid range: training region (blue, shade = how many of the schedule's batches put a
                          room on the position, seed 0), test region (orange), the evaluation rooms of seed 0 (outlines);
                          (b) for every subset of modules, the fraction of test-region positions whose phase combination
                          occurs in the training region; (c) the scripted policies in every room (minimum over rooms
                          and seeds): I-query teacher / closed / hard, I-command + address readback
Trained models (--eval-dirs: scripts/t1_rooms_eval.py outputs, any mix of interfaces, dims and numbers of training
rooms; one row per dim; color = interface; mean over seeds, bars = sd, dots = seeds):
    t1_rooms_transfer.png (a) closed-loop answer accuracy vs the number of training rooms ("1" = the single-room runs,
                          "new / batch" = a new room per batch): in the training rooms (dotted), new rooms of the
                          training region (dashed), rooms of the test region (solid); (b) test region: accuracy by k,
                          the multi-room models (solid) and the single-room models (dotted); (c) test region,
                          teacher forcing: share of right choices on move steps (steps 1..k, solid) and stay steps
                          (k + 1..T, dashed) vs the number of training rooms;
                          (d) I-query, test region, teacher forcing, move steps: per module, how often the query's
                          vote (its argmax within the module's block) is the destination's phase, one bar per number
                          of training rooms (lighter = fewer)
    t1_rooms_curves.png   --curve-dirs (multi-room runs; those with a new room per batch): validation closed-loop
                          accuracy vs step in the training region (dashed) and the test region (solid), mean over
                          seeds, one panel per dim
    t1_rooms_curves_by_rooms.png  --curve-dirs, when they include pools: test-region validation closed-loop accuracy vs
                          step, mean over seeds, one line per number of training rooms (I-query: blue, lighter = fewer
                          rooms; I-command: orange, all room counts in one style), one panel per dim
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from scripts.plot_t1_handset import BLUE, BLUE_RAMP, MUTED, ORANGE, TEXT, TEXT_2, axis_labels, style, title  # noqa: E402
from scripts.plot_t1_seek import legend  # noqa: E402

KIND_COLOR = {"query": BLUE, "command": ORANGE}
KIND_LABEL = {"query": "I-query (rank 16)", "command": "I-command + address"}
SET_STYLE = {"train_rooms": (":", "training rooms"), "train_region": ("--", "new rooms, training region"),
             "test_region": ("-", "rooms of the test region")}
ORANGE_LIGHT = "#f7c3ad"
VISITS = LinearSegmentedColormap.from_list("visits", ["#eef4fc"] + BLUE_RAMP)


def _dim_name(dim: int) -> str:
    return "1D ring" if dim == 1 else "2D torus"


# --- no-training check ---------------------------------------------------------------------------

def _region_map(ax, summ: dict):
    s0 = summ["per_seed"][sorted(summ["per_seed"], key=int)[0]]
    dim, size = s0["dim"], s0["room_size"]
    visits = np.asarray(s0["schedule"]["visits"], dtype=float)
    sc = s0["scripted"]
    if dim == 1:
        x = np.arange(len(visits))
        ax.fill_between(x, 0, visits, color=BLUE, lw=0, alpha=0.9, label="training region: batches covering it")
        tr = s0["region"]["test_region"][0]
        ax.axvspan(tr[0], tr[1], color=ORANGE_LIGHT, lw=0, label="test region")
        top = visits.max() * 1.25
        for name, y, color in (("test_train", 1.08, BLUE_RAMP[-1]), ("test_test", 1.08, ORANGE)):
            for r in sc[name]:
                lo = r["lower"][0]
                ax.plot([lo, lo + size], [top * 0.93] * 2, color=color, lw=4, solid_capstyle="butt")
        ax.plot([], [], color=TEXT_2, lw=4, label="evaluation rooms (seed 0)")
        ax.set_xlim(0, len(visits))
        ax.set_ylim(0, top)
        ax.set_xlabel("position")
        ax.set_ylabel("batches with a room here")
        legend(ax, loc="center right")
    else:
        side = int(round(np.sqrt(len(visits))))
        img = visits.reshape(side, side).T                     # rows = y, columns = x
        masked = np.ma.masked_where(img == 0, img)
        ax.imshow(np.where(img == 0, 1.0, np.nan), cmap=LinearSegmentedColormap.from_list("o", [ORANGE_LIGHT] * 2),
                  origin="lower", extent=(0, side, 0, side), vmin=0, vmax=1)
        im = ax.imshow(masked, cmap=VISITS, origin="lower", extent=(0, side, 0, side))
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("batches with a room here", color=TEXT_2, fontsize=8)
        for name, color in (("test_train", BLUE_RAMP[-1]), ("test_test", ORANGE)):
            for r in sc[name]:
                lo = r["lower"]
                for dx in (0, -side):
                    for dy in (0, -side):
                        ax.add_patch(Rectangle((lo[0] + dx, lo[1] + dy), size, size, fill=False, ec=color, lw=1.4))
        ax.set_xlim(0, side)
        ax.set_ylim(0, side)
        ax.set_xlabel("x (training region: x < 30; test region: x >= 30, orange)")
        ax.set_ylabel("y")
        ax.grid(False)
    axis_labels(ax)


def plot_check(check_dirs: list[Path], out: Path):
    sums = [json.loads((d / "summary.json").read_text()) for d in check_dirs]
    fig, axes = plt.subplots(len(sums), 3, figsize=(17, 4.4 * len(sums)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.6, 1, 1.1]})
    for row, summ in zip(axes, sums):
        seeds = sorted(summ["per_seed"], key=int)
        per = [summ["per_seed"][s] for s in seeds]
        dim = per[0]["dim"]
        for ax in row:
            style(ax)
        _region_map(row[0], summ)
        title(row[0], f"(a) {_dim_name(dim)}: training and test regions; {summ['n_draws']} batches, a new room each")
        ax = row[1]
        subs = per[0]["region"]["subsets"]
        y = np.arange(len(subs))[::-1]
        frac = [s["frac_test_positions_seen"] for s in subs]
        ax.barh(y + 0.17, frac, height=0.32, color=BLUE, edgecolor="white", linewidth=2,
                label="whole training region")
        for yy, f, s in zip(y, frac, subs):
            ax.text(1.13, yy, f"{s['n_combinations']} combinations", va="center", fontsize=7.5, color=TEXT)
        if "home_subsets" in per[0]["region"]:
            home = [s["frac_test_positions_seen"] for s in per[0]["region"]["home_subsets"]]
            ax.barh(y - 0.17, home, height=0.32, color=BLUE_RAMP[0], edgecolor="white", linewidth=2,
                    label=f"one room ({per[0]['region']['home_room']}, the single-room runs)")
            for yy, f in zip(y, home):
                ax.text(f + 0.01, yy - 0.17, f"{f:.2f}", va="center", fontsize=7, color=TEXT_2)
        legend(ax, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1)
        ax.set_yticks(y)
        ax.set_yticklabels(["modules " + ", ".join(str(m) for m in s["modules"]) for s in subs], fontsize=8,
                           color=TEXT)
        ax.set_xlim(0, 1.6)
        ax.set_xlabel("test-region positions whose phase combination\noccurs in the training region")
        axis_labels(ax)
        title(ax, "(b) what the training region shows of the code")
        ax = row[2]
        names = ["val_train", "val_test", "test_train", "test_test", "train_draws"]
        labels = ["validation, training region", "validation, test region", "test, training region",
                  "test, test region", "first training batches"]
        y = np.arange(len(names))[::-1]
        q = [min(min(r["query"].values()) for p in per for r in p["scripted"][n]) for n in names]
        c = [min(r["icommand"]["closed"]["acc"] for p in per for r in p["scripted"][n]) for n in names]
        nr = [sum(len(p["scripted"][n]) for p in per) for n in names]
        ax.barh(y + 0.17, q, height=0.32, color=BLUE, edgecolor="white", linewidth=2, label=KIND_LABEL["query"]
                .replace(" (rank 16)", ", scripted"))
        ax.barh(y - 0.17, c, height=0.32, color=ORANGE, edgecolor="white", linewidth=2,
                label="I-command + address, scripted")
        for yy, a, b, n in zip(y, q, c, nr):
            ax.text(1.02, yy, f"{min(a, b):.3f}  ({n} rooms)", va="center", fontsize=7.5, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8, color=TEXT)
        ax.set_xlim(0, 1.45)
        ax.set_xlabel("answer right (minimum over rooms and seeds)")
        axis_labels(ax)
        legend(ax, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
        title(ax, f"(c) scripted policies in every room ({len(seeds)} seeds)")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "t1_rooms_check.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 't1_rooms_check.png'}")


# --- trained models ------------------------------------------------------------------------------

def load_evals(eval_dirs: list[Path]) -> list[dict]:
    recs = []
    for d in eval_dirs:
        for f in sorted(d.glob("[0-9][0-9][0-9]_*.json")):
            r = json.loads(f.read_text())
            own = r["own_rooms"]
            r["n_rooms"] = (1 if own["train_region"] is None else
                            "new / batch" if own["n_train_rooms"] is None else int(own["n_train_rooms"]))
            r["dim"] = len(r["rooms"]["train_region"])
            r["path"] = str(f)
            recs.append(r)
    return recs


def _room_order(keys) -> list:
    nums = sorted(k for k in keys if k != "new / batch")
    return nums + (["new / batch"] if "new / batch" in keys else [])


def _closed(rec: dict, name: str):
    s = rec["sets"].get(name)
    return None if s is None else s["pooled"]["closed"]["acc"]


def plot_transfer(recs: list[dict], out: Path):
    dims = sorted({r["dim"] for r in recs})
    fig, axes = plt.subplots(len(dims), 4, figsize=(22, 4.6 * len(dims)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.1, 1, 1, 0.9]})
    for row, dim in zip(axes, dims):
        rs = [r for r in recs if r["dim"] == dim]
        for ax in row:
            style(ax)
        ax = row[0]
        order = _room_order({r["n_rooms"] for r in rs})
        x = np.arange(len(order))
        for kind in ("query", "command"):
            for name, (ls, lab) in SET_STYLE.items():
                m, sd, pts = [], [], []
                for n in order:
                    v = [_closed(r, name) for r in rs if r["interface"] == kind and r["n_rooms"] == n]
                    v = [a for a in v if a is not None]
                    m.append(np.mean(v) if v else np.nan)
                    sd.append(np.std(v) if v else np.nan)
                    pts.append(v)
                if np.all(np.isnan(m)):
                    continue
                dx = {"query": -0.06, "command": 0.06}[kind]
                ax.errorbar(x + dx, m, yerr=sd, color=KIND_COLOR[kind], ls=ls, lw=2 if ls == "-" else 1.5,
                            marker="o" if ls == "-" else None, ms=5, capsize=2,
                            label=f"{KIND_LABEL[kind]}: {lab}")
                if ls == "-":
                    for xi, v in zip(x, pts):
                        ax.plot([xi + dx] * len(v), v, lw=0, marker="o", ms=3.5, mfc="white",
                                mec=KIND_COLOR[kind])
        ax.set_xticks(x)
        ax.set_xticklabels([str(n) for n in order], color=TEXT)
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_xlabel("training rooms")
        ax.set_ylabel("answer right (closed loop)")
        ax.set_ylim(-0.02, 1.05)
        axis_labels(ax)
        legend(ax, loc="lower right")
        title(ax, f"(a) {_dim_name(dim)}: closed loop, by room set")
        ax = row[1]
        for kind in ("query", "command"):
            for n, ls in ((1, ":"), ("new / batch", "-")):
                sel = [r for r in rs if r["interface"] == kind and r["n_rooms"] == n and "test_region" in r["sets"]]
                if not sel:
                    continue
                ks = sel[0]["sets"]["test_region"]["k"]
                acc = np.array([r["sets"]["test_region"]["pooled"]["closed"]["acc_by_k"] for r in sel])
                ax.errorbar(ks, acc.mean(axis=0), yerr=acc.std(axis=0), color=KIND_COLOR[kind], ls=ls,
                            lw=2 if ls == "-" else 1.5, marker="o", ms=3, capsize=2,
                            label=f"{KIND_LABEL[kind]}, {'1 room' if n == 1 else 'new room / batch'}")
        ax.set_xlabel("k")
        ax.set_ylabel("answer right (closed loop)")
        ax.set_ylim(-0.02, 1.05)
        axis_labels(ax)
        legend(ax, loc="lower left")
        title(ax, "(b) test region: by k")
        ax = row[2]
        for kind in ("query", "command"):
            for key, ls, lab in (("move_acc", "-", "move steps (1..k)"), ("stay_acc", "--", "stay steps (k + 1..T)")):
                m, sd = [], []
                for n in order:
                    v = [r["sets"]["test_region"]["steps"][key] for r in rs
                         if r["interface"] == kind and r["n_rooms"] == n and "test_region" in r["sets"]]
                    m.append(np.mean(v) if v else np.nan)
                    sd.append(np.std(v) if v else np.nan)
                if np.all(np.isnan(m)):
                    continue
                dx = {"query": -0.06, "command": 0.06}[kind]
                ok = ~np.isnan(m)
                ax.errorbar(x[ok] + dx, np.asarray(m)[ok], yerr=np.asarray(sd)[ok], color=KIND_COLOR[kind], ls=ls,
                            lw=2 if ls == "-" else 1.5, marker="o", ms=4, capsize=2,
                            label=f"{KIND_LABEL[kind]}: {lab}")
        ax.set_xticks(x)
        ax.set_xticklabels([str(n) for n in order], color=TEXT)
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_xlabel("training rooms")
        ax.set_ylabel("right choices (teacher forcing)")
        axis_labels(ax)
        legend(ax, loc="lower right")
        title(ax, "(c) test region: which steps go wrong")
        ax = row[3]
        qn = [n for n in order if any(r["interface"] == "query" and r["n_rooms"] == n and "test_region" in r["sets"]
                                       and "module_vote_acc_move" in r["sets"]["test_region"]["steps"] for r in rs)]
        periods = None
        steps_ = np.linspace(2, len(BLUE_RAMP) - 1, max(len(qn), 1)).round().astype(int)
        w = 0.8 / max(len(qn), 1)
        for j, n in enumerate(qn):
            sel = [r for r in rs if r["interface"] == "query" and r["n_rooms"] == n]
            v = np.array([r["sets"]["test_region"]["steps"]["module_vote_acc_move"] for r in sel])
            periods = periods or (sel[0]["own"]["config"]["hpc"]["periods"] if "config" in sel[0]["own"] else None)
            xm = np.arange(v.shape[1]) + (j - (len(qn) - 1) / 2) * w
            ax.bar(xm, v.mean(axis=0), width=w * 0.92, yerr=v.std(axis=0), color=BLUE_RAMP[steps_[j]],
                   edgecolor="white", linewidth=1.5, error_kw={"ecolor": TEXT_2, "capsize": 2},
                   label=f"{n} room{'s' if n != 1 else ''}")
        if qn:
            m = len(sel[0]["sets"]["test_region"]["steps"]["module_vote_acc_move"])
            ax.set_xticks(np.arange(m))
            ax.set_xticklabels([f"period {p}" for p in periods] if periods else [f"module {i}" for i in range(m)],
                               color=TEXT)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("module votes for the right phase")
        axis_labels(ax)
        legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, title="I-query, training rooms",
               title_fontsize=7.5)
        title(ax, "(d) I-query, test region, move steps: per module")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "t1_rooms_transfer.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 't1_rooms_transfer.png'}")


def _load_logs(run_dirs: list[Path]) -> dict:
    """{(dim, interface, n_rooms): [train_log]} of multi-room runs."""
    groups = defaultdict(list)
    for d in run_dirs:
        raw = json.loads((d / "config.json").read_text())["raw"]
        if "rooms" not in raw or not raw["rooms"].get("train_region"):
            continue
        n = raw["rooms"].get("n_train_rooms")
        kind = "query" if "query" in raw else "command"
        log = [json.loads(l) for l in (d / "train_log.jsonl").read_text().splitlines()]
        groups[(raw["hpc"]["dim"], kind, "new / batch" if n is None else int(n))].append(log)
    return groups


def plot_curves_by_rooms(run_dirs: list[Path], out: Path):
    groups = _load_logs(run_dirs)
    dims = sorted({k[0] for k in groups})
    fig, axes = plt.subplots(1, len(dims), figsize=(7.5 * len(dims), 4.2), squeeze=False)
    for ax, dim in zip(axes[0], dims):
        style(ax)
        qn = _room_order({k[2] for k in groups if k[0] == dim and k[1] == "query"})
        shade = dict(zip(qn, np.linspace(2, len(BLUE_RAMP) - 1, max(len(qn), 1)).round().astype(int)))
        for kind in ("command", "query"):
            for n in _room_order({k[2] for k in groups if k[0] == dim and k[1] == kind}):
                logs = groups[(dim, kind, n)]
                m = min(len(l) for l in logs)
                steps = [e["step"] for e in logs[0][:m]]
                v = np.array([[e["val_test"]["closed"]["acc"] for e in l[:m]] for l in logs])
                if kind == "query":
                    ax.plot(steps, v.mean(axis=0), color=BLUE_RAMP[shade[n]], lw=2,
                            label=f"I-query, {n} room{'s' if n != 1 else ''} (n = {len(v)})")
                else:
                    ax.plot(steps, v.mean(axis=0), color=ORANGE_LIGHT if n != "new / batch" else ORANGE, lw=1.4,
                            label=f"I-command + address, {n} room{'s' if n != 1 else ''}")
        ax.set_xlabel("training step")
        ax.set_ylabel("test-region validation answer right (closed loop)")
        ax.set_ylim(-0.02, 1.05)
        axis_labels(ax)
        legend(ax, loc="lower right")
        title(ax, f"{_dim_name(dim)}: rooms of the test region, by the number of training rooms")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "t1_rooms_curves_by_rooms.png", dpi=150, facecolor="white")
    plt.close(fig)
    print(f"wrote {out / 't1_rooms_curves_by_rooms.png'}")


def plot_curves(run_dirs: list[Path], out: Path):
    groups = {(k[0], k[1]): v for k, v in _load_logs(run_dirs).items() if k[2] == "new / batch"}
    dims = sorted({k[0] for k in groups})
    fig, axes = plt.subplots(1, len(dims), figsize=(7.5 * len(dims), 4.2), squeeze=False)
    for ax, dim in zip(axes[0], dims):
        style(ax)
        for kind in ("query", "command"):
            logs = groups.get((dim, kind))
            if not logs:
                continue
            n = min(len(l) for l in logs)
            steps = [e["step"] for e in logs[0][:n]]
            for key, ls, lab in (("val", "--", "training region"), ("val_test", "-", "test region")):
                v = np.array([[e[key]["closed"]["acc"] for e in l[:n]] for l in logs if key in l[0]])
                if not len(v):
                    continue
                ax.plot(steps, v.mean(axis=0), color=KIND_COLOR[kind], ls=ls, lw=2 if ls == "-" else 1.5,
                        label=f"{KIND_LABEL[kind]}: {lab} (n = {len(v)})")
                if len(v) > 1:
                    ax.fill_between(steps, v.min(axis=0), v.max(axis=0), color=KIND_COLOR[kind], alpha=0.08, lw=0)
        ax.set_xlabel("training step")
        ax.set_ylabel("validation answer right (closed loop)")
        ax.set_ylim(-0.02, 1.05)
        axis_labels(ax)
        legend(ax, loc="lower right")
        title(ax, f"{_dim_name(dim)}: a new room per batch; band = min-max over seeds")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "t1_rooms_curves.png", dpi=150, facecolor="white")
    plt.close(fig)
    print(f"wrote {out / 't1_rooms_curves.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-dirs", nargs="+", type=Path)
    ap.add_argument("--eval-dirs", nargs="+", type=Path)
    ap.add_argument("--curve-dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.check_dirs:
        plot_check(args.check_dirs, args.out or args.check_dirs[0] / "figures")
    if args.eval_dirs or args.curve_dirs:
        if not args.out:
            ap.error("--out is required with --eval-dirs / --curve-dirs")
        if args.eval_dirs:
            plot_transfer(load_evals(args.eval_dirs), args.out)
        if args.curve_dirs:
            plot_curves(args.curve_dirs, args.out)
            if len({k[2] for k in _load_logs(args.curve_dirs)}) > 1:
                plot_curves_by_rooms(args.curve_dirs, args.out)


if __name__ == "__main__":
    main()
