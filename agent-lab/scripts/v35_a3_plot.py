"""Figures of the A3 diagnosis from scripts.v35_a3_analyze runs (no simulation).

--runs label=<analysis run dir> ... (first one is the main checkpoint, drawn in detail). Writes a new run directory
with a3_errors.png (accuracy by k, training frequency of k, stop probability at the k-th landmark, where misses stop)
and a3_mechanism.png (P(stay) by k and landmark reached, separability of the k-th arrival in z, decoded index).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import hpcpfc_lab
from hpcpfc_lab.analysis.plotstyle import GRID, INK, INK2, SERIES, setup
from hpcpfc_lab.paths import new_run_dir, write_run_meta

MARKERS = ("o", "s", "^", "D")
SAMPLING_NAME = {"per_L": "L uniform, k ~ U(1, L)", "k_first": "k ~ U(1, 8), L ≥ k"}


def load(path: Path):
    return json.loads((path / "summary.json").read_text()), json.loads((path / "decisions.json").read_text())


def acc_by_k(summary, source):
    tab = summary[source]["errors"]["by_suite_k"]
    ks, p, n = [], [], []
    for key, v in tab.items():
        suite, k = key.split("|")
        if suite == "dual":
            ks.append(int(k))
            p.append(v["correct"] / v["n"])
            n.append(v["n"])
    o = np.argsort(ks)
    return np.array(ks)[o], np.array(p)[o], np.array(n)[o]


def shade_untrained(ax, kmax=8, hi=12.5):
    ax.axvspan(kmax + 0.5, hi, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.text(kmax + 0.7, 0.97, "k not trained", color=INK2, fontsize=7.5, va="top", transform=ax.get_xaxis_transform())


def fig_errors(plt, runs, out):
    labels = list(runs)
    main_s, main_d = runs[labels[0]]
    fig, axs = plt.subplots(1, 4, figsize=(15.5, 3.6), gridspec_kw=dict(width_ratios=[1.25, 0.8, 1.1, 1.25]))

    # A: accuracy by k on the k-balanced test split, every checkpoint
    ax = axs[0]
    for i, lab in enumerate(labels):
        k, p, n = acc_by_k(runs[lab][0], "baltest")
        ax.plot(k, p, marker=MARKERS[i], color=SERIES[i], label=lab, lw=1.6 if i == 0 else 1.2,
                alpha=1.0 if i == 0 else 0.8)
    k, p, _ = acc_by_k(main_s, "natural")
    kt0 = main_s["k_train"]
    own = kt0.get("natural_sampling", "per_L") == kt0.get("sampling", "per_L")
    ax.plot(k, p, ls=":", color=SERIES[0], marker="o", mfc="none",
            label=f"{labels[0]}, {'own training draws' if own else SAMPLING_NAME[kt0['natural_sampling']] + ' draws'}")
    shade_untrained(ax)
    ax.set(xlabel="k", ylabel="A3 correct", ylim=(-0.03, 1.03), xticks=range(1, 13),
           title="A. A3 correct by k (dual, fresh draws)")
    ax.legend(loc="lower left")

    # B: training frequency of k, one bar series per distinct A3 sampling among the runs
    ax = axs[1]
    by_s = {}
    for lab in labels:
        kt = runs[lab][0]["k_train"]
        by_s.setdefault(kt.get("sampling", "per_L"), ([], kt["analytic"]))[0].append(lab)
    w = 0.8 / len(by_s)
    for j, (smp, (labs, kt)) in enumerate(by_s.items()):
        kk = np.array([int(x) for x in kt])
        col = SERIES[labels.index(labs[0])]
        ax.bar(kk + (j - (len(by_s) - 1) / 2) * w, [kt[str(x)] for x in kk], color=col, width=w,
               label=f"{', '.join(labs)}: {SAMPLING_NAME[smp]}")
        for x in kk:
            if x >= 7:
                ax.text(x + (j - (len(by_s) - 1) / 2) * w, kt[str(x)] + 0.005, f"{100 * kt[str(x)]:.1f}",
                        ha="center", fontsize=7, color=INK2)
    ax.set(xlabel="k", ylabel="share of A3 training episodes", xticks=range(1, 9), ylim=(0, 0.37),
           title="B. k in A3 training (L ∈ {2,3,4,6,8})")
    ax.legend(loc="upper right", fontsize=7)

    # C: P(stay) at the k-th landmark (d = 0) and at the one before (d = -1), k < L vs k = L, pooled fresh draws
    ax = axs[2]
    pool = defaultdict(list)
    for src in ("baltrain", "baltest"):
        for r in main_d.get(src, []):
            if r["cls"] == "advance" and r["d"] in (-1, 0):
                pool[(r["d"], r["k_eq_L"], r["k"])].append(r["stayed"])
    for j, (d, kl, name) in enumerate(((0, False, "on the k-th, k < L"), (0, True, "on the k-th, k = L (k ∈ 2,3,4,6,8,10,12)"),
                                       (-1, None, "on the (k−1)-th (too early)"))):
        ks, ps, lo, hi = [], [], [], []
        for k in range(1, 13):
            v = sum((pool.get((d, x, k), []) for x in ((False, True) if kl is None else (kl,))), [])
            if len(v) >= 8:
                m = np.mean(v)
                se = np.sqrt(m * (1 - m) / len(v))
                ks.append(k), ps.append(m), lo.append(m - se), hi.append(m + se)
        ax.plot(ks, ps, marker=MARKERS[j], color=SERIES[j], label=name, ls="--" if kl else "-")
        ax.fill_between(ks, lo, hi, color=SERIES[j], alpha=0.15, lw=0)
    shade_untrained(ax)
    ax.set(xlabel="k", ylabel="P(stop) on first arrival", ylim=(-0.03, 1.03), xticks=range(1, 13),
           title=f"C. Stop on arrival ({labels[0]}, ±1 s.e.)")
    ax.legend(loc="center left")

    # D: where episodes that walked past the k-th landmark stopped
    ax = axs[3]
    cats = (("next object", lambda s: s.startswith("over+1")), ("2+ objects later", lambda s: s.startswith("over+")
                                                                  and not s.startswith("over+1")),
            ("END", lambda s: s.startswith("end")), ("no stop", lambda s: s == "no_stop"),
            ("other", lambda s: True))
    groups = []
    am = main_s["baltest"]["after_miss"]
    for name, keys in (("k=7, k<L", ["dual|k7|k<L"]), ("k=8, k<L", ["dual|k8|k<L"]), ("k=8, k=L", ["dual|k8|k=L"]),
                       ("k≥9, k<L", [f"dual|k{x}|k<L" for x in range(9, 13)]),
                       ("k≥9, k=L", [f"dual|k{x}|k=L" for x in range(9, 13)])):
        cnt = defaultdict(int)
        for key in keys:
            for kind, n in am.get(key, {}).items():
                if kind == "correct":
                    continue
                for cname, f in cats:
                    if f(kind):
                        cnt[cname] += n
                        break
        groups.append((name, cnt))
    y = np.arange(len(groups))[::-1]
    left = np.zeros(len(groups))
    tot = np.array([max(1, sum(c.values())) for _, c in groups])
    colors = (SERIES[0], SERIES[6], SERIES[1], INK2, GRID)
    for (cname, _), col in zip(cats, colors):
        w = np.array([c.get(cname, 0) for _, c in groups]) / tot
        ax.barh(y, w, left=left, color=col, edgecolor="white", linewidth=1.5, height=0.65, label=cname)
        left += w
    for yy, (name, c), t in zip(y, groups, tot):
        ax.text(1.01, yy, f"n={t}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [g[0] for g in groups])
    ax.set(xlim=(0, 1.12), xlabel="share of misses", title="D. Where misses stop (test split)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(out / "a3_errors.png")
    plt.close(fig)


def fig_mechanism(plt, runs, out):
    labels = list(runs)
    main_s, main_d = runs[labels[0]]
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.0), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0]))

    # E: mean P(stay) after reaching landmark n (first visits), by k; test split
    ax = axs[0]
    M = np.full((12, 12), np.nan)
    acc = defaultdict(list)
    for r in main_d.get("baltest", []):
        if r["cls"] == "advance" and r["idx"] <= r["L"]:          # objects only (END's index depends on L)
            acc[(r["k"], r["idx"])].append(r["p_stay"])
    for (k, n), v in acc.items():
        if 1 <= k <= 12 and 1 <= n <= 12 and len(v) >= 5:
            M[k - 1, n - 1] = np.mean(v)
    im = ax.imshow(M, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto",
                   extent=(0.5, 12.5, 0.5, 12.5))
    ax.plot([0.5, 12.5], [0.5, 12.5], color=SERIES[1], lw=0.8, ls="--")
    ax.axhline(8.5, color=INK2, lw=0.8)
    ax.text(12.3, 8.7, "k not trained", color=INK2, fontsize=7.5, ha="right", va="bottom")
    ax.set(xlabel="object reached (index on the route; END left out)", ylabel="k", xticks=range(1, 13),
           yticks=range(1, 13),
           title=f"E. Mean P(stay) on arrival ({labels[0]}, test split)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="P(stay)")

    # F: separability of the k-th arrival from the one before
    ax = axs[1]
    sep = main_s["separability"]["baltest"]
    for j, (key, name) in enumerate((("auc_pfc_p_stay", "PFC's own P(stay)"),
                                     ("auc_one_map_all_k", "best linear map of z, all k"),
                                     ("auc_map_this_k", "linear map of z, this k only"))):
        ks, vs = [], []
        for k in range(2, 13):
            v = sep.get(f"k{k}", {}).get("d0_vs_d-1", {}).get(key)
            if v is not None:
                ks.append(k), vs.append(v)
        ax.plot(ks, vs, marker=MARKERS[j], color=SERIES[j], label=name)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    shade_untrained(ax)
    ax.set(xlabel="k", ylabel="AUC: k-th vs (k−1)-th arrival", ylim=(0.4, 1.02), xticks=range(2, 13),
           title=f"F. Is the k-th arrival readable in z? ({labels[0]})")
    ax.legend(loc="lower left")

    # G: decoded landmark index (multinomial map fitted on the training region, k <= 8), confusion on the test split
    ax = axs[2]
    cc = main_s["count_confusion"]["baltest"]["confusion"]
    true = sorted(int(t) for t in cc)
    cols = list(range(1, 9))
    C = np.array([[cc[str(t)].get(str(c), 0) for c in cols] for t in true], dtype=float)
    C = C / C.sum(axis=1, keepdims=True)
    im = ax.imshow(C, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto",
                   extent=(0.5, 8.5, true[0] - 0.5, true[-1] + 0.5))
    ax.plot([0.5, 8.5], [0.5, 8.5], color=SERIES[1], lw=0.8, ls="--")
    ax.set(xlabel="decoded index", ylabel="true landmark index", xticks=cols, yticks=true,
           title="G. Landmark index decoded from z")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="share of row")
    fig.tight_layout()
    fig.savefig(out / "a3_mechanism.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="label=<v35_a3_analyze run dir>; first is the main one")
    ap.add_argument("--tag", default="v35_a3_figs")
    args = ap.parse_args()
    runs = {}
    for item in args.runs:
        lab, path = item.split("=", 1)
        runs[lab] = load(Path(path).expanduser())
    plt = setup()
    out = new_run_dir(args.tag)
    write_run_meta(out, vars(args), 0, extra={"sys_executable": sys.executable,
                                             "hpcpfc_lab_file": hpcpfc_lab.__file__, "argv": sys.argv})
    fig_errors(plt, runs, out)
    fig_mechanism(plt, runs, out)
    print(out)


if __name__ == "__main__":
    main()
