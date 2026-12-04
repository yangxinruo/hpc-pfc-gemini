"""Figure and summary of the label-timing continuation control (ctl vs early relabel, with the P2 start).

Reads a scripts.v35_replay_compare run (compare.json) and, per arm, a dev-pack trace run and a training-distribution
audit run of scripts.v35_replay_diag (raw pickles). Writes cont.png and cont_summary.json into a new run directory.
No simulation here.
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from hpcpfc_lab.analysis.plotstyle import INK2, SERIES, setup
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from scripts.v35_replay_diag import mechanism, next_after_arrival
from scripts.v35_replay_diag_plot import MECH_LABEL, MECH_ORDER, mech_group


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compare", type=Path, required=True)
    ap.add_argument("--arm", nargs=3, action="append", metavar=("NAME", "TRACE_RUN", "AUDIT_RUN"), required=True)
    ap.add_argument("--tag", default="v35_replay_cont_figs")
    args = ap.parse_args()
    cmp = json.loads((args.compare / "compare.json").read_text())
    out = new_run_dir(args.tag)
    write_run_meta(out, {"compare": str(args.compare), "arms": args.arm}, 0)
    names = [a[0] for a in args.arm]
    summ = {"mech_dev_dual": {}, "mech_audit": {}, "p_double_dev_dual": {}, "p_double_audit": {}}
    for name, trace, audit in args.arm:
        tr = [e for e in pickle.loads((Path(trace) / "pack_trace_raw.pkl").read_bytes()) if e.get("suite") == "dual"]
        au = pickle.loads((Path(audit) / "audit_trace_raw.pkl").read_bytes())
        for key, eps in (("dev_dual", tr), ("audit", au)):
            m = Counter(mech_group(mechanism(e)) if mechanism(e) != "correct" else "correct"
                        for e in eps if e["rule"] in ("A1", "A5"))
            pdbl = defaultdict(lambda: [0, 0])
            for e in eps:
                if e["rule"] in ("A1", "A5"):
                    for cls, d in next_after_arrival(e):
                        pdbl[cls][0] += d
                        pdbl[cls][1] += 1
            summ[f"mech_{key}"][name] = dict(m)
            summ[f"p_double_{key}"][name] = {k: dict(double=v[0], n=v[1]) for k, v in pdbl.items()}
    summ["pooled"] = cmp["pooled"]
    (out / "cont_summary.json").write_text(json.dumps(summ, indent=1))

    plt = setup()
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1.1, 0.9]})
    ax = axs[0]
    cells = [f"dual/{r}/any/L{L}" for r in ("A1", "A3", "A5") for L in (4, 8, 12)]
    x = np.arange(len(cells))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [cmp["cells"][c][n] for c in cells]
        xs = x + (i - (len(names) - 1) / 2) * w
        ax.bar(xs, vals, w * 0.92, color=SERIES[i], label=n)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.2, str(v), ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set_xticks(x, [c.split("/")[1] + " " + c.split("/")[-1] for c in cells], fontsize=7.5)
    ax.set_ylim(0, 26.5)
    ax.axhline(24, color=INK2, lw=0.6, ls=":")
    ax.set_ylabel("strict correct of 24")
    ax.set_title("(a) Dev pack, dual env")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=len(names), fontsize=7.5)

    ax = axs[1]
    rows = [(n, summ["mech_dev_dual"][n]) for n in names]
    for mi, m in enumerate(MECH_ORDER):
        vals = [r.get(m, 0) for _, r in rows]
        left = [sum(r.get(mm, 0) for mm in MECH_ORDER[:mi]) for _, r in rows]
        ax.barh(range(len(rows)), vals, left=left, color=SERIES[mi], label=MECH_LABEL[m].replace("\n", " "))
        for y, (v, l0) in enumerate(zip(vals, left)):
            if v >= 2:
                ax.text(l0 + v / 2, y, str(v), ha="center", va="center", fontsize=7, color="white")
    ax.set_yticks(range(len(rows)), [f"{n}\n({sum(v for k, v in r.items() if k != 'correct')} wrong / 144)"
                                     for n, r in rows], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("failed dual A1+A5 replays, L4-12")
    ax.set_title("(b) Mechanism of the first wrong report")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=6.5)

    ax = axs[2]
    for ci, (cls, lab) in enumerate((("early", "after accepted early jump"), ("on_time", "after on-time jump"))):
        ps, ds = [], []
        for n in names:
            d = summ["p_double_audit"][n].get(cls, {"double": 0, "n": 0})
            ps.append(d["double"] / d["n"] if d["n"] else np.nan)
            ds.append(d)
        xs = np.arange(len(names)) + (ci - 0.5) * 0.38
        ax.bar(xs, ps, 0.36, color=SERIES[[0, 1][ci]], label=lab)
        for xx, p, d in zip(xs, ps, ds):
            ax.text(xx, (0 if np.isnan(p) else p) + 0.004, f"{d['double']}/{d['n']}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90, color=INK2)
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set_ylim(0, 0.32)
    ax.set_ylabel("P(jump back onto the same landmark\non the next step)")
    ax.set_title("(c) Double jumps, training distribution")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "cont.png")
    print(out)
    print(json.dumps({k: summ[k] for k in ("mech_dev_dual", "mech_audit")}, indent=1))


if __name__ == "__main__":
    main()
