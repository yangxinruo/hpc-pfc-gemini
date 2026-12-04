"""Summary tables and figure of scripts.v35_replay_diag runs (dev-pack trace + training-distribution audits).

Reads the raw traces (pickles) of one dev-pack trace run and the step-0 / final audit runs, writes summary.json and
replay_diag.png into a new run directory. No simulation here.
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from hpcpfc_lab.analysis.plotstyle import INK2, SERIES, setup
from hpcpfc_lab.model.mec import JUMP
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from scripts.v35_replay_diag import (classify_a3, early_on_route, jump_events, label_audit, mechanism,
                                     next_after_arrival)

MECH_ORDER = ("double_after_early", "double_after_on_time", "back_while_walking", "late_walkthrough", "early_end",
              "other")
MECH_LABEL = {"double_after_early": "jumps again after an\naccepted early jump",
              "double_after_on_time": "jumps again after an\non-time jump",
              "back_while_walking": "jumps back while\nwalking away",
              "late_walkthrough": "late: walks through\nthe landmark",
              "early_end": "stops early", "other": "other"}


def mech_group(m):
    if m.startswith("double_after_early"):
        return "double_after_early"
    if m.startswith("double_after_on_time"):
        return "double_after_on_time"
    if m.startswith("back_while_walking"):
        return "back_while_walking"
    if m.startswith("late_walkthrough"):
        return "late_walkthrough"
    if m == "early_end":
        return "early_end"
    return "other"


def load(run, name):
    return pickle.loads((run / f"{name}_raw.pkl").read_bytes())


def timing_labels(eps):
    """The teacher's label and the training mask at the arrival jumps one step off its timing (A1 / A3 / A5).
    early: PFC jumped onto the next landmark before the teacher read it; late1: the teacher's arrival label came one
    step before PFC jumped (first step: PFC walked; second step: PFC jumped, as re-asked)."""
    out = defaultdict(Counter)
    for e in eps:
        if e["rule"] not in ("A1", "A3", "A5"):
            continue
        a = e["arr"]
        ev = jump_events(e)
        for x in ev:
            if x["cls"] == "early":
                o = out["early (PFC jumps)"]
                o["n"] += 1
                o["label walk"] += x["lab_cmd"] != JUMP
                o["used"] += x["used"]
            if x["cls"] == "late_missed":
                q = x["q"]
                if q + 1 < len(a["cmd"]) and a["cmd"][q + 1] == JUMP and a["cue"][q + 1] == x["lab_cue"]:
                    o = out["late by 1, step 1 (PFC walks)"]
                    o["n"] += 1
                    o["label walk"] += x["lab_cmd"] != JUMP
                    o["used"] += x["used"]
                    o2 = out["late by 1, step 2 (PFC jumps)"]
                    o2["n"] += 1
                    o2["label walk"] += a["lab_cmd"][q + 1] != JUMP
                    o2["used"] += bool(a["cmd_used"][q + 1])
                    o2["masked by pending mask"] += bool(a["m_pend"][q + 1])
    return {k: dict(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-run", type=Path, required=True)
    ap.add_argument("--audit-step0", type=Path, required=True)
    ap.add_argument("--audit-final", type=Path, required=True)
    ap.add_argument("--tag", default="v35_replay_diag_figs")
    args = ap.parse_args()
    pack = load(args.pack_run, "pack_trace")
    s0 = load(args.audit_step0, "audit_trace")
    fin = load(args.audit_final, "audit_trace")
    out = new_run_dir(args.tag)
    write_run_meta(out, {k: str(v) for k, v in vars(args).items()}, 0)

    summary = {}
    # 1. scores by suite / rule / L on the dev pack
    sc = defaultdict(lambda: [0, 0])
    for e in pack:
        k = f"{e['suite']}/{e['rule']}/L{e['L']}"
        sc[k][0] += e["correct"]
        sc[k][1] += 1
    summary["dev_scores"] = {k: dict(correct=v[0], n=v[1]) for k, v in sorted(sc.items())}

    # 2. mechanisms of failed replays
    def mech_table(eps, keep):
        t = defaultdict(Counter)
        ids = defaultdict(list)
        for e in eps:
            if e["rule"] in ("A1", "A5") and keep(e):
                m = mechanism(e)
                t[f"{e['rule']}/L{e['L']}"][m] += 1
                if m != "correct" and "id" in e:
                    ids[m].append(e["id"])
        return {k: dict(v) for k, v in sorted(t.items())}, {k: v for k, v in ids.items()}
    summary["mech_dev_dual"], summary["mech_dev_dual_ids"] = mech_table(pack, lambda e: e["suite"] == "dual")
    summary["mech_audit_final"], _ = mech_table(fin, lambda e: True)
    summary["mech_audit_step0"], _ = mech_table(s0, lambda e: True)

    # 3. P(jump back onto the same landmark on the next step | arrival class)
    def p_double(eps, keep):
        c = defaultdict(lambda: [0, 0])
        for e in eps:
            if e["rule"] in ("A1", "A5") and keep(e):
                for cls, dbl in next_after_arrival(e):
                    c[cls][0] += dbl
                    c[cls][1] += 1
        return {k: dict(double=v[0], n=v[1]) for k, v in c.items()}
    summary["p_double"] = {"dev dual (A1+A5, L4-12)": p_double(pack, lambda e: e["suite"] == "dual"),
                           "train dist., final (A1+A5, L2-8)": p_double(fin, lambda e: True),
                           "train dist., step 0 (A1+A5, L2-8)": p_double(s0, lambda e: True)}
    # 4. teacher labels at the off-timing arrival jumps, masks; full label audit
    summary["timing_labels"] = {"step0": timing_labels(s0), "final": timing_labels(fin),
                                "dev_dual": timing_labels([e for e in pack if e["suite"] == "dual"])}
    summary["label_audit"] = {"step0": label_audit(s0), "final": label_audit(fin)}
    summary["early_on_route"] = {name: dict(Counter(sum((early_on_route(e) for e in eps
                                                         if e["rule"] in ("A1", "A5")), [])))
                                 for name, eps in (("dev_dual", [e for e in pack if e["suite"] == "dual"]),
                                                   ("final", fin), ("step0", s0))}
    # 5. A3
    a3 = defaultdict(Counter)
    a3_off = defaultdict(Counter)
    for e in pack:
        if e["rule"] == "A3":
            r = classify_a3(e)
            a3[f"{e['suite']}/L{e['L']}"][r["kind"]] += 1
            if r["kind"] == "wrong_place":
                a3_off[f"{e['suite']}/L{e['L']}"][f"k{r['k']} off{r.get('slot_offset')}"] += 1
    summary["a3_dev"] = {k: dict(v) for k, v in sorted(a3.items())}
    summary["a3_dev_wrong_place"] = {k: dict(v) for k, v in sorted(a3_off.items())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: int(o)))

    # ---- figure ----
    plt = setup()
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
    # (a) dev scores
    ax = axs[0, 0]
    rules, Ls = ("A1", "A3", "A5"), (4, 8, 12)
    w = 0.13
    for si, suite in enumerate(("dual", "single")):
        for li, L in enumerate(Ls):
            vals = [summary["dev_scores"][f"{suite}/{r}/L{L}"]["correct"] for r in rules]
            xs = np.arange(3) + (si * 3 + li - 2.5) * w
            ax.bar(xs, vals, w * 0.92, color=SERIES[li], alpha=1.0 if suite == "dual" else 0.45,
                   label=f"{suite} L{L}")
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.3, str(v), ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(range(3), rules)
    ax.set_ylim(0, 27)
    ax.axhline(24, color=INK2, lw=0.6, ls=":")
    ax.set_ylabel("correct of 24 (strict)")
    ax.set_title("(a) Dev pack, ref-nine P2 seed 0: strict score")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.07), fontsize=7)

    # (b) failure mechanisms
    ax = axs[0, 1]
    def collect(t, Lkeep):
        c = Counter()
        for k, v in t.items():
            if int(k.split("/L")[1]) in Lkeep:
                for m, n in v.items():
                    if m != "correct":
                        c[mech_group(m)] += n
        return c
    sets = [("dev dual L8\n(12 of 48 wrong)", collect(summary["mech_dev_dual"], (8,))),
            ("dev dual L4-12\n(39 of 144 wrong)", collect(summary["mech_dev_dual"], (4, 8, 12))),
            ("train dist., final\nL2-8", collect(summary["mech_audit_final"], (2, 3, 4, 6, 8)))]
    for i, (name, c) in enumerate(sets):
        tot = sum(c.values())
        sets[i] = (name.replace("(39 of 144", f"({tot} of 144") if "L4-12" in name else
                   name + f"\n({tot} of {sum(1 for e in fin if e['rule'] in ('A1', 'A5'))} wrong)"
                   if "train" in name else name, c)
    left = np.zeros(len(sets))
    for mi, m in enumerate(MECH_ORDER):
        vals = np.array([c.get(m, 0) / max(sum(c.values()), 1) for _, c in sets])
        ax.barh(range(len(sets)), vals, left=left, color=SERIES[mi], label=MECH_LABEL[m].replace("\n", " "))
        for y, (v, l0, (_, c)) in enumerate(zip(vals, left, sets)):
            if v > 0.06:
                ax.text(l0 + v / 2, y, str(c.get(m, 0)), ha="center", va="center", fontsize=7, color="white")
        left += vals
    ax.set_yticks(range(len(sets)), [s[0] for s in sets], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of failed A1+A5 replays (counts inside)")
    ax.set_title("(b) Mechanism behind the first wrong report")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7)

    # (c) P(double jump | arrival class)
    ax = axs[1, 0]
    names = list(summary["p_double"])
    classes = ("early", "on_time", "late_done")
    for ci, cls in enumerate(classes):
        ps, ns = [], []
        for name in names:
            d = summary["p_double"][name].get(cls, {"double": 0, "n": 0})
            ps.append(d["double"] / d["n"] if d["n"] else np.nan)
            ns.append(d)
        xs = np.arange(len(names)) + (ci - 1) * 0.26
        ax.bar(xs, ps, 0.24, color=SERIES[[0, 1, 3][ci]],
               label={"early": "after accepted early jump", "on_time": "after on-time jump",
                      "late_done": "after late jump"}[cls])
        for x, p, d in zip(xs, ps, ns):
            ax.text(x, (0 if np.isnan(p) else p) + 0.004, f"{d['double']}/{d['n']}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90, color=INK2)
    ax.set_xticks(range(len(names)), [n.replace(" (", "\n(") for n in names], fontsize=7.5)
    ax.set_ylabel("P(jump back onto the same landmark\non the next step)")
    ax.set_title("(c) Double jumps follow accepted early jumps")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_ylim(0, 0.33)

    # (d) teacher labels at off-timing arrival jumps
    ax = axs[1, 1]
    rows = ("early (PFC jumps)", "late by 1, step 1 (PFC walks)", "late by 1, step 2 (PFC jumps)")
    for si, (stage, name) in enumerate((("step0", "step 0"), ("final", "final"))):
        tl = summary["timing_labels"][stage]
        used = [tl.get(r, {}).get("used", 0) for r in rows]
        n = [tl.get(r, {}).get("n", 0) for r in rows]
        ys = np.arange(3) + (si - 0.5) * 0.36
        ax.barh(ys, n, 0.34, color=SERIES[6], alpha=0.25 if si == 0 else 0.5)
        ax.barh(ys, used, 0.34, color=SERIES[6], alpha=0.75 if si == 0 else 1.0, label=f"{name}: label used")
        for y, u, m in zip(ys, used, n):
            ax.text(m + 4, y, f"{name}: {u}/{m} in loss", va="center", fontsize=7, color=INK2)
    lab = ["early jump\nteacher: walk, masked", "late by one, step 1\nteacher: JUMP (PFC walked)",
           "late by one, step 2\nteacher: JUMP (PFC jumped);\npending mask if blank<0.05"]
    ax.set_yticks(range(3), lab, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("arrival jumps, A1+A3+A5, 12 training batches (light bar: all; dark: label in the loss)")
    ax.set_title("(d) Teacher labels one step off its timing (Gemini masks)")
    ax.set_xlim(0, max(1, max(summary["timing_labels"]["step0"].get(r, {}).get("n", 0) for r in rows)) * 1.55)
    fig.tight_layout()
    fig.savefig(out / "replay_diag.png")
    print(out)
    print(json.dumps({k: summary[k] for k in ("p_double", "timing_labels", "early_on_route", "a3_dev",
                                              "a3_dev_wrong_place")}, indent=1, default=lambda o: int(o)))


if __name__ == "__main__":
    main()
