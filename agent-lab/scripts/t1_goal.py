"""T1 second form with hand-set PFCs, no training (hpcpfc_lab.t1_goal_check): variant 1 "jump by content"
(cue noise f, control: no pattern completion) and variant 2 "walk until it matches" (readback rank,
target noise f, imagined-velocity noise q, control: a never-stored target).

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_goal --config configs/t1_goal/ring1d.json
    .venv/bin/python -m scripts.t1_goal --config configs/t1_goal/torus2d.json --seeds 0

Prints tables and the construction checks C1-C9 per seed, and writes
$HPC_PFC_RUNS/lab/<stamp>_t1_goal_<config stem>/ with run_meta.json, report.txt, summary.json and
outputs_seed<s>.npz (queries, per-query recall / mismatch / correctness, variant 2 stops, an example
trace). Figures: scripts/plot_t1_goal.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.t1_goal_check import V2_OUTCOMES, evaluate, load_t1_goal_config, run_t1_goal


def mean(values) -> str:
    vals = [v for v in values if v is not None]
    return "-" if not vals else f"{np.mean(vals):.3f}"


def _cond(S: list[dict], variant: str, name: str) -> list[dict]:
    """One condition's row across seeds."""
    return [next(c for c in s[variant] if c["name"] == name) for s in S]


def _median(q) -> float | None:
    return None if q is None else q[1]


def format_report(per_seed: dict, checks: dict, cfg, t1p, prm) -> str:
    seeds = list(per_seed)
    S = [per_seed[s] for s in seeds]
    s0 = S[0]
    names = s0["readbacks"]
    low = [nm for nm in names if nm != "full"]
    ks = s0["k_values"]
    out = [f"seeds: {seeds}  (integers are listed per seed; a+-b is mean+-sd over seeds; plain 0.123 is the mean)",
           f"grid: periods {cfg.periods}, dim {cfg.dim}; Np {cfg.n_place}, Ns {cfg.n_sensory}, c {cfg.conn_prob}, "
           f"theta {cfg.theta}, n_iter {cfg.n_iter}; environment size {t1p.env_size} (L = {s0['n_env']}, "
           f"L/Np = {s0['env_over_Np']:.2f}); {t1p.n_per_k} queries per k, k in {ks}",
           "variant 1 (jump): X = item at the start A, in LEC with pattern completion -> MEC jumps; then k steps v = d "
           "with LEC cleared; answer = nearest candidate template (ideal decoder over the environment's items)",
           f"variant 2 (seek): X = item at start + k d, in LEC as CA1's target only; v = d each step; stop at the first "
           f"mismatch estimate <= theta = {s0['theta']}; at most {s0['max_steps']} steps; answer = steps taken",
           f"readbacks: full = [s_hat; e]; rN = V^T [s_hat; e] with random V of rank N; chance (v1) = 1/L = "
           f"{s0['chance']:.4f}; best constant answer (v2) = {s0['v2_best_constant']:.3f}",
           ""]

    # variant 1 ---------------------------------------------------------------------------------
    v1_names = [c["name"] for c in s0["variant1"]]
    out.append("== variant 1 (jump by content): recall and answers")
    rows = []
    for nm in v1_names:
        rs = _cond(S, "variant1", nm)
        rows.append([nm, stats([r["recall_ok"] for r in rs]), stats([r["recall_wrong_in_env"] for r in rs]),
                     stats([r["recall_wrong_out_env"] for r in rs]), stats([r["acc"]["full"] for r in rs]),
                     stats([r["right_despite_wrong_recall"]["full"] for r in rs])])
    out.append(table(["condition", "recall right", "wrong, in env", "wrong, out of env", "answer right (full)",
                      "right despite wrong recall"], rows))
    out.append("recall right = MEC lands on A; 'right despite wrong recall' is a share of all queries.\n")

    out.append("answer accuracy by readback")
    rows = []
    for nm in v1_names[:-1]:
        rs = _cond(S, "variant1", nm)
        rows.append([nm] + [mean([r["acc"][rb] for r in rs]) for rb in names])
    out.append(table(["condition"] + names, rows))
    out.append("")

    out.append("jump mismatch ||e||^2 / Ns at the recalled address (full readback; median over queries, mean over "
               "seeds) and AUC of detecting a wrong recall from the mismatch estimate, by readback")
    rows = []
    for nm in v1_names[:-1]:
        rs = _cond(S, "variant1", nm)
        rows.append([nm, stats([r["n_recall_wrong"] for r in rs]),
                     mean([_median(r["mismatch_ok"]["full"]) for r in rs]),
                     mean([_median(r["mismatch_wrong"]["full"]) for r in rs])]
                    + [mean([r["auc_detect_wrong"][rb] for r in rs]) for rb in names])
    out.append(table(["condition", "n wrong", "right recall", "wrong recall"] + [f"AUC {rb}" for rb in names], rows))
    out.append("a right recall gives 4 * (flipped cue bits) / Ns ~ 4 f (the cue itself is CA1's target).\n")

    # variant 2 ---------------------------------------------------------------------------------
    out.append("== variant 2 (walk until it matches), exact: P(stop exactly at the target at step k)  sim (pred)")
    ex = _cond(S, "variant2", "exact")
    rows = []
    for i, k in enumerate(ks):
        rows.append([str(k)] + [f"{mean([r['by_k'][i]['right'][rb] for r in ex])} ({mean([r['pred_right'][rb][i] for r in ex])})"
                                for rb in names])
    out.append(table(["k"] + names, rows))
    out.append("pred = p_v2_right (the target's projection W^T x is shared by every step of a walk); the draft's "
               "independent-steps approximation p_v2_right_indep:")
    rows = [[str(k)] + [mean([r["pred_right_indep"][rb][i] for r in ex]) for rb in low] for i, k in enumerate(ks)]
    out.append(table(["k"] + low, rows))
    out.append("")
    out.append("exact, outcomes (share of all queries) by readback")
    rows = [[o] + [mean([r["total"][o][rb] for r in ex]) for rb in names] for o in V2_OUTCOMES]
    out.append(table(["outcome"] + names, rows))
    out.append("")

    f_names = ["exact"] + [c["name"] for c in s0["variant2"] if c["name"].startswith("f=")]
    out.append("== variant 2, target noise f: P(right) over all k by readback  sim (pred); estimate at the target "
               "(full: 4 * flipped bits / Ns)")
    rows = []
    for nm in f_names:
        rs = _cond(S, "variant2", nm)
        rows.append([nm, mean([_median(r["est_at_target"]) for r in rs])]
                    + [f"{mean([r['total']['right'][rb] for r in rs])} ({mean([np.mean(r['pred_right'][rb]) for r in rs])})"
                       for rb in names])
    out.append(table(["condition", "est at target"] + names, rows))
    out.append("outcomes (full readback)")
    rows = []
    for nm in f_names:
        rs = _cond(S, "variant2", nm)
        rows.append([nm] + [stats([r["total"][o]["full"] for r in rs]) for o in V2_OUTCOMES])
    out.append(table(["condition"] + list(V2_OUTCOMES), rows))
    out.append("")

    q_names = [c["name"] for c in s0["variant2"] if c["name"].startswith("q=")]
    out.append("== variant 2, imagined-velocity noise q (full readback): P(right) by k  sim (pred = P(first reaching "
               "the target at step k))")
    cols = [_cond(S, "variant2", nm) for nm in q_names]
    rows = []
    for i, k in enumerate(ks):
        rows.append([str(k)] + [f"{stats([r['by_k'][i]['right']['full'] for r in c])} ({c[0]['pred_right']['full'][i]:.3f})"
                                for c in cols])
    out.append(table(["k"] + q_names, rows))
    out.append("outcomes (full readback)")
    rows = [[nm] + [stats([r["total"][o]["full"] for r in c]) for o in V2_OUTCOMES] for nm, c in zip(q_names, cols)]
    out.append(table(["condition"] + list(V2_OUTCOMES), rows))
    out.append(f"P(right) over all k by readback")
    rows = [[nm] + [mean([r["total"]["right"][rb] for r in c]) for rb in names] for nm, c in zip(q_names, cols)]
    out.append(table(["condition"] + names, rows))
    out.append("")

    nv = _cond(S, "variant2", "novel_target")
    out.append("== variant 2, control: a never-stored target. Stops (all false) by readback")
    rows = [[o] + [mean([r["total"][o][rb] for r in nv]) for rb in names]
            for o in ("false_in_env", "false_out_env", "not_found")]
    out.append(table(["outcome"] + names, rows))
    out.append("")

    out.append("== construction checks")
    first = checks[seeds[0]]
    rows = []
    for i, r in enumerate(first):
        marks = ["PASS" if checks[s][i]["passed"] else "FAIL" for s in seeds]
        rows.append([r["id"], r["desc"], " ".join(marks)])
    out.append(table(["id", "check", "per seed"], rows))
    for s in seeds:
        out.append(f"seed {s}: " + "; ".join(f"{r['id']} {r['detail']}" for r in checks[s] if r["detail"]))
        for r in checks[s]:
            if not r["passed"]:
                out.append(f"seed {s} {r['id']} FAILED: {r['desc']} ({r['detail']})")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--tag", default=None, help="run directory tag (default: t1_goal_<config stem>)")
    args = ap.parse_args()

    cfg, t1p, prm, seeds, raw = load_t1_goal_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"t1_goal_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**raw, "config_path": args.config}, seed=seeds)
    print(f"run directory: {run_dir}", flush=True)

    per_seed, checks = {}, {}
    for s in seeds:
        t0 = time.time()
        summary, arrays = run_t1_goal(cfg, t1p, prm, np.random.default_rng(s))
        per_seed[s] = summary
        checks[s] = evaluate(summary)
        np.savez_compressed(run_dir / f"outputs_seed{s}.npz", **arrays)
        print(f"seed {s}: {time.time() - t0:.1f} s, {sum(not r['passed'] for r in checks[s])} failed checks",
              flush=True)

    report = format_report(per_seed, checks, cfg, t1p, prm)
    print("\n" + report)
    (run_dir / "report.txt").write_text(report + "\n")
    all_pass = all(r["passed"] for s in seeds for r in checks[s])
    result = {"config": raw, "seeds": seeds, "per_seed": {str(s): per_seed[s] for s in seeds},
              "checks": {str(s): checks[s] for s in seeds}, "all_checks_pass": all_pass}
    (run_dir / "summary.json").write_text(json.dumps(result, indent=1, default=jsonable))
    print(f"\nall construction checks pass: {all_pass}")
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
