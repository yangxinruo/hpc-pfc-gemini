"""T1 first form with the hand-set PFC, no training (hpcpfc_lab.t1_handset_check): the ceiling,
two controls (velocity channel cut, readback cut) and imagined-velocity noise.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_handset --config configs/t1/ring1d.json
    .venv/bin/python -m scripts.t1_handset --config configs/t1/torus2d.json --seeds 0

Prints tables (mean +- sd over seeds) and the construction checks H1-H6 per seed, and writes
$HPC_PFC_RUNS/lab/<stamp>_t1_handset_<config stem>/ with run_meta.json, report.txt, summary.json and
outputs_seed<s>.npz (queries, per-query correctness, example paths). Figures: scripts/plot_t1_handset.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.t1_handset_check import evaluate, load_t1_config, run_t1_handset


def _cond(S: list[dict], name: str) -> list[list[dict]]:
    """by_k rows of one condition across seeds: [[seed0 row, seed1 row, ...] per k]."""
    per_seed = [next(c for c in s["conditions"] if c["name"] == name)["by_k"] for s in S]
    return [list(rs) for rs in zip(*per_seed)]


def format_report(per_seed: dict, checks: dict, cfg, t1p, prm) -> str:
    seeds = list(per_seed)
    S = [per_seed[s] for s in seeds]
    s0 = S[0]
    names = s0["readbacks"]
    out = [f"seeds: {seeds}  (integers are listed per seed; floats are mean+-sd over seeds)",
           f"grid: periods {cfg.periods}, dim {cfg.dim}; Np {cfg.n_place}, Ns {cfg.n_sensory}, c {cfg.conn_prob}, "
           f"theta {cfg.theta}; environment size {t1p.env_size} (L = {s0['n_env']}, L/Np = {s0['env_over_Np']:.2f}); "
           f"{t1p.n_per_k} queries per k",
           "hand-set PFC: v = d for k steps, mode retrieve, x = 0 (e = -s_hat); answer = nearest candidate "
           "template in readback space (ideal decoder over the environment's items)",
           f"readbacks: full = [s_hat; e]; rN = V^T [s_hat; e] with random V of rank N; chance = 1/L = {s0['chance']:.4f}",
           ""]

    out.append("== exact imagined velocity: accuracy by readback, and HPC-level bit errors of sign(s_hat)")
    rows = []
    for rs in _cond(S, "exact"):
        rows.append([str(rs[0]["k"])] + [stats([r["acc"][nm] for r in rs]) for nm in names]
                    + [stats([r["addr_ok"] for r in rs]), stats([r["bit_err_max"] for r in rs])])
    out.append(table(["k"] + [f"acc {nm}" for nm in names] + ["address right", "bit err max"], rows))
    out.append("")

    out.append("== controls (full readback)")
    rows = []
    for rv, rr, re in zip(_cond(S, "cut_velocity"), _cond(S, "cut_readback"), _cond(S, "exact")):
        rows.append([str(rv[0]["k"]), stats([r["acc"]["full"] for r in re]), stats([r["acc"]["full"] for r in rv]),
                     stats([r["acc"]["full"] for r in rr]), stats([r["best_constant"] for r in rr])])
    out.append(table(["k", "exact", "cut velocity (v = 0)", "cut readback (zeros)", "best constant answer"], rows))
    out.append("best constant answer: the share of the most frequent answer among this k's queries, the most a "
               "decoder without information can get.\n")

    noisy = [c["name"] for c in s0["conditions"] if c["q"] is not None]
    out.append("== imagined velocity with velocity noise q: accuracy (full readback) vs P(net extra displacement = 0)")
    header = ["k"]
    for nm in noisy:
        header += [f"{nm} acc", "pred"]
    cols = [_cond(S, nm) for nm in noisy]
    rows = []
    for i in range(len(cols[0])):
        row = [str(cols[0][i][0]["k"])]
        for c in cols:
            row += [stats([r["acc"]["full"] for r in c[i]]), f"{c[i][0]['p_zero']:.3f}"]
        rows.append(row)
    out.append(table(header, rows))
    out.append("")
    out.append("final address wrong: inside the environment / outside (fraction of queries)")
    header = ["k"] + [f"{nm} in / out" for nm in noisy]
    rows = []
    for i in range(len(cols[0])):
        rows.append([str(cols[0][i][0]["k"])]
                    + [f"{stats([r['addr_wrong_in_env'] for r in c[i]])} / {stats([r['addr_wrong_out_env'] for r in c[i]])}"
                       for c in cols])
    out.append(table(header, rows))
    out.append("")
    k_last = cols[0][-1][0]["k"]
    out.append(f"accuracy by readback at k = {k_last}:")
    rows = [[nm] + [stats([r["acc"][rb] for r in c[-1]]) for rb in names] for nm, c in zip(noisy, cols)]
    out.append(table(["condition"] + names, rows))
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
    ap.add_argument("--tag", default=None, help="run directory tag (default: t1_handset_<config stem>)")
    args = ap.parse_args()

    cfg, t1p, prm, seeds, raw = load_t1_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"t1_handset_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**raw, "config_path": args.config}, seed=seeds)
    print(f"run directory: {run_dir}", flush=True)

    per_seed, checks = {}, {}
    for s in seeds:
        t0 = time.time()
        summary, arrays = run_t1_handset(cfg, t1p, prm, np.random.default_rng(s))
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
