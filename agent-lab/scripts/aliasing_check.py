"""Aliasing check without training: one item bound at two positions; where does cue recall land?

Run from agent-lab/:
    .venv/bin/python -m scripts.aliasing_check --config configs/aliasing/ring1d.json
    .venv/bin/python -m scripts.aliasing_check --config configs/aliasing/torus2d.json --seeds 0

Prints tables (mean +- sd over seeds) and the construction checks C1-C4 per seed,
and writes $HPC_PFC_RUNS/lab/<stamp>_aliasing_<config stem>/ with run_meta.json,
report.txt, summary.json and outputs_seed<s>.npz (per-pair records).
Figures: scripts/plot_aliasing.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.hpc.aliasing_check import OUTCOMES, evaluate, load_aliasing_config, run_aliasing
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table


def format_report(per_seed: dict, checks: dict, cfg, prm) -> str:
    seeds = list(per_seed)
    S = [per_seed[s] for s in seeds]
    out = [f"seeds: {seeds}  (integers are listed per seed; floats are mean+-sd over seeds)",
           f"grid: periods {cfg.periods}, dim {cfg.dim}; Np {cfg.n_place}, Ns {cfg.n_sensory}, "
           f"c {cfg.conn_prob}, theta {cfg.theta}; environment size {prm.env_size} "
           f"(L = {S[0]['n_positions']}, L/Np = {S[0]['n_over_Np']:.2f})",
           f"control without aliasing: item -> position accuracy {stats([s['control_item2pos_acc'] for s in S])}, "
           f"non-fixed points in the environment {stats([s['n_nonfixed_env'] for s in S])}", ""]

    rows_d = [[s["by_d"][i] for s in S] for i in range(len(S[0]["by_d"]))]
    later = [f"same_outcome_iter{t}" for t in prm.n_iter_values[1:]]
    cols = ([("d", "d"), ("pairs", "n_pairs")] + [(o, f"frac_{o}") for o in OUTCOMES] +
            [("indep_chimera", "independent_chimera_ref"), ("item_ok", "frac_item_correct"),
             ("first_wins", "first_visited_wins"), ("larger_norm_wins", "larger_norm_wins"),
             ("chim_in_env", "chimera_in_env"), ("chim_dist_med", "chimera_dist_median"),
             ("chim_dist_min", "chimera_dist_min")] + [(k.replace("same_outcome_", "same_"), k) for k in later])
    out.append(f"== outcome of a clean cue of a shared item, by d (modules in which A and B differ); "
               f"n_iter = {prm.n_iter_values[0]}")
    out.append(table([c[0] for c in cols], [[stats([r[k] for r in rs]) for _, k in cols] for rs in rows_d]))
    out.append("A / B: back at the position visited first / second; chimera: every module phase from A or B, "
               "but neither; other: some phase from neither.")
    out.append("indep_chimera: 1 - 2^(1-d), the chimera fraction if each differing module picked A or B "
               "independently with p = 1/2.")
    out.append("item_ok: the read-out item equals the shared item; first_wins / larger_norm_wins: among A/B "
               "outcomes, the first-visited / larger-|p| position wins;")
    out.append("chim_in_env: chimeras landing on another position of the environment; chim_dist: L1 distance "
               "to the nearer of A and B; same_iterN: outcome unchanged with N iterations.\n")

    rows = []
    for rs in rows_d:
        for j, b in enumerate(rs[0]["by_distance"]):
            bs = [r["by_distance"][j] for r in rs]
            rows.append([str(rs[0]["d"]), f"[{b['lo']}, {b['hi']})", stats([x["n_pairs"] for x in bs])] +
                        [stats([x[f"frac_{o}"] for x in bs]) for o in OUTCOMES])
    out.append("== by A-B distance")
    out.append(table(["d", "distance", "pairs"] + list(OUTCOMES), rows) + "\n")

    rows = []
    for rs in rows_d:
        for j, g in enumerate(rs[0]["by_norm_diff"]):
            gs = [r["by_norm_diff"][j] for r in rs]
            rows.append([str(rs[0]["d"]), str(j + 1), stats([x["n_pairs"] for x in gs]),
                         f"{np.mean([x['norm_diff_lo'] for x in gs]):.3g}-{np.mean([x['norm_diff_hi'] for x in gs]):.3g}"] +
                        [stats([x[f"frac_{o}"] for x in gs]) for o in OUTCOMES])
    out.append("== by place-state norm difference | |p_A| - |p_B| | (equal-count groups, 1 = most similar norms)")
    out.append(table(["d", "group", "pairs", "norm diff"] + list(OUTCOMES), rows) + "\n")

    out.append("== construction checks")
    first = checks[seeds[0]]
    rows = []
    for i, r in enumerate(first):
        marks = ["n.a." if checks[s][i]["passed"] is None else ("PASS" if checks[s][i]["passed"] else "FAIL")
                 for s in seeds]
        rows.append([r["id"], r["desc"], " ".join(marks)])
    out.append(table(["id", "check", "per seed"], rows))
    for s in seeds:
        for r in checks[s]:
            if r["passed"] is False:
                out.append(f"seed {s} {r['id']} FAILED: {r['desc']} ({r['detail']})")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--tag", default=None, help="run directory tag (default: aliasing_<config stem>)")
    args = ap.parse_args()

    cfg, prm, seeds, raw = load_aliasing_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"aliasing_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**raw, "config_path": args.config}, seed=seeds)
    print(f"run directory: {run_dir}")

    per_seed, checks = {}, {}
    for s in seeds:
        t0 = time.time()
        summary, arrays = run_aliasing(cfg, prm, np.random.default_rng(s))
        per_seed[s] = summary
        checks[s] = evaluate(summary, cfg)
        np.savez_compressed(run_dir / f"outputs_seed{s}.npz", **arrays)
        print(f"seed {s}: {time.time() - t0:.1f} s, {sum(r['passed'] is False for r in checks[s])} failed checks")

    report = format_report(per_seed, checks, cfg, prm)
    print("\n" + report)
    (run_dir / "report.txt").write_text(report + "\n")
    all_pass = all(r["passed"] is not False for s in seeds for r in checks[s])
    result = {"config": raw, "seeds": seeds, "per_seed": {str(s): per_seed[s] for s in seeds},
              "checks": {str(s): checks[s] for s in seeds}, "all_checks_pass": all_pass}
    (run_dir / "summary.json").write_text(json.dumps(result, indent=1, default=jsonable))
    print(f"\nall construction checks pass: {all_pass}")
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
