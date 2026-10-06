"""No-training check of the I-query condition on T1's first form (hpcpfc_lab.t1_query_check): the memory holds the same
episode as I-command's HPC, a hand-set query reaches the ceiling through the rollout a trained PFC uses, and how much
rank a hand-set query needs. Run this before training.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_query_check --config configs/t1_query/ring1d.json
    .venv/bin/python -m scripts.t1_query_check --config configs/t1_query/torus2d.json --seeds 0

Prints the checks Q1-Q6 per seed and writes $HPC_PFC_RUNS/lab/<stamp>_t1_query_check_<config stem>/ with run_meta.json,
report.txt and summary.json. Figures: scripts/plot_t1_query.py --check-dirs <run dir> [<run dir>].
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.t1_query import load_t1_query_config, query_config_dict
from hpcpfc_lab.t1_query_check import evaluate_checks, run_checks
from hpcpfc_lab.t1_rnn import build_world


def format_report(per_seed: dict, checks: dict, conf) -> str:
    seeds = list(per_seed)
    s0 = per_seed[seeds[0]]
    out = [f"seeds: {seeds}",
           f"grid: periods {conf.hpc.periods}, dim {conf.hpc.dim} (n_grid {s0['n_grid']}); Ns {conf.hpc.n_sensory}; "
           f"room size {conf.t1.env_size} ({s0['n_slots']} slots); K = {conf.task.n_items}; keys {conf.query.keys}; "
           f"score_scale {conf.query.score_scale}; check set {s0['n_trials']} queries in {conf.check.n_envs} placements",
           "beta = the target's score of a hand-set address query; scripted policy: shifts the address readback by d, "
           f"counts k, beta {conf.check.scripted_beta:g}, answer = matched filter on s_hat", ""]
    out.append("== checks")
    names = list(checks[seeds[0]])
    out.append(table(["check", "per seed"],
                     [[n, " ".join("PASS" if checks[s][n] else "FAIL" for s in seeds)] for n in names]))
    out.append("Q1: " + "; ".join(f"seed {s}: max |g - code| {per_seed[s]['memory']['max_err_g']:.1e}, max |s - bridge "
                                  f"s_hat| {per_seed[s]['memory']['max_err_s_vs_bridge']:.1e}" for s in seeds))
    out.append("")
    out.append("== Q2 full-rank address query vs beta (all slots of the check placements; mean over seeds)")
    rows = []
    for i, r in enumerate(s0["beta"]):
        rows.append([f"{r['beta']:g}"] + [stats([per_seed[s]["beta"][i][c] for s in seeds])
                                           for c in ("argmax_ok", "att_target_mean", "att_target_min", "answer_ok")])
    out.append(table(["beta", "argmax = target", "attention on target", "min attention", "soft read answers right"],
                     rows))
    out.append("")
    out.append(f"== Q3 rank-r hand-set query B B^T g_target: fraction of slots it selects (argmax); attention on the "
               f"target at beta {conf.check.scripted_beta:g}")
    rows = []
    for kind in ("fourier", "pca", "random"):
        for i, r in enumerate(s0["rank"][kind]):
            rows.append([kind, str(r["rank"]), stats([per_seed[s]["rank"][kind][i]["frac"] for s in seeds]),
                         stats([per_seed[s]["rank"][kind][i]["att_target_mean"] for s in seeds])])
    out.append(table(["basis", "rank", "selectable", "attention on target"], rows))
    out.append("")
    out.append("== Q4 scripted policy through the rollout (mean over seeds)")
    rows = []
    for name in s0["scripted"]["conditions"]:
        get = lambda s, c: per_seed[s]["scripted"]["conditions"][name][c]
        rows.append([name] + [stats([get(s, c) for s in seeds])
                              for c in ("acc", "addr_ok", "answer_is_start_item", "att_final")])
    out.append(table(["condition", "answer right", "last slot = destination", "answer = start item",
                      "attention on destination"], rows))
    out.append("closed (soft) by beta: " + "; ".join(
        f"{r['beta']:g}: {stats([per_seed[s]['scripted']['closed_by_beta'][i]['acc'] for s in seeds])} "
        f"(att {stats([per_seed[s]['scripted']['closed_by_beta'][i]['att_final'] for s in seeds])})"
        for i, r in enumerate(s0["scripted"]["closed_by_beta"])))
    out.append("")
    out.append(f"== Q5 new room at {s0['new_room']['lower']}: answer right "
               f"{stats([per_seed[s]['new_room']['acc'] for s in seeds])}; same relative queries as the training room: "
               f"{stats([per_seed[s]['new_room']['same_relative_queries'] for s in seeds])}")
    out.append(f"== Q6 I-command scripted with the address readback: closed "
               f"{stats([per_seed[s]['icommand']['closed']['acc'] for s in seeds])}, address cut "
               f"{stats([per_seed[s]['icommand']['cut_address']['acc'] for s in seeds])}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--tag", default=None, help="run directory tag (default: t1_query_check_<config stem>)")
    args = ap.parse_args()

    conf, raw = load_t1_query_config(args.config)
    seeds = args.seeds if args.seeds else list(conf.seeds)
    run_dir = new_run_dir(args.tag or f"t1_query_check_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**query_config_dict(conf), "config_path": args.config}, seed=seeds)
    print(f"run directory: {run_dir}", flush=True)

    per_seed, checks = {}, {}
    for s in seeds:
        t0 = time.time()
        world = build_world(conf, s)
        print(f"-- seed {s}", flush=True)
        per_seed[s] = run_checks(world, log=lambda m: print(m, flush=True))
        checks[s] = evaluate_checks(per_seed[s], conf.check.tol32)
        print(f"seed {s}: {sum(checks[s].values())}/{len(checks[s])} checks pass ({time.time() - t0:.0f} s)",
              flush=True)
    report = format_report(per_seed, checks, conf)
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "summary.json").write_text(json.dumps({"per_seed": {str(s): v for s, v in per_seed.items()},
                                                      "checks": {str(s): v for s, v in checks.items()},
                                                      "config_path": args.config}, indent=1, default=jsonable))
    print("\n" + report)
    print(f"wrote {run_dir}")
    if not all(all(c.values()) for c in checks.values()):
        raise SystemExit("some checks failed")


if __name__ == "__main__":
    main()
