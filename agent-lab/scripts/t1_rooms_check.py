"""No-training check of the multi-room setting (hpcpfc_lab.t1_rooms_check): the training and test regions are disjoint,
the room schedule stays in the training region, and the scripted I-query and I-command (+ address readback) policies are
right in every evaluation room of both regions. Run this before training.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_rooms_check --config configs/t1_rooms/query_ring1d.json
    .venv/bin/python -m scripts.t1_rooms_check --config configs/t1_rooms/query_torus2d.json --seeds 0

Prints R1-R3 per seed and writes $HPC_PFC_RUNS/lab/<stamp>_t1_rooms_check_<config stem>/ with run_meta.json,
report.txt and summary.json. Figures: scripts/plot_t1_rooms.py --check-dirs <run dir> [<run dir>].
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.t1_query import load_t1_query_config, query_config_dict
from hpcpfc_lab.t1_rnn import build_world
from hpcpfc_lab.t1_rooms_check import evaluate_checks, run_checks


def format_report(per_seed: dict, checks: dict, conf, n_draws: int) -> str:
    seeds = list(per_seed)
    s0 = per_seed[seeds[0]]
    r0 = s0["region"]
    out = [f"seeds: {seeds}; grid periods {conf.hpc.periods}, dim {conf.hpc.dim}; room size {conf.t1.env_size}",
           f"training region {r0['train_region']} ({r0['n_train_lowers']} rooms, {r0['n_train_positions']} positions); "
           f"test region {r0['test_region']} ({r0['n_test_lowers']} rooms, {r0['n_test_positions']} positions); "
           f"range {r0['n_positions']} positions", ""]
    out.append("== checks")
    names = list(checks[seeds[0]])
    out.append(table(["check", "per seed"],
                     [[n, " ".join("PASS" if checks[s][n] else "FAIL" for s in seeds)] for n in names]))
    out.append("")
    out.append("== R1 phase combinations (the same for every seed): a subset of modules, the fraction of its phase "
               "combinations that occur in the training region, the fraction of test-region positions whose "
               "combination occurs there")
    out.append(table(["modules", "combinations", "seen in training", "test positions seen",
                      "seen in the config's room alone", "test positions seen (that room)"],
                     [[str(s["modules"]), str(s["n_combinations"]), f"{s['frac_seen_in_training']:.3f}",
                       f"{s['frac_test_positions_seen']:.3f}", f"{h['frac_seen_in_training']:.3f}",
                       f"{h['frac_test_positions_seen']:.3f}"] for s, h in zip(r0["subsets"], r0["home_subsets"])]))
    out.append("")
    out.append(f"== R2 room schedule over {n_draws} batches (a new room per batch)")
    get = lambda k: stats([per_seed[s]["schedule"][k] for s in seeds])
    out.append(f"distinct rooms {get('n_distinct_rooms')}; inside the training region {get('frac_drawn_inside_train_region')}; "
               f"touching the test region {get('frac_drawn_touching_test_region')}; training positions visited "
               f"{get('frac_train_positions_visited')}")
    rows = []
    for i, q in enumerate(s0["schedule"]["pools"]):
        rows.append([str(q["n_rooms"]), " ".join(str(per_seed[s]["schedule"]["pools"][i]["inside_train_region"])
                                                 for s in seeds),
                     stats([per_seed[s]["schedule"]["pools"][i]["frac_train_positions_covered"] for s in seeds])])
    out.append(table(["pool size", "inside the training region", "training positions covered"], rows))
    out.append("pools: fraction of each subset's phase combinations shown by the pool's rooms / fraction of test-region "
               "positions whose combination they show (mean over seeds)")
    subs = [s["modules"] for s in s0["schedule"]["pools"][0]["subsets"]]
    rows = []
    for i, q in enumerate(s0["schedule"]["pools"]):
        cells = []
        for j in range(len(subs)):
            a = np.mean([per_seed[s]["schedule"]["pools"][i]["subsets"][j]["frac_seen_in_training"] for s in seeds])
            b = np.mean([per_seed[s]["schedule"]["pools"][i]["subsets"][j]["frac_test_positions_seen"] for s in seeds])
            cells.append(f"{a:.2f} / {b:.2f}")
        rows.append([str(q["n_rooms"])] + cells)
    out.append(table(["pool size"] + [str(m) for m in subs], rows))
    out.append("")
    out.append("== R3 scripted policies in every room (minimum over the rooms of a set, then over seeds)")
    rows = []
    for name in s0["scripted"]:
        rs = [x for s in seeds for x in per_seed[s]["scripted"][name]]
        rows.append([name, str(len(rs)), f"{min(min(x['query'].values()) for x in rs):.3f}",
                     f"{min(x['icommand']['closed']['acc'] for x in rs):.3f}",
                     f"{min(x['icommand']['cut_address']['acc'] for x in rs):.3f}",
                     f"{max(x['memory']['max_err_s_vs_bridge'] for x in rs):.1e}"])
    out.append(table(["rooms", "n (all seeds)", "I-query teacher / closed / hard", "I-command + address",
                      "address cut", "max |memory s - bridge s_hat|"], rows))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="a configs/t1_rooms/query_*.json config")
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--n-draws", type=int, default=None, help="batches of the schedule check (default: train.n_steps)")
    ap.add_argument("--pools", type=int, nargs="*", default=[4, 16, 64], help="pool sizes of the schedule check")
    ap.add_argument("--tag", default=None, help="run directory tag (default: t1_rooms_check_<config stem>)")
    args = ap.parse_args()

    conf, raw = load_t1_query_config(args.config)
    seeds = args.seeds if args.seeds else list(conf.seeds)
    n_draws = args.n_draws or conf.train.n_steps
    run_dir = new_run_dir(args.tag or f"t1_rooms_check_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**query_config_dict(conf), "config_path": args.config, "n_draws": n_draws,
                                    "pools": args.pools}, seed=seeds)
    print(f"run directory: {run_dir}", flush=True)

    per_seed, checks = {}, {}
    for s in seeds:
        t0 = time.time()
        world = build_world(conf, s)
        print(f"-- seed {s}", flush=True)
        per_seed[s] = run_checks(world, n_draws, args.pools, log=lambda m: print(m, flush=True))
        checks[s] = evaluate_checks(per_seed[s], conf.check.tol32)
        print(f"seed {s}: {sum(checks[s].values())}/{len(checks[s])} checks pass ({time.time() - t0:.0f} s)",
              flush=True)
    report = format_report(per_seed, checks, conf, n_draws)
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "summary.json").write_text(json.dumps({"per_seed": {str(s): v for s, v in per_seed.items()},
                                                      "checks": {str(s): v for s, v in checks.items()},
                                                      "config_path": args.config, "n_draws": n_draws},
                                                     indent=1, default=jsonable))
    print("\n" + report)
    print(f"wrote {run_dir}")
    if not all(all(c.values()) for c in checks.values()):
        raise SystemExit("some checks failed")


if __name__ == "__main__":
    main()
