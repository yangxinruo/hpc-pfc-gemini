"""No-training check of the torch <-> numpy HPC bridge for the trained PFC (hpcpfc_lab.t1_rnn_check):
the bridge reproduces interface.HPCLoop step by step, and a hand-written policy reaches the hand-set
ceiling through the rollout a trained PFC will use. Run this before training.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_rnn_bridge_check --config configs/t1_rnn/ring1d.json
    .venv/bin/python -m scripts.t1_rnn_bridge_check --config configs/t1_rnn/torus2d.json --seeds 0

Prints the checks B1-B9 per seed and the scripted policy under velocity noise, and writes
$HPC_PFC_RUNS/lab/<stamp>_t1_rnn_bridge_<config stem>/ with run_meta.json, report.txt, summary.json and
outputs_seed<s>.npz.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.t1_rnn import build_world, config_dict, load_t1_rnn_config
from hpcpfc_lab.t1_rnn_check import bridge_check, evaluate_checks


def format_report(per_seed: dict, checks: dict, conf) -> str:
    seeds = list(per_seed)
    s0 = per_seed[seeds[0]]
    out = [f"seeds: {seeds}",
           f"grid: periods {conf.hpc.periods}, dim {conf.hpc.dim}; Np {conf.hpc.n_place}, Ns {conf.hpc.n_sensory}; "
           f"room size {conf.t1.env_size}; vocabulary K = {conf.task.n_items}; {s0['n_envs']} placements, "
           f"{s0['n_trials']} trials (k = {conf.test_k[0]}..{conf.test_k[-1]}), horizon {s0['horizon']}",
           "scripted policy: v = d for k steps then stay (from the cue); answer = argmax_i <vocab_i, s_hat>", ""]
    out.append("== construction checks")
    first = checks[seeds[0]]
    rows = [[r["id"], r["desc"], " ".join("PASS" if checks[s][i]["passed"] else "FAIL" for s in seeds)]
            for i, r in enumerate(first)]
    out.append(table(["id", "check", "per seed"], rows))
    for s in seeds:
        out.append(f"seed {s}: " + "; ".join(f"{r['id']} {r['detail']}" for r in checks[s] if r["detail"]))
    out.append("")
    out.append("== scripted policy, closed loop, velocity noise on moving steps: accuracy vs P(net extra moves = 0)")
    qs = sorted({r["q"] for r in s0["scripted_noise"]})
    ks = sorted({r["k"] for r in s0["scripted_noise"]})
    get = lambda s, q, k, key: next(r[key] for r in per_seed[s]["scripted_noise"] if r["q"] == q and r["k"] == k)
    header = ["k"] + sum([[f"q={q:g} acc", "pred"] for q in qs], [])
    rows = [[str(k)] + sum([[stats([get(s, q, k, "acc") for s in seeds]), f"{get(seeds[0], q, k, 'p_zero'):.3f}"]
                            for q in qs], []) for k in ks]
    out.append(table(header, rows))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--tag", default=None, help="run directory tag (default: t1_rnn_bridge_<config stem>)")
    args = ap.parse_args()

    conf, raw = load_t1_rnn_config(args.config)
    seeds = args.seeds if args.seeds else list(conf.seeds)
    run_dir = new_run_dir(args.tag or f"t1_rnn_bridge_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**config_dict(conf), "config_path": args.config}, seed=seeds)
    print(f"run directory: {run_dir}", flush=True)

    per_seed, checks = {}, {}
    for s in seeds:
        t0 = time.time()
        world = build_world(conf, s)
        summary, arrays = bridge_check(world)
        per_seed[s] = summary
        checks[s] = evaluate_checks(summary)
        np.savez_compressed(run_dir / f"outputs_seed{s}.npz", **arrays)
        print(f"seed {s}: {time.time() - t0:.1f} s, {sum(not r['passed'] for r in checks[s])} failed checks",
              flush=True)

    report = format_report(per_seed, checks, conf)
    print("\n" + report)
    (run_dir / "report.txt").write_text(report + "\n")
    all_pass = all(r["passed"] for s in seeds for r in checks[s])
    result = {"config": config_dict(conf), "seeds": seeds, "per_seed": {str(s): per_seed[s] for s in seeds},
              "checks": {str(s): checks[s] for s in seeds}, "all_checks_pass": all_pass}
    (run_dir / "summary.json").write_text(json.dumps(result, indent=1, default=jsonable))
    print(f"\nall construction checks pass: {all_pass}")
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
