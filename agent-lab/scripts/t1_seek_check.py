"""No-training check of T1 variant 2 for a trained PFC (hpcpfc_lab.t1_seek_check): the bridge carries the content
channel, and the hand-set rule reaches the hand-set ceiling through the rollout a trained PFC uses. Run this
before training.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_seek_check --config configs/t1_seek/ring1d.json
    .venv/bin/python -m scripts.t1_seek_check --config configs/t1_seek/torus2d.json --seeds 0

Prints the checks D1-D8 per seed and the reported conditions, and writes
$HPC_PFC_RUNS/lab/<stamp>_t1_seek_check_<config stem>/ with run_meta.json, report.txt, summary.json and
outputs_seed<s>.npz. Figures: scripts/plot_t1_seek.py --check-dirs <run dir>.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.t1_rnn import build_world
from hpcpfc_lab.t1_seek import load_t1_seek_config, seek_config_dict
from hpcpfc_lab.t1_seek_check import evaluate_checks, seek_check


def _q(x) -> str:
    return "-" if x is None else "/".join(f"{v:.2f}" for v in x)


def format_report(per_seed: dict, checks: dict, conf) -> str:
    seeds = list(per_seed)
    s0 = per_seed[seeds[0]]
    out = [f"seeds: {seeds}",
           f"grid: periods {conf.hpc.periods}, dim {conf.hpc.dim}; Np {conf.hpc.n_place}, Ns {conf.hpc.n_sensory}; "
           f"room size {conf.t1.env_size}; vocabulary K = {conf.task.n_items}; {s0['n_envs']} placements; "
           f"{s0['n_present']} present-goal trials (k = {s0['k_values'][0]}..{s0['k_values'][-1]}) + {s0['n_absent']} "
           f"absent-goal trials; horizon {s0['horizon']}",
           f"scripted policy (HandsetT1Seek's rule): v = d until the mismatch estimate <= theta = {s0['theta']}, then "
           "stay; s~ = X in LEC from step 1", ""]
    out.append("== construction checks")
    first = checks[seeds[0]]
    rows = [[r["id"], r["desc"], " ".join("PASS" if checks[s][i]["passed"] else "FAIL" for s in seeds)]
            for i, r in enumerate(first)]
    out.append(table(["id", "check", "per seed"], rows))
    for s in seeds:
        out.append(f"seed {s}: " + "; ".join(f"{r['id']} {r['detail']}" for r in checks[s] if r["detail"]))
    out.append("")

    out.append("== readback (s~ = X): P(stop exactly at the target) for present goals (mean over seeds) vs p_v2_right; "
               "absent goals: P(never stop)")
    names = s0["readbacks"]
    rows = []
    for nm in names:
        get = lambda s, key: per_seed[s]["by_readback"][nm][key]
        pred = np.mean(get(seeds[0], "pred_right"))
        rows.append([nm, stats([get(s, "present")["right"] for s in seeds]), f"{pred:.3f}",
                     stats([get(s, "present")["false_in_env"] for s in seeds]),
                     stats([get(s, "absent")["not_found"] for s in seeds]),
                     stats([get(s, "absent")["false_in_env"] for s in seeds]),
                     stats([get(s, "absent")["false_out_env"] for s in seeds])])
    out.append(table(["readback", "present right", "pred", "present false in env", "absent right",
                      "absent false in env", "absent false out env"], rows))
    out.append("")
    out.append("== by k: P(right), present goals, simulated / predicted (seed mean)")
    ks = s0["k_values"]
    header = ["k"] + names
    rows = []
    for i, k in enumerate(ks):
        cells = [str(k)]
        for nm in names:
            sim = np.mean([per_seed[s]["by_readback"][nm]["by_k"][i]["right"] for s in seeds])
            cells.append(f"{sim:.2f}/{per_seed[seeds[0]]['by_readback'][nm]['pred_right'][i]:.2f}")
        rows.append(cells)
    out.append(table(header, rows))
    out.append("")

    out.append("== content ceiling (full readback): s~ = B B^T X, B = top r_c principal directions of the vocabulary; "
               "||e||^2 / Ns at the target / before it: min/median/max (seed 0)")
    rows = []
    for key, c in s0["content"].items():
        get = lambda s, part, o: per_seed[s]["content"][key][part][o]
        rows.append([key, stats([per_seed[s]["content"][key]["content_err"] for s in seeds]),
                     stats([get(s, "present", "right") for s in seeds]),
                     stats([get(s, "present", "false_in_env") for s in seeds]),
                     stats([get(s, "present", "not_found") for s in seeds]),
                     stats([get(s, "absent", "not_found") for s in seeds]),
                     _q(c["e_mse"]["target"]), _q(c["e_mse"]["before_target"])])
    out.append(table(["r_c", "||s~ - X||^2/Ns", "present right", "false in env", "not found", "absent right",
                      "e2 at target", "e2 before target"], rows))
    out.append("")

    out.append("== velocity noise (full readback, s~ = X): P(right) by k, simulated / p_first_hit_at_k (seed mean)")
    qs = list(s0["noise"])
    rows = []
    for i, k in enumerate(ks):
        cells = [str(k)]
        for qk in qs:
            sim = np.mean([per_seed[s]["noise"][qk]["by_k"][i]["right"] for s in seeds])
            cells.append(f"{sim:.3f}/{s0['noise'][qk]['pred_right'][i]:.3f}")
        rows.append(cells)
    out.append(table(["k"] + [f"q={qk}" for qk in qs], rows))
    rows = [[f"q={qk}"] + [stats([per_seed[s]["noise"][qk]["present"][o] for s in seeds])
                           for o in ("right", "target_wrong_count", "false_in_env", "false_out_env", "not_found")]
            for qk in qs]
    out.append(table(["noise", "right", "target wrong count", "false in env", "false out env", "not found"], rows))
    out.append("")

    out.append("== cuts (full readback, s~ = X): present / absent outcomes (seed 0); answer histogram (moves before "
               "the first stay; -1: never)")
    for name, c in s0["cuts"].items():
        out.append(f"{name}: present {', '.join(f'{o} {v:.3f}' for o, v in c['present'].items() if v)}; "
                   f"absent {', '.join(f'{o} {v:.3f}' for o, v in c['absent'].items() if v)}; answers {c['answer_hist']}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--tag", default=None, help="run directory tag (default: t1_seek_check_<config stem>)")
    args = ap.parse_args()

    conf, raw = load_t1_seek_config(args.config)
    seeds = args.seeds if args.seeds else list(conf.seeds)
    run_dir = new_run_dir(args.tag or f"t1_seek_check_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**seek_config_dict(conf), "config_path": args.config}, seed=seeds)
    print(f"run directory: {run_dir}", flush=True)

    per_seed, checks = {}, {}
    for s in seeds:
        t0 = time.time()
        world = build_world(conf, s)
        summary, arrays = seek_check(world)
        per_seed[s] = summary
        checks[s] = evaluate_checks(summary)
        np.savez_compressed(run_dir / f"outputs_seed{s}.npz", **arrays)
        print(f"seed {s}: {time.time() - t0:.1f} s, {sum(not r['passed'] for r in checks[s])} failed checks",
              flush=True)

    report = format_report(per_seed, checks, conf)
    print("\n" + report)
    (run_dir / "report.txt").write_text(report + "\n")
    all_pass = all(r["passed"] for s in seeds for r in checks[s])
    result = {"config": seek_config_dict(conf), "seeds": seeds, "per_seed": {str(s): per_seed[s] for s in seeds},
              "checks": {str(s): checks[s] for s in seeds}, "all_checks_pass": all_pass}
    (run_dir / "summary.json").write_text(json.dumps(result, indent=1, default=jsonable))
    print(f"\nall construction checks pass: {all_pass}")
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
