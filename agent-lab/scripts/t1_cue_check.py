"""No-training check of T1 variant 1 for a trained PFC (hpcpfc_lab.t1_cue_check): the bridge's pattern completion is
Vector-HaSH's cue recall on each placement, and the hand-set commands reach the hand-set ceiling through the rollout
a trained PFC uses. Run this before training.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_cue_check --config configs/t1_cue/ring1d.json
    .venv/bin/python -m scripts.t1_cue_check --config configs/t1_cue/torus2d.json --seeds 0

Prints the checks E1-E8 per seed and the reported conditions, and writes
$HPC_PFC_RUNS/lab/<stamp>_t1_cue_check_<config stem>/ with run_meta.json, report.txt, summary.json and
outputs_seed<s>.npz. Figures: scripts/plot_t1_cue.py --check-dirs <run dir>.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.t1_cue import cue_config_dict, load_t1_cue_config
from hpcpfc_lab.t1_cue_check import cue_check, evaluate_checks
from hpcpfc_lab.t1_rnn import build_world


def _q(x) -> str:
    return "-" if x is None else "/".join(f"{v:.2f}" for v in x)


def _rows(per_seed: dict, part: str, keys: list[str], label) -> list[list[str]]:
    seeds = list(per_seed)
    rows = []
    for key in per_seed[seeds[0]][part]:
        rows.append([label(key)] + [stats([per_seed[s][part][key][c] for s in seeds]) for c in keys])
    return rows


def format_report(per_seed: dict, checks: dict, conf) -> str:
    seeds = list(per_seed)
    s0 = per_seed[seeds[0]]
    out = [f"seeds: {seeds}",
           f"grid: periods {conf.hpc.periods}, dim {conf.hpc.dim}; Np {conf.hpc.n_place}, Ns {conf.hpc.n_sensory}; "
           f"room size {conf.t1.env_size}; vocabulary K = {conf.task.n_items}; {s0['n_envs']} placements; "
           f"{s0['n_trials']} queries (k = {s0['k_values'][0]}..{s0['k_values'][-1]}); horizon {s0['horizon']}",
           "scripted policy (HandsetT1Cue's commands): jump at t = 1 with s~ in LEC, d for k steps, stay; answer = "
           "matched filter on s_hat (full readback)", ""]
    out.append("== construction checks")
    first = checks[seeds[0]]
    rows = [[r["id"], r["desc"], " ".join("PASS" if checks[s][i]["passed"] else "FAIL" for s in seeds)]
            for i, r in enumerate(first)]
    out.append(table(["id", "check", "per seed"], rows))
    for s in seeds:
        out.append(f"seed {s}: " + "; ".join(f"{r['id']} {r['detail']}" for r in checks[s] if r["detail"]))
    out.append("")

    keys = ["recall_ok", "recall_wrong_out_env", "acc", "right_despite_wrong_recall", "auc_jump_e_detects_wrong_recall"]
    head = ["recall ok", "recall wrong, out of env", "answer right", "right despite wrong recall", "AUC jump e"]
    out.append("== cue noise f (s~ = X with signs flipped; mean over seeds)")
    out.append(table(["f"] + head, [["0"] + [stats([per_seed[s]["exact"][c] for s in seeds]) for c in keys]]
                     + _rows(per_seed, "flip", keys, lambda k: k)))
    out.append("jump ||e||^2 / Ns (min/median/max, seed 0), recall right / wrong: "
               + "; ".join(f"f={k}: {_q(v['jump_e_mse_recall_ok'])} / {_q(v['jump_e_mse_recall_wrong'])}"
                           for k, v in s0["flip"].items()))
    out.append("")

    out.append("== content ceiling: s~ = B B^T X, B = top r_c principal directions of the vocabulary (mean over seeds)")
    rows = []
    for key in s0["content"]:
        get = lambda s, c: per_seed[s]["content"][key][c]
        rows.append([key, stats([get(s, "content_err") for s in seeds])] + [stats([get(s, c) for s in seeds])
                                                                            for c in keys])
    out.append(table(["r_c", "||s~ - X||^2/Ns"] + head, rows))
    out.append("")

    out.append("== velocity noise (s~ = X): answer accuracy by k, simulated / p_zero_displacement (seed mean)")
    qs = list(s0["noise"])
    rows = []
    for i, k in enumerate(s0["k_values"]):
        cells = [str(k)]
        for qk in qs:
            sim = np.mean([per_seed[s]["noise"][qk]["acc_by_k"][i] for s in seeds])
            cells.append(f"{sim:.3f}/{s0['noise'][qk]['p_zero'][i]:.3f}")
        rows.append(cells)
    out.append(table(["k"] + [f"q={qk}" for qk in qs], rows))
    out.append("")

    out.append("== cuts (s~ = X; mean over seeds)")
    ckeys = ["acc", "recall_ok", "answer_is_goal", "answer_is_p_kd_item", "answer_is_final_item"]
    out.append(table(["condition", "answer right", "recall ok", "answer = X", "answer = item at P + k d (when in env)",
                      "answer = item at final address"], _rows(per_seed, "cuts", ckeys, lambda k: k)))
    out.append("cut_readback: distinct answers per seed "
               + ", ".join(str(per_seed[s]["cuts"]["cut_readback"]["n_distinct_answers"]) for s in seeds))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--tag", default=None, help="run directory tag (default: t1_cue_check_<config stem>)")
    args = ap.parse_args()

    conf, raw = load_t1_cue_config(args.config)
    seeds = args.seeds if args.seeds else list(conf.seeds)
    run_dir = new_run_dir(args.tag or f"t1_cue_check_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**cue_config_dict(conf), "config_path": args.config}, seed=seeds)
    print(f"run directory: {run_dir}", flush=True)

    per_seed, checks = {}, {}
    for s in seeds:
        t0 = time.time()
        world = build_world(conf, s)
        summary, arrays = cue_check(world)
        per_seed[s] = summary
        checks[s] = evaluate_checks(summary)
        np.savez_compressed(run_dir / f"outputs_seed{s}.npz", **arrays)
        print(f"seed {s}: {time.time() - t0:.1f} s, {sum(not r['passed'] for r in checks[s])} failed checks",
              flush=True)

    report = format_report(per_seed, checks, conf)
    print("\n" + report)
    (run_dir / "report.txt").write_text(report + "\n")
    all_pass = all(r["passed"] for s in seeds for r in checks[s])
    result = {"config": cue_config_dict(conf), "seeds": seeds, "per_seed": {str(s): per_seed[s] for s in seeds},
              "checks": {str(s): checks[s] for s in seeds}, "all_checks_pass": all_pass}
    (run_dir / "summary.json").write_text(json.dumps(result, indent=1, default=jsonable))
    print(f"\nall construction checks pass: {all_pass}")
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
