"""v3-M3 checks without training: the scripted controller through the new mixed-batch pipeline against v3-M1's runner,
perfect imitation at the loss floor, gradients of a random GRU PFC, timing (hpcpfc_lab.tasks.v3_m3_check).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m3_check --config configs/v3/m3_checks.json
    .venv/bin/python -m scripts.v3_m3_check --config configs/v3/m3_checks.json --seeds 0 --checks imitation gradients

Prints a report and the pass / fail of each criterion per seed, and writes $HPC_PFC_RUNS/lab/<stamp>_v3_m3_check/
with run_meta.json, report.txt and results.json. The overfit is scripts/v3_m3_overfit.py.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.tasks.route import RULES
from hpcpfc_lab.tasks.route_train import load_route_train_config
from hpcpfc_lab.tasks.v3_m3_check import CHECKS, TERMS, V3M3CheckParams, criteria, run_v3_m3_checks


def load_check_config(path) -> tuple:
    raw = json.loads(Path(path).read_text())
    train_raw = json.loads(Path(raw["train_config"]).read_text())
    return (load_route_train_config(train_raw), V3M3CheckParams.from_dict(raw.get("checks", {})),
            [int(s) for s in raw["seeds"]], {"checks_config": raw, "train_config": train_raw})


def format_report(results: dict, verdicts: dict, c, prm) -> str:
    seeds = list(results)
    R = [results[s] for s in seeds]
    cfg = c.model
    out = [f"seeds: {seeds}  (floats mean+-sd over seeds; integers per seed)",
           f"model: preset + {c.raw.get('model', {})}: N_a {cfg.n_a}, N_h {cfg.ca3_cells}, periods "
           f"{cfg.phasor_periods}; PFC: GRU {cfg.n_z}, d_read {cfg.d_read}, sigma {cfg.noise_sigma}, lambda_z "
           f"{cfg.activity_cost}",
           "exit 1: " + "; ".join(f"seed {s}: rms of r {r['exit1']['rms_r']:.3f} (saved {r['exit1'].get('rms_saved', float('nan')):.2f}, "
                                  f"scale {r['exit1'].get('scale', float('nan')):.4f}), frozen {r['exit1']['freeze']}"
                                  for s, r in zip(seeds, R)), ""]
    if "pipeline" in R[0]:
        P = [r["pipeline"] for r in R]
        out.append(f"== pipeline: the scripted controller through mixed batches ({prm.groups_per_batch} conditions per "
                   f"batch, N_a {P[0]['n_a']}) against v3-M1's runner on each condition alone (N_a "
                   f"{P[0]['reference_n_a']}); expected: identical, every condition 1.0")
        keys = ("n_conditions", "n_episodes", "n_different_run", "n_different_score", "n_below_ceiling",
                "n_labels_disagree", "min_acc", "max_blank_diff", "padding_frac")
        out.append(table(["quantity"] + [f"seed {s}" for s in seeds],
                         [[k] + [f"{p[k]:.3g}" if isinstance(p[k], float) else str(p[k]) for p in P] for k in keys]))
        per = defaultdict(list)
        for p in P:
            acc = defaultdict(list)
            for r in p["rows"]:
                acc[(r["rule"], r["L"])].append(r["acc"])
            for k, v in acc.items():
                per[k].append(float(np.min(v)))
        lengths = sorted({k[1] for k in per})
        out.append("lowest condition per (rule, L):")
        out.append(table(["rule"] + [f"L{L}" for L in lengths],
                         [[rule] + [stats(per[(rule, L)]) for L in lengths] for rule in RULES if (rule, lengths[0]) in per]))
        out.append("")
    if "imitation" in R[0]:
        I = [r["imitation"] for r in R]
        out.append(f"== imitation: labels as logits {prm.imitation_scale:g} x one-hot on {prm.imitation_batches} "
                   "training batches; expected: every term at its floor, every episode right")
        rows = [[k, f"{I[0]['floors'][k]:.3e}"] + [f"{i['worst'][k]:.3e}" for i in I] for k in ("cmd", "cue", "answer")]
        out.append(table(["term", "floor"] + [f"worst, seed {s}" for s in seeds], rows))
        out.append("episode accuracy (min over batches): " + stats([i["min_episode_acc"] for i in I])
                   + "; agreement with the labels (min): " + stats([i["min_agree"] for i in I])
                   + f"; rules drawn {I[0]['rules_seen']}, lengths {I[0]['lengths_seen']}")
        out.append("")
    if "gradients" in R[0]:
        G = [r["gradients"] for r in R]
        out.append("== gradients: a random GRU PFC, one training batch; gradient norm of each loss term (times its "
                   "weight in the loss) on each trained parameter; expected: every total finite and non-zero")
        names = list(G[0]["norms"])
        rows = [[n] + [stats([g["norms"][n][t] for g in G]) for t in ("total",) + TERMS] for n in names]
        out.append(table(["parameter", "total"] + list(TERMS), rows))
        out.append(f"frozen (no gradient): {G[0]['frozen']}")
        out.append("the answer term on the command head: " + stats([g["answer_to_cmd_head"] for g in G])
                   + ", on the cue head: " + stats([g["answer_to_cue_head"] for g in G])
                   + " (these reach the heads only through HPC)")
        out.append("losses at initialization: " + ", ".join(
            f"{k} {stats([g['losses'][k] for g in G])}" for k in ("answer", "cmd", "cue", "activity", "total")))
        out.append("")
    if "timing" in R[0]:
        T = [r["timing"] for r in R]
        out.append(f"== timing: optimizer steps on training batches of {c.train.batch} episodes, {T[0]['threads']} "
                   "threads")
        out.append(table(["quantity"] + [f"seed {s}" for s in seeds],
                         [[k] + [f"{t[k]:.3g}" for t in T] for k in ("sec_per_step", "forward", "backward", "T",
                                                                    "n_groups")]))
        out.append("")
    out.append("== criteria (pass per seed)")
    names = list(verdicts[seeds[0]])
    out.append(table(["criterion"] + [f"seed {s}" for s in seeds],
                     [[n] + ["pass" if verdicts[s][n] else "FAIL" for s in seeds] for n in names]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--checks", nargs="*", default=list(CHECKS), choices=CHECKS)
    ap.add_argument("--pipeline-rules", nargs="*", default=list(RULES), choices=RULES,
                    help="rules of the pipeline check (default: all)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_m3_check")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    c, prm, seeds, raw = load_check_config(args.config)
    seeds = seeds if args.seeds is None else args.seeds
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "checks": args.checks,
                                               "pipeline_rules": args.pipeline_rules, "threads": args.threads})
    print(f"run directory: {run_dir}", flush=True)
    results, verdicts = {}, {}
    t0 = time.time()
    for s in seeds:
        results[s] = run_v3_m3_checks(c, prm, s, args.checks, log=lambda m: print(m, flush=True),
                                      pipeline_rules=tuple(args.pipeline_rules))
        verdicts[s] = criteria(results[s], prm)
    report = format_report(results, verdicts, c, prm)
    print(report)
    print(f"\n{time.time() - t0:.0f} s")
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "results.json").write_text(json.dumps({"seeds": seeds, "results": results, "verdicts": verdicts},
                                                     default=jsonable))
    ok = all(all(v.values()) for v in verdicts.values())
    print("ALL CRITERIA PASS" if ok else "SOME CRITERIA FAIL")


if __name__ == "__main__":
    main()
