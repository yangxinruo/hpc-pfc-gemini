"""The control "PFC alone" of v3-M3, checks without training (hpcpfc_lab.tasks.v3_alone_check): the true list through
the pipeline, what PFC reads and where the pointer goes under the lesion, the gradients of a random GRU PFC, the main
network's trained PFC with more CA1 cells and under the lesion, timing.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_alone_check --config configs/v3/alone_checks.json
    .venv/bin/python -m scripts.v3_alone_check --config configs/v3/alone_checks.json --seeds 0 --checks reads lesion
    .venv/bin/python -m scripts.v3_alone_check --config configs/v3/alone_checks.json --seeds 0 --checks timing \
        --n-z 512 --train-config configs/v3/alone_long.json          # timing of another width / the longer routes

Prints a report (each section starts with what was expected) and the pass / fail of each criterion per seed, and
writes $HPC_PFC_RUNS/lab/<stamp>_v3_alone_check/ with run_meta.json, report.txt and results.json. The overfit is
scripts/v3_alone_overfit.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.tasks.route import RULES
from hpcpfc_lab.tasks.route_alone import load_alone_config
from hpcpfc_lab.tasks.v3_alone_check import (CHECKS, READOUTS, AloneCheckParams, criteria, main_run_dir,
                                             run_alone_checks)


def load_alone_check_config(path, train_config: str | None = None, n_z: int | None = None) -> tuple:
    """(AloneConfig, AloneCheckParams, seeds, the raw configs). train_config, n_z: overrides of the training config
    the checks run on and of its GRU width."""
    raw = json.loads(Path(path).read_text())
    train_raw = json.loads(Path(train_config or raw["train_config"]).read_text())
    if n_z is not None:
        train_raw.setdefault("model", {})["n_z"] = int(n_z)
    return (load_alone_config(train_raw), AloneCheckParams.from_dict(raw.get("checks", {})),
            [int(s) for s in raw["seeds"]], {"checks_config": raw, "train_config": train_raw})


def format_report(results: dict, verdicts: dict, c, prm) -> str:
    seeds = list(results)
    R = [results[s] for s in seeds]
    cfg = c.base.model
    frac = lambda cn: f"{cn[0]}/{cn[1]}"
    out = [f"seeds: {seeds}  (floats mean+-sd over seeds; integers per seed)",
           f"model: lesion {cfg.lesion}, N_a {cfg.n_a}; PFC: GRU {cfg.n_z}, d_read {cfg.d_read}, sigma "
           f"{cfg.noise_sigma}, lambda_z {cfg.activity_cost}; trained L {list(c.base.train.lengths)}, evaluated L "
           f"{list(c.base.eval.lengths)}", ""]
    if "reads" in R[0]:
        P = [r["reads"] for r in R]
        out.append(f"== reads: a stand-in that is given the true list, on {prm.read_batches} batches of "
                   f"{prm.read_batch} episodes (L {P[0]['lengths']}). Expected: 'true list' every episode right and "
                   "the answer term at its floor; 'one step late' no episode right; 'B0 from the last readout' "
                   "about 1.0")
        rows = [[rule] + [" ".join(frac(p["per_rule"][v][rule]) for p in P)
                          for v in ("true_list", "one_step_late", "b0_from_read")] for rule in RULES]
        out.append(table(["rule", "true list (right/n per seed)", "one step late", "B0 from the last readout"], rows))
        out.append("answer term, worst batch: " + ", ".join(f"{p['answer_loss']:.3e}" for p in P)
                   + f"; floor {P[0]['floor']:.3e}")
        out.append("B0 answered from the last readout before the query: "
                   + ", ".join(f"{p['b0_from_read']:.4f}" for p in P))
        out.append("")
    if "lesion" in R[0]:
        P = [r["lesion"] for r in R]
        out.append(f"== lesion: random commands and cues on every step of {P[0]['n']} episodes (rules "
                   f"{P[0]['rules']}, L {P[0]['lengths']}). Expected with the lesion: every readout exactly 0 on the "
                   "query steps, the pointer still; X read after the show step. Expected without it (control): "
                   "readouts not 0, the pointer moves on most steps")
        rows = [[f"largest |{k}| PFC reads on a query step"] + [f"{p[m]['max_in_query'][k]:.3g}" for p in P
                                                                for m in ("lesioned", "intact")] for k in READOUTS]
        for name, key in (("smallest |r| per episode-step outside the query", "min_r_outside"),
                          ("largest change of MEC's state over a query step", "max_moved_in_query"),
                          ("fraction of commanded steps with a command other than stay", "not_stay_frac"),
                          ("fraction of commanded steps on which the pointer moved", "moved_frac"),
                          ("episodes of A2 / B2 whose X is read after the show step", "x_read"),
                          ("episodes of A2 / B2", "x_shown"), ("query steps", "n_query_steps")):
            rows.append([name] + [f"{p[m][key]:.3g}" for p in P for m in ("lesioned", "intact")])
        out.append(table(["quantity"] + [f"s{s} {m}" for s in seeds for m in ("lesion", "intact")], rows))
        out.append("")
    if "gradients" in R[0]:
        G = [r["gradients"] for r in R]
        out.append("== gradients: a random GRU PFC, one training batch; gradient norm of each loss term (times its "
                   "weight) on each parameter. Expected: GRU, R_p, R_r, U_y finite and non-zero; W_cmd, U_c none; "
                   "exit 1 frozen")
        names = list(G[0]["norms"])
        cell = lambda vals: "none" if all(v is None for v in vals) else stats(vals)
        rows = [[n] + [cell([g["norms"][n][t] for g in G]) for t in ("total", "answer", "activity")] for n in names]
        out.append(table(["parameter", "total", "answer", "activity"], rows))
        out.append(f"frozen (no gradient): {G[0]['frozen']}; trained parameters: {G[0]['n_trained_params']}")
        out.append("at initialization: " + ", ".join(f"{k} {stats([g['losses'][k] for g in G])}"
                                                      for k in ("answer", "activity", "total"))
                   + f"; chance level of the answer term log(C) = {G[0]['chance_loss']:.3f}; episode accuracy "
                   + stats([g["episode_acc"] for g in G]))
        out.append("")
    if "main" in R[0]:
        M = [r["main"] for r in R]
        out.append(f"== main: the main network's final.pt on {M[0]['n']} fresh episodes per seed (splits "
                   f"{M[0]['splits']}, L {M[0]['lengths']}). Expected: intact about 1.0; N_a {M[0]['wide_n_a']} the "
                   f"same episode by episode as N_a {M[0]['n_a']}; under the lesion about 0 on A1, A2, A3, A5, B2 "
                   "(B0 need not be)")
        rows = [[rule] + [stats([m[k][rule] for m in M]) for k in ("intact", "intact_wide", "lesioned_own",
                                                                 "lesioned_alone")] for rule in RULES]
        out.append(table(["rule", f"intact N_a {M[0]['n_a']}", f"intact N_a {M[0]['wide_n_a']}",
                          "lesion, its own scoring", "lesion, PFC alone's scoring"], rows))
        out.append("episodes whose outcome differs between the two N_a: " + ", ".join(str(m["episodes_differ"])
                                                                                      for m in M)
                   + f" of {M[0]['n']} (rows identical: " + ", ".join(f"{m['rows_same']}/{m['n_rows']}" for m in M)
                   + ")")
        out.append("")
    if "timing" in R[0]:
        T = [r["timing"] for r in R]
        out.append(f"== timing: optimizer steps on training batches of {c.base.train.batch} episodes, GRU "
                   f"{T[0]['n_z']}, N_a {T[0]['n_a']}, {T[0]['threads']} threads (T: steps run; T_full: the batch "
                   "before it is cut after the last answer)")
        out.append(table(["quantity"] + [f"seed {s}" for s in seeds],
                         [[k] + [f"{t[k]:.3g}" for t in T] for k in ("sec_per_step", "forward", "backward", "T",
                                                                    "T_full")]))
        out.append("")
    names = list(verdicts[seeds[0]])
    if names:           # the timing check has no criterion
        out.append("== criteria (pass per seed)")
        out.append(table(["criterion"] + [f"seed {s}" for s in seeds],
                         [[n] + ["pass" if verdicts[s][n] else "FAIL" for s in seeds] for n in names]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--checks", nargs="*", default=list(CHECKS), choices=CHECKS)
    ap.add_argument("--train-config", default=None, help="override the checks config's train_config")
    ap.add_argument("--n-z", type=int, default=None, help="override model.n_z (the GRU width)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_alone_check")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    c, prm, seeds, raw = load_alone_check_config(args.config, args.train_config, args.n_z)
    seeds = seeds if args.seeds is None else args.seeds
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "checks": args.checks,
                                               "threads": args.threads})
    print(f"run directory: {run_dir}", flush=True)
    results, verdicts = {}, {}
    t0 = time.time()
    for s in seeds:
        main_run = main_run_dir(raw["checks_config"], s) if "main" in args.checks else None
        results[s] = run_alone_checks(c, prm, s, args.checks, log=lambda m: print(m, flush=True), main_run=main_run)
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
