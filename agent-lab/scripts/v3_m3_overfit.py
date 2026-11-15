"""v3-M3, check (d): a fresh GRU PFC overfits one small fixed batch that holds every rule (hpcpfc_lab.tasks.v3_m3_check
.overfit): PFC's own choices in the forward pass, the scripted controllers' labels at every step, noise and activity
cost on, the optimizer of the training config.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m3_overfit --config configs/v3/m3_checks.json --seed 0
    .venv/bin/python -m scripts.v3_m3_overfit --config configs/v3/m3_checks.json --seed 0 --rejoin strict \
        --imitation-through-hpc true --tag v3_m3_overfit_v12way      # the variants that were tried and dropped

--rejoin (strict / direct) overrides the controller's relabelling after a deviation, --imitation-through-hpc
(true / false) whether the imitation terms go back through HPC, --no-hpc-path cuts the answer term's path too (a
control); the run's run_meta.json records them.

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_m3_overfit_s<seed>/ with run_meta.json, log.txt and results.json (the history of
every step and the summary). Figure: scripts/v3_plot_m3.py --overfit.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.v3_m3_check import build_training_model, overfit
from scripts.v3_m3_check import load_check_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="override checks.overfit_steps")
    ap.add_argument("--rejoin", choices=("strict", "direct"), default=None, help="override controller.rejoin")
    ap.add_argument("--imitation-through-hpc", choices=("true", "false"), default=None,
                    help="override train.imitation_through_hpc")
    ap.add_argument("--no-hpc-path", action="store_true", help="control: no gradient through HPC at all")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="v3_m3_overfit")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    c, prm, _, raw = load_check_config(args.config)
    if args.steps is not None:
        prm = dataclasses.replace(prm, overfit_steps=args.steps)
    if args.rejoin is not None:
        c = dataclasses.replace(c, controller=dataclasses.replace(c.controller, rejoin=args.rejoin))
    if args.imitation_through_hpc is not None:
        c = dataclasses.replace(c, train=dataclasses.replace(c.train,
                                                             imitation_through_hpc=args.imitation_through_hpc == "true"))
    run_dir = new_run_dir(f"{args.tag}_s{args.seed}")
    variant = {"rejoin": c.controller.rejoin, "imitation_through_hpc": c.train.imitation_through_hpc,
               "no_hpc_path": args.no_hpc_path}
    write_run_meta(run_dir, raw, args.seed, extra={"config_path": args.config, "threads": args.threads,
                                                   "overfit_steps": prm.overfit_steps, "variant": variant})
    log_file = open(run_dir / "log.txt", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    model, exit1 = build_training_model(c, args.seed)
    t0 = time.time()
    log(f"variant: {variant}")
    res = overfit(model, c, prm, args.seed, log, no_hpc_path=args.no_hpc_path)
    log(f"seed {args.seed}: {res['n']} episodes (rules {res['rules']}, L {res['L']}), T {res['T']}; first step with "
        f"every episode right: {res['first_all_right']}; mean strict accuracy over the last {prm.overfit_tail} steps "
        f"{res['tail_acc']:.3f} -> {'pass' if res['pass'] else 'FAIL'} ({time.time() - t0:.0f} s)")
    log("final: " + ", ".join(f"{k} {v:.4g}" for k, v in res["final"].items()))
    (run_dir / "results.json").write_text(json.dumps({"seed": args.seed, "exit1": exit1, "variant": variant, **res},
                                                     default=jsonable))
    log_file.close()


if __name__ == "__main__":
    main()
