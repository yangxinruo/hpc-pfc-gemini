"""The control "PFC alone" of v3-M3, the overfit check: a fresh GRU PFC under the lesion learns the answers of one
small fixed batch that holds every rule (hpcpfc_lab.tasks.v3_alone_check.overfit_alone), noise and activity cost on,
the optimizer of the training config. Expected: every episode right well before the last step.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_alone_overfit --config configs/v3/alone_checks.json --seed 0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.v3_alone_check import build_alone_model, overfit_alone
from scripts.v3_alone_check import load_alone_check_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="override checks.overfit_steps")
    ap.add_argument("--n-z", type=int, default=None, help="override model.n_z (the GRU width)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="v3_alone_overfit")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    c, prm, _, raw = load_alone_check_config(args.config, n_z=args.n_z)
    if args.steps is not None:
        prm = dataclasses.replace(prm, overfit_steps=args.steps)
    run_dir = new_run_dir(f"{args.tag}_s{args.seed}")
    write_run_meta(run_dir, raw, args.seed, extra={"config_path": args.config, "threads": args.threads,
                                                   "overfit_steps": prm.overfit_steps})
    log_file = open(run_dir / "log.txt", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    model, exit1 = build_alone_model(c, args.seed)
    t0 = time.time()
    res = overfit_alone(model, c, prm, args.seed, log)
    log(f"seed {args.seed}, GRU {c.base.model.n_z}: {res['n']} episodes (rules {res['rules']}, L {res['L']}), T "
        f"{res['T']}; first step with every episode right: {res['first_all_right']}; mean strict accuracy over the "
        f"last {prm.overfit_tail} steps {res['tail_acc']:.3f} -> {'pass' if res['pass'] else 'FAIL'} "
        f"({time.time() - t0:.0f} s)")
    log("final: " + ", ".join(f"{k} {v:.4g}" for k, v in res["final"].items()))
    (run_dir / "results.json").write_text(json.dumps({"seed": args.seed, "exit1": exit1, **res}, default=jsonable))
    log_file.close()


if __name__ == "__main__":
    main()
