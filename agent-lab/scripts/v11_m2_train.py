"""M2b / M2c / M2e: train a GRU PFC on stage A (M2b: A1, A3; M2c adds A2, A5; M2e adds A4, trained by REINFORCE)
with the curriculum over L, periodic evaluation and checkpoints, then the final evaluation (hpcpfc_lab.tasks.m2_train).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2_train --config configs/v11/m2_train.json --seed 0
    .venv/bin/python -m scripts.v11_m2_train --resume <run dir>          # continue from checkpoints/latest.pt
    .venv/bin/python -m scripts.v11_m2_train --config configs/v11/m2_train.json --seed 0 --max-steps 300 \
        --eval-every 50 --checkpoint-every 100 --tag v11_m2b_pilot           # a short pilot
    .venv/bin/python -m scripts.v11_m2_train --config configs/v11/m2c_train.json --seed 0 --tag v11_m2c_train  # M2c
    .venv/bin/python -m scripts.v11_m2_train --config configs/v11/m2e_train.json --seed 0 --tag v11_m2e_train  # M2e

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ with run_meta.json, train.log (everything printed), history.json
(per training step), evals.json (periodic evaluations), checkpoints/ (latest.pt for resuming, one at every
widening, step<N>.pt every run.keep_every steps if set, final.pt) and final_eval.json. A resume appends a record to
resumes.json and continues train.log. Figures: scripts/v11_plot_m2b.py, scripts/v11_plot_m2c.py.

A config with an "init" block (M2c) starts each seed from another run's trained parameters:
    "init": {"checkpoint": "final.pt", "runs": {"<seed>": "<run dir relative to $HPC_PFC_RUNS>", ...}}
The source run's model and seq settings must equal this config's; run_meta.json records the source.
With "optimizer": true in the init block (M2e) the run also starts from the source checkpoint's optimizer state.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import traceback
from pathlib import Path

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.paths import git_state, new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import (config_summary, final_eval, format_eval, init_source, load_params,
                                       load_train_config, train)
from hpcpfc_lab.tasks.train import make_pfc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="training config (new runs)")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's first seed")
    ap.add_argument("--resume", default=None, help="run directory to continue (its run_meta.json's config and seed)")
    ap.add_argument("--max-steps", type=int, default=None, help="override curriculum.max_steps (new runs)")
    ap.add_argument("--eval-every", type=int, default=None, help="override eval.every (new runs)")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="override run.checkpoint_every (new runs)")
    ap.add_argument("--keep-every", type=int, default=None, help="override run.keep_every (new runs)")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default="v11_m2b_train")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.resume:
        run_dir = Path(args.resume)
        meta = json.loads((run_dir / "run_meta.json").read_text())
        raw, seed, init = meta["config"], int(meta["seed"]), None
    else:
        if not args.config:
            ap.error("--config is required for a new run")
        raw = json.loads(Path(args.config).read_text())
        overrides = {("curriculum", "max_steps"): args.max_steps, ("eval", "every"): args.eval_every,
                     ("run", "checkpoint_every"): args.checkpoint_every, ("run", "keep_every"): args.keep_every}
        for (block, key), v in overrides.items():
            if v is not None:
                raw.setdefault(block, {})[key] = v
        seed = int(raw["seeds"][0] if args.seed is None else args.seed)
        init = init_source(raw, seed)
        run_dir = new_run_dir(f"{args.tag}_s{seed}")
    cfg, sp, tp, cp, ep, rp, _, _ = load_train_config(raw)

    log_file = open(run_dir / "train.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    model = build_model(cfg, seed)
    pfc = make_pfc(model, seed)
    if args.resume:
        rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "command": [sys.executable, *sys.argv],
               "threads": args.threads, **{k: v for k, v in git_state().items() if k in ("commit", "branch", "dirty")}}
        path = run_dir / "resumes.json"
        prev = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps(prev + [rec], indent=1))
        log(f"=== resume {rec['time']} (commit {rec['commit'][:7]}, dirty {rec['dirty']}) ===")
    else:
        counts = model_counts(model, pfc)
        write_run_meta(run_dir, raw, seed, extra={"config_path": args.config, "threads": args.threads,
                                                  "counts": counts, "init": init})
    log(f"run directory: {run_dir}")
    log(f"seed {seed}; {config_summary(cfg, tp, cp, ep)}")

    try:
        t0 = time.time()
        done_path = run_dir / "checkpoints" / "final.pt"
        if args.resume and done_path.exists():
            log("training already finished; running the final evaluation only")
            ck = load_params(done_path, model, pfc)
            res = {"step": ck["step"], "stop": ck.get("stop")}
        else:
            res = train(model, pfc, sp, tp, cp, ep, rp, seed, run_dir, resume=bool(args.resume), log=log,
                        init=None if init is None else Path(init["checkpoint"]),
                        init_optimizer=bool(init and init.get("optimizer")))
        log(f"training: {time.time() - t0:.0f} s; final evaluation ...")
        fe = final_eval(model, pfc, sp, tp, ep, seed)
        (run_dir / "final_eval.json").write_text(json.dumps({"seed": seed, **res, **fe}, default=jsonable))
        log(f"final evaluation: {fe['seconds']:.0f} s")
        for line in format_eval(fe, ep, tp.rules):
            log("  " + line)
        log(f"done; run directory: {run_dir}")
    except BaseException:
        log(traceback.format_exc())
        raise
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
