"""v3-M4: train the PFC of a finished v3-M3 run on B1, B3, B4 added to the six route tasks, with periodic
evaluation, checkpoints and the final evaluation (hpcpfc_lab.tasks.route_space_train).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m4_train --config configs/v3/m4_train_x32_all.json --seed 0
    .venv/bin/python -m scripts.v3_m4_train --resume <run dir>             # continue from checkpoints/latest.pt
    .venv/bin/python -m scripts.v3_m4_train --config configs/v3/m4_train_x32_all.json --seed 0 --max-steps 30 \
        --eval-every 30 --final-n 1 --tag v3_m4_pilot                      # a short pilot (seconds per step)

A new run starts from the checkpoint of the config's block "init" for its seed (a finished v3-M3 run under
$HPC_PFC_RUNS/lab; --init-run gives the run directory instead), with the PFC widened by the three new rule bits and
the 28 new answer classes, and exit 1's P_r as the config's block "exit1" says. --hours: training pauses at a step
boundary after this many hours and the run can be resumed (cluster jobs; the final evaluation is then left to the
resume).

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ with run_meta.json, train.log, history.json (per training step),
evals.json (periodic evaluations), checkpoints/ (latest.pt for resuming, a kept step<N>.pt every run.keep_every
steps, final.pt), final_eval.json and final_report.txt. A resume appends a record to resumes.json and continues
train.log. A run that already has checkpoints/final.pt only repeats the final evaluation.
Figures: scripts/v3_plot_m4_train.py.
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
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route_space_train import (config_summary, final_eval, final_report, init_checkpoint,
                                                init_from_m3, load_space_train_config, make_space_pfc, train)
from hpcpfc_lab.tasks.route_train import setup_exit1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="training config (new runs)")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's first seed")
    ap.add_argument("--resume", default=None, help="run directory to continue (its run_meta.json's config and seed)")
    ap.add_argument("--init-run", default=None, help="the finished v3-M3 run directory to start from (default: the "
                    "config's init.runs[seed] under $HPC_PFC_RUNS/lab)")
    ap.add_argument("--max-steps", type=int, default=None, help="override curriculum.max_steps (new runs)")
    ap.add_argument("--eval-every", type=int, default=None, help="override eval.every (new runs)")
    ap.add_argument("--eval-n", type=int, default=None, help="override eval.n (new runs)")
    ap.add_argument("--final-n", type=int, default=None, help="override eval.final_n (new runs)")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="override run.checkpoint_every (new runs)")
    ap.add_argument("--keep-every", type=int, default=None, help="override run.keep_every (new runs)")
    ap.add_argument("--hours", type=float, default=None, help="pause training at a step boundary after this long")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default="v3_m4_train")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.resume:
        run_dir = Path(args.resume)
        meta = json.loads((run_dir / "run_meta.json").read_text())
        raw, seed = meta["config"], int(meta["seed"])
    else:
        if not args.config:
            ap.error("--config is required for a new run")
        raw = json.loads(Path(args.config).read_text())
        overrides = {("curriculum", "max_steps"): args.max_steps, ("eval", "every"): args.eval_every,
                     ("eval", "n"): args.eval_n, ("eval", "final_n"): args.final_n,
                     ("run", "checkpoint_every"): args.checkpoint_every, ("run", "keep_every"): args.keep_every}
        for (block, key), v in overrides.items():
            if v is not None:
                raw.setdefault(block, {})[key] = v
        seed = int(raw["seeds"][0] if args.seed is None else args.seed)
    c = load_space_train_config(raw)

    model = build_model(c.model, seed)
    pfc = make_space_pfc(model, c.route, seed)
    init = None
    if not args.resume:
        src = init_checkpoint(c, seed, args.init_run)
        if not src.exists():
            ap.error(f"the start checkpoint {src} does not exist")
        init = init_from_m3(src, model, pfc)
        run_dir = new_run_dir(f"{args.tag}_s{seed}")
    exit1 = setup_exit1(model, c.exit1, seed, load=not args.resume)

    log_file = open(run_dir / "train.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    if args.resume:
        rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "command": [sys.executable, *sys.argv],
               "threads": args.threads, **{k: v for k, v in git_state().items() if k in ("commit", "branch", "dirty")}}
        path = run_dir / "resumes.json"
        prev = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps(prev + [rec], indent=1))
        log(f"=== resume {rec['time']} (commit {rec['commit'][:7]}, dirty {rec['dirty']}) ===")
    else:
        write_run_meta(run_dir, raw, seed, extra={"config_path": args.config, "threads": args.threads,
                                                  "counts": model_counts(model, pfc), "exit1": exit1, "init": init})
    log(f"run directory: {run_dir}")
    log(f"seed {seed}; {config_summary(c)}")
    if init is not None:
        log(f"start: {init['path']} (step {init['step']}); widened {init['widened']}, new {init['new']}, copied "
            f"{len(init['copied'])} parameters")
    log(f"exit 1: {exit1}")

    try:
        t0 = time.time()
        done_path = run_dir / "checkpoints" / "final.pt"
        if args.resume and done_path.exists():
            log("training already finished; running the final evaluation only")
            ck = load_params(done_path, model, pfc)
            res = {"step": ck["step"], "stop": ck.get("stop"), "paused": False}
        else:
            res = train(model, pfc, c, seed, run_dir, resume=bool(args.resume), log=log, hours=args.hours)
        if res["paused"]:
            log(f"training: {time.time() - t0:.0f} s; paused, no final evaluation yet")
            return
        log(f"training: {time.time() - t0:.0f} s; final evaluation ...")
        fe = final_eval(model, pfc, c, seed)
        verdict, lines = final_report(fe, c, raw, seed, res)
        (run_dir / "final_eval.json").write_text(json.dumps(
            {"seed": seed, "step": res["step"], "stop": res["stop"], **fe, "learned": verdict}, default=jsonable))
        (run_dir / "final_report.txt").write_text("\n".join(lines) + "\n")
        log(f"final evaluation: {fe['seconds']:.0f} s")
        for line in lines:
            log("  " + line)
        log(f"done; run directory: {run_dir}")
    except BaseException:
        log(traceback.format_exc())
        raise
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
