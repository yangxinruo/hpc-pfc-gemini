"""Field grid: train a GRU PFC from scratch on the trained cells of a split, with periodic evaluation of all 12 cells,
checkpoints, the annealing phase and the final evaluation (hpcpfc_lab.tasks.route_grid_train).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_grid_train --config configs/v3/grid_train.json --seed 0 --split main --token fields
    .venv/bin/python -m scripts.v3_grid_train --resume <run dir>            # continue from checkpoints/latest.pt
    .venv/bin/python -m scripts.v3_grid_train --config configs/v3/grid_train.json --seed 0 --max-steps 30 \
        --eval-every 30 --anneal-steps 0 --final-n 1 --tag v3_grid_pilot   # a short pilot

--split / --token override the config's grid.split / grid.token (the cluster sweep). --hours: training pauses at a
step boundary after this many hours and the run can be resumed (cluster jobs; the final evaluation is then left to the
resume).

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ with run_meta.json, train.log, history.json, evals.json,
checkpoints/ (latest.pt, a kept step<N>.pt every run.keep_every steps, final.pt), final_eval.json and
final_report.txt. A resume appends a record to resumes.json and continues train.log. A run that already has
checkpoints/final.pt only repeats the final evaluation.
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
from hpcpfc_lab.tasks.route_grid_train import (config_summary, final_eval, final_report, load_grid_train_config,
                                               make_grid_pfc, train)
from hpcpfc_lab.tasks.route_train import setup_exit1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="training config (new runs)")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's first seed")
    ap.add_argument("--split", default=None, help="override grid.split (new runs)")
    ap.add_argument("--token", default=None, help="override grid.token (new runs)")
    ap.add_argument("--resume", default=None, help="run directory to continue (its run_meta.json's config and seed)")
    ap.add_argument("--max-steps", type=int, default=None, help="override curriculum.max_steps (new runs)")
    ap.add_argument("--anneal-steps", type=int, default=None, help="override anneal.steps (new runs)")
    ap.add_argument("--eval-every", type=int, default=None, help="override eval.every (new runs)")
    ap.add_argument("--eval-n", type=int, default=None, help="override eval.n (new runs)")
    ap.add_argument("--final-n", type=int, default=None, help="override eval.final_n (new runs)")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="override run.checkpoint_every (new runs)")
    ap.add_argument("--keep-every", type=int, default=None, help="override run.keep_every (new runs)")
    ap.add_argument("--hours", type=float, default=None, help="pause training at a step boundary after this long")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default=None, help="default: v3_grid_<split>_<token>")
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
        overrides = {("curriculum", "max_steps"): args.max_steps, ("anneal", "steps"): args.anneal_steps,
                     ("eval", "every"): args.eval_every, ("eval", "n"): args.eval_n,
                     ("eval", "final_n"): args.final_n, ("run", "checkpoint_every"): args.checkpoint_every,
                     ("run", "keep_every"): args.keep_every, ("grid", "split"): args.split,
                     ("grid", "token"): args.token}
        for (block, key), v in overrides.items():
            if v is not None:
                raw.setdefault(block, {})[key] = v
        seed = int(raw["seeds"][0] if args.seed is None else args.seed)
    c = load_grid_train_config(raw)

    model = build_model(c.model, seed)
    pfc = make_grid_pfc(model, c.grid, seed)
    if not args.resume:
        tag = args.tag or f"v3_grid_{c.split}_{c.grid.token}"
        run_dir = new_run_dir(f"{tag}_s{seed}")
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
                                                  "counts": model_counts(model, pfc), "exit1": exit1})
    log(f"run directory: {run_dir}")
    log(f"seed {seed}; {config_summary(c)}")
    log(f"exit 1: {exit1}")

    try:
        t0 = time.time()
        done_path = run_dir / "checkpoints" / "final.pt"
        if args.resume and done_path.exists():
            log("training already finished; running the final evaluation only")
            ck = load_params(done_path, model, pfc)
            res = {"step": ck["step"], "stop": ck.get("stop"), "anneal_from": ck.get("anneal_from"), "paused": False}
        else:
            res = train(model, pfc, c, seed, run_dir, resume=bool(args.resume), log=log, hours=args.hours)
        if res["paused"]:
            log(f"training: {time.time() - t0:.0f} s; paused, no final evaluation yet")
            return
        log(f"training: {time.time() - t0:.0f} s; final evaluation ...")
        fe = final_eval(model, pfc, c, seed)
        verdict, lines = final_report(fe, c, raw, seed, res)
        (run_dir / "final_eval.json").write_text(json.dumps(
            {"seed": seed, "step": res["step"], "stop": res["stop"], "anneal_from": res.get("anneal_from"),
             "split": c.split, "token": c.grid.token, **fe, "learned": verdict}, default=jsonable))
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
