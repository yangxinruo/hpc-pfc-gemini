"""The control "PFC alone" of v3-M3: train a GRU PFC that cannot use HPC in the query phase on the answers of the six
route tasks, for a fixed number of steps, with periodic evaluation, checkpoints and the final evaluation on the main
network's episodes (hpcpfc_lab.tasks.route_alone).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_alone_train --config configs/v3/alone_train.json --seed 0             # GRU 128
    .venv/bin/python -m scripts.v3_alone_train --config configs/v3/alone_train.json --seed 0 --n-z 512
    .venv/bin/python -m scripts.v3_alone_train --config configs/v3/alone_long.json --seed 0              # L up to 20
    .venv/bin/python -m scripts.v3_alone_train --resume <run dir>              # continue from checkpoints/latest.pt
    .venv/bin/python -m scripts.v3_alone_train --config configs/v3/alone_train.json --seed 0 --steps 30 \
        --anneal-steps 0 --eval-every 30 --final-n 1 --tag v3_alone_pilot                                # a pilot

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ with run_meta.json, train.log (everything printed), history.json
(per training step), evals.json (periodic evaluations), checkpoints/ (latest.pt for resuming, a kept step<N>.pt every
run.keep_every steps, final.pt), final_eval.json and final_report.txt. The default tag is v3_alone_z<width> (and
v3_alone_long_z<width> for a config whose training lengths go beyond 8). A resume appends a record to resumes.json
and continues train.log; a run that already has checkpoints/final.pt only repeats the final evaluation.

--hours: stop at the first step boundary after this many hours with latest.pt written and no final evaluation, to
be resumed (the jobs of a chain on the cluster: scripts/hoffman2/alone_job.sh).
Figures: scripts/v3_plot_alone.py.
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
from hpcpfc_lab.tasks.route_alone import (alone_final_eval, alone_final_report, alone_summary, load_alone_config,
                                          train_alone)
from hpcpfc_lab.tasks.route_train import make_route_pfc, setup_exit1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="training config (new runs)")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's first seed")
    ap.add_argument("--resume", default=None, help="run directory to continue (its run_meta.json's config and seed)")
    ap.add_argument("--n-z", type=int, default=None, help="override model.n_z, the GRU width (new runs)")
    ap.add_argument("--steps", type=int, default=None, help="override alone.steps (new runs)")
    ap.add_argument("--anneal-steps", type=int, default=None, help="override alone.anneal_steps (new runs)")
    ap.add_argument("--eval-every", type=int, default=None, help="override eval.every (new runs)")
    ap.add_argument("--eval-n", type=int, default=None, help="override eval.n (new runs)")
    ap.add_argument("--final-n", type=int, default=None, help="override eval.final_n (new runs)")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="override run.checkpoint_every (new runs)")
    ap.add_argument("--keep-every", type=int, default=None, help="override run.keep_every (new runs)")
    ap.add_argument("--hours", type=float, default=None, help="pause after this many hours (resume later)")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default=None, help="default: v3_alone_z<n_z>, or v3_alone_long_z<n_z>")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t_start = time.time()
    deadline = None if args.hours is None else t_start + 3600 * args.hours

    if args.resume:
        run_dir = Path(args.resume)
        meta = json.loads((run_dir / "run_meta.json").read_text())
        raw, seed = meta["config"], int(meta["seed"])
        c = load_alone_config(raw)
    else:
        if not args.config:
            ap.error("--config is required for a new run")
        raw = json.loads(Path(args.config).read_text())
        overrides = {("model", "n_z"): args.n_z, ("alone", "steps"): args.steps,
                     ("alone", "anneal_steps"): args.anneal_steps, ("eval", "every"): args.eval_every,
                     ("eval", "n"): args.eval_n, ("eval", "final_n"): args.final_n,
                     ("run", "checkpoint_every"): args.checkpoint_every, ("run", "keep_every"): args.keep_every}
        for (block, key), v in overrides.items():
            if v is not None:
                raw.setdefault(block, {})[key] = v
        seed = int(raw["seeds"][0] if args.seed is None else args.seed)
        c = load_alone_config(raw)
        group = "v3_alone_long" if max(c.base.train.lengths) > 8 else "v3_alone"
        tag = args.tag or f"{group}_z{c.base.model.n_z}"
        run_dir = new_run_dir(f"{tag}_s{seed}")

    log_file = open(run_dir / "train.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    model = build_model(c.base.model, seed)
    exit1 = setup_exit1(model, c.base.exit1, seed, load=not args.resume)
    pfc = make_route_pfc(model, seed)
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
    log(f"seed {seed}; {alone_summary(c)}")
    log(f"exit 1: {exit1}")

    try:
        done_path = run_dir / "checkpoints" / "final.pt"
        if args.resume and done_path.exists():
            log("training already finished; running the final evaluation only")
            ck = load_params(done_path, model, pfc)
            res = {"step": ck["step"], "stop": ck.get("stop")}
        else:
            res = train_alone(model, pfc, c, seed, run_dir, resume=bool(args.resume), log=log, deadline=deadline)
        if res.get("paused"):
            log(f"paused after {time.time() - t_start:.0f} s at step {res['step']}")
            return
        log(f"training: {time.time() - t_start:.0f} s; final evaluation ...")
        fe = alone_final_eval(model, pfc, c.base, seed, chunk=c.alone.final_chunk)
        lines = alone_final_report(fe, c, seed, res)
        (run_dir / "final_eval.json").write_text(json.dumps({"seed": seed, "n_z": c.base.model.n_z, **res, **fe},
                                                            default=jsonable))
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
