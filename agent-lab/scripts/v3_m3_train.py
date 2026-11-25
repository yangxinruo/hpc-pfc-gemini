"""v3-M3: train a GRU PFC from scratch on the six route tasks (A1, A2, A3, A5, B0, B2) of task spec v2.0 by imitation
of the scripted controllers, with periodic evaluation, checkpoints and the final evaluation
(hpcpfc_lab.tasks.route_train).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m3_train --config configs/v3/m3_train.json --seed 0
    .venv/bin/python -m scripts.v3_m3_train --resume <run dir>             # continue from checkpoints/latest.pt
    .venv/bin/python -m scripts.v3_m3_train --config configs/v3/m3_train.json --seed 0 --max-steps 500 \
        --eval-every 100 --checkpoint-every 100 --keep-every 100 --final-n 16 --tag v3_m3_pilot      # a short pilot
    .venv/bin/python -m scripts.v3_m3_train --anneal-from <finished run dir>      # the annealing phase (below)

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ with run_meta.json, train.log (everything printed), history.json
(per training step), evals.json (periodic evaluations), checkpoints/ (latest.pt for resuming, a kept step<N>.pt every
run.keep_every steps, final.pt), final_eval.json and final_report.txt. A resume appends a record to resumes.json and
continues train.log. A run that already has checkpoints/final.pt only repeats the final evaluation.

--anneal-from <run dir>: a new run (<stamp>_v3_m3_anneal_s<seed>) that continues the finished run from its
checkpoints/latest.pt (parameters, optimizer state, random streams, history) for --anneal-steps more steps with the
learning rate multiplied by --anneal-lr-scale, then the same final evaluation on the same episodes. Its config is the
source run's with train.lr changed and a block "anneal" {from, from_step, from_stop, steps, end_step, lr_before};
nothing else changes. history.json and evals.json hold the source run's steps followed by the new ones.
Figures: scripts/v3_plot_m3.py.

A config block "init" {runs: {seed: run name under $HPC_PFC_RUNS/lab}, checkpoint} (new runs only; stage C's
configs/v3/wm_finetune.json): the run starts from the trained parameters of that run's checkpoints/<checkpoint>
(exit 1's frozen P_r comes from the block "exit1" as usual), with a fresh optimizer, step 0 and the seed's own random
streams. Without the block a new run starts from PyTorch's initialization, as before.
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
from hpcpfc_lab.paths import git_state, new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route_train import (config_summary, final_eval, final_report, load_route_train_config,
                                          make_route_pfc, setup_exit1, train)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="training config (new runs)")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's first seed")
    ap.add_argument("--resume", default=None, help="run directory to continue (its run_meta.json's config and seed)")
    ap.add_argument("--max-steps", type=int, default=None, help="override curriculum.max_steps (new runs)")
    ap.add_argument("--eval-every", type=int, default=None, help="override eval.every (new runs)")
    ap.add_argument("--eval-n", type=int, default=None, help="override eval.n (new runs)")
    ap.add_argument("--final-n", type=int, default=None, help="override eval.final_n (new runs)")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="override run.checkpoint_every (new runs)")
    ap.add_argument("--keep-every", type=int, default=None, help="override run.keep_every (new runs)")
    ap.add_argument("--anneal-from", default=None, help="finished run directory to continue with a lower learning "
                    "rate (a new run; its config and seed are the source run's)")
    ap.add_argument("--anneal-steps", type=int, default=3000, help="steps of the annealing phase")
    ap.add_argument("--anneal-lr-scale", type=float, default=0.1, help="the learning rate is multiplied by this")
    ap.add_argument("--hours", type=float, default=None, help="pause training at a step boundary after this long "
                    "(cluster jobs; resume with --resume, which then also makes the final evaluation)")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default=None, help="default: v3_m3_train, with --anneal-from v3_m3_anneal")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    start = None
    if args.resume:
        run_dir = Path(args.resume)
        meta = json.loads((run_dir / "run_meta.json").read_text())
        raw, seed = meta["config"], int(meta["seed"])
    elif args.anneal_from:
        src = Path(args.anneal_from).expanduser().resolve()
        meta = json.loads((src / "run_meta.json").read_text())
        raw, seed = meta["config"], int(meta["seed"])
        if not (src / "checkpoints" / "final.pt").exists():
            ap.error(f"{src} has no checkpoints/final.pt: the run is not finished")
        start = src / "checkpoints" / "latest.pt"
        src_ck = torch.load(start, weights_only=False)
        lr_before = float(raw["train"]["lr"])
        raw["train"]["lr"] = lr_before * args.anneal_lr_scale
        raw["anneal"] = {"_doc": "the annealing phase: this run continues the finished run 'from' (under "
                                 "$HPC_PFC_RUNS/lab) at its step 'from_step' until 'end_step' with train.lr = "
                                 "lr_before * lr_scale; everything else is the source run's config.",
                         "from": src.name, "from_step": int(src_ck["step"]), "from_stop": src_ck.get("stop"),
                         "steps": int(args.anneal_steps), "end_step": int(src_ck["step"]) + int(args.anneal_steps),
                         "lr_before": lr_before, "lr_scale": float(args.anneal_lr_scale)}
        del src_ck
        run_dir = new_run_dir(f"{args.tag or 'v3_m3_anneal'}_s{seed}")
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
        run_dir = new_run_dir(f"{args.tag or 'v3_m3_train'}_s{seed}")
    c = load_route_train_config(raw)
    end_step = raw["anneal"]["end_step"] if raw.get("anneal") else None

    log_file = open(run_dir / "train.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    model = build_model(c.model, seed)
    exit1 = setup_exit1(model, c.exit1, seed, load=not args.resume)
    pfc = make_route_pfc(model, seed)
    init_from = None
    if raw.get("init") and not args.resume and start is None:
        init_from = runs_root() / "lab" / raw["init"]["runs"][str(seed)] / "checkpoints" / raw["init"]["checkpoint"]
        load_params(init_from, model, pfc)
    if args.resume:
        rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "command": [sys.executable, *sys.argv],
               "threads": args.threads, **{k: v for k, v in git_state().items() if k in ("commit", "branch", "dirty")}}
        path = run_dir / "resumes.json"
        prev = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps(prev + [rec], indent=1))
        log(f"=== resume {rec['time']} (commit {rec['commit'][:7]}, dirty {rec['dirty']}) ===")
    else:
        write_run_meta(run_dir, raw, seed, extra={"config_path": args.config, "threads": args.threads,
                                                  "counts": model_counts(model, pfc), "exit1": exit1,
                                                  "anneal_from": None if start is None else str(start),
                                                  "init_from": None if init_from is None else str(init_from)})
    log(f"run directory: {run_dir}")
    log(f"seed {seed}; {config_summary(c)}")
    log(f"exit 1: {exit1}")
    if init_from is not None:
        log(f"start: the trained parameters of {init_from} (fresh optimizer, step 0)")
    if raw.get("anneal"):
        log(f"annealing phase: { {k: v for k, v in raw['anneal'].items() if not k.startswith('_')} }")

    try:
        t0 = time.time()
        done_path = run_dir / "checkpoints" / "final.pt"
        if args.resume and done_path.exists():
            log("training already finished; running the final evaluation only")
            ck = load_params(done_path, model, pfc)
            res = {"step": ck["step"], "stop": ck.get("stop")}
        else:
            res = train(model, pfc, c, seed, run_dir, resume=bool(args.resume), log=log, start=start,
                        end_step=end_step, hours=args.hours)
            if res.pop("paused"):
                log(f"training: {time.time() - t0:.0f} s; paused, no final evaluation yet")
                return
        log(f"training: {time.time() - t0:.0f} s; final evaluation ...")
        fe = final_eval(model, pfc, c, seed)
        verdict, lines = final_report(fe, c, raw, seed, res)
        (run_dir / "final_eval.json").write_text(json.dumps({"seed": seed, **res, **fe, "learned": verdict},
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
