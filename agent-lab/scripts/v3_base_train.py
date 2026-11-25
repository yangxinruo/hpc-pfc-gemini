"""Comparison training (v3.x direction 3): train one generic memory baseline without HPC (a Transformer or a DNC,
hpcpfc_lab.baselines) on the answers of the six route tasks, for a fixed number of steps, then evaluate it on the main
network's episodes twice: L = 2 .. 12 (final_eval.json) and L = 2 .. 24 (final_eval_long.json).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_base_train --config configs/v3/base_train.json --variant tf_rope_small --seed 0
    .venv/bin/python -m scripts.v3_base_train --resume <run dir>        # continue from checkpoints/latest.pt
    .venv/bin/python -m scripts.v3_base_train --config configs/v3/base_train.json --variant dnc_small --seed 0 \
        --steps 30 --anneal-steps 0 --warmup 0 --eval-every 30 --final-lengths 24 --tag v3_base_pilot   # a pilot

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ with run_meta.json, train.log (everything printed), history.json,
evals.json, checkpoints/ (latest.pt, a kept step<N>.pt every run.keep_every steps, final.pt), final_eval.json /
final_report.txt and final_eval_long.json / final_report_long.txt. The default tag is v3_base_<variant>. A resume
appends a record to resumes.json; a run with checkpoints/final.pt only runs the final evaluations it does not have yet.

--hours: stop at the first step boundary after this many hours with latest.pt written, to be resumed (the jobs of a
chain on the cluster: scripts/hoffman2/base_job.sh); the final evaluations also wait for the next job when less than
--final-reserve hours are left.
--final-lengths L ...: run the final evaluations only on these route lengths (a pilot: the heaviest conditions, to
measure time and memory; their episodes are then not the final evaluation's) and write final_eval_pilot*.json.
--lr: override the variant's learning rate (the learning-rate pilot).
--long-slots N: with --resume of a finished DNC run, only the evaluation on longer routes with N memory slots instead
of the variant's n_slots_long (final_eval_long_slots<N>.json / final_report_long_slots<N>.txt; run_meta.json is not
changed). The DNC trains with n_slots; on the same episodes, more slots in the evaluation change its answers, so the
longer routes are evaluated with both.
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

from hpcpfc_lab.baselines.train import (build_net, final_eval, final_report, load_baseline_config, load_ck, n_params,
                                        net_kwargs, summary, train_baseline)
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import git_state, new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.route_train import eval_conditions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="training config (new runs)")
    ap.add_argument("--variant", help="a key of the config's 'variants' (new runs)")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's first seed")
    ap.add_argument("--resume", default=None, help="run directory to continue (its run_meta.json's config and seed)")
    ap.add_argument("--lr", type=float, default=None, help="override the variant's learning rate (new runs)")
    ap.add_argument("--steps", type=int, default=None, help="override schedule.steps (new runs)")
    ap.add_argument("--anneal-steps", type=int, default=None, help="override schedule.anneal_steps (new runs)")
    ap.add_argument("--warmup", type=int, default=None, help="override schedule.warmup (new runs)")
    ap.add_argument("--eval-every", type=int, default=None, help="override eval.every (new runs)")
    ap.add_argument("--eval-n", type=int, default=None, help="override eval.n (new runs)")
    ap.add_argument("--final-n", type=int, default=None, help="override eval.final_n (new runs)")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="override run.checkpoint_every (new runs)")
    ap.add_argument("--keep-every", type=int, default=None, help="override run.keep_every (new runs)")
    ap.add_argument("--final-lengths", type=int, nargs="*", default=None,
                    help="final evaluations on these L only (pilot)")
    ap.add_argument("--hours", type=float, default=None, help="pause after this many hours (resume later)")
    ap.add_argument("--final-reserve", type=float, default=0.0,
                    help="with --hours: leave a final evaluation to the next job when fewer hours than this are left")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default=None, help="default: v3_base_<variant>")
    ap.add_argument("--long-slots", type=int, default=None,
                    help="with --resume of a finished DNC run: only the longer-route evaluation with this many slots")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t_start = time.time()
    deadline = None if args.hours is None else t_start + 3600 * args.hours

    if args.resume:
        run_dir = Path(args.resume)
        meta = json.loads((run_dir / "run_meta.json").read_text())
        raw, seed, variant = meta["config"], int(meta["seed"]), meta["variant"]
    else:
        if not args.config or not args.variant:
            ap.error("--config and --variant are required for a new run")
        raw = json.loads(Path(args.config).read_text())
        variant = args.variant
        if args.lr is not None:
            raw.setdefault("variants", {}).setdefault(variant, {})["lr"] = float(args.lr)
        overrides = {("schedule", "steps"): args.steps, ("schedule", "anneal_steps"): args.anneal_steps,
                     ("schedule", "warmup"): args.warmup, ("eval", "every"): args.eval_every,
                     ("eval", "n"): args.eval_n, ("eval", "final_n"): args.final_n,
                     ("run", "checkpoint_every"): args.checkpoint_every, ("run", "keep_every"): args.keep_every}
        for (block, key), v in overrides.items():
            if v is not None:
                raw.setdefault(block, {})[key] = v
        seed = int(raw["seeds"][0] if args.seed is None else args.seed)
        run_dir = new_run_dir(f"{args.tag or 'v3_base_' + variant}_s{seed}")
    c = load_baseline_config(raw, variant)
    if args.long_slots is not None:
        if not args.resume or c.arch != "dnc" or args.final_lengths is not None:
            ap.error("--long-slots needs --resume of a DNC run (and no --final-lengths)")
        c.variant["n_slots_long"] = int(args.long_slots)

    log_file = open(run_dir / "train.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    model = build_model(c.base.model, seed)          # for the embedding E only (the episodes)
    net = build_net(c, model.cfg.n_s, seed)
    if args.resume:
        rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "command": [sys.executable, *sys.argv],
               "threads": args.threads, **{k: v for k, v in git_state().items() if k in ("commit", "branch", "dirty")}}
        path = run_dir / "resumes.json"
        prev = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps(prev + [rec], indent=1))
        log(f"=== resume {rec['time']} (commit {rec['commit'][:7]}, dirty {rec['dirty']}) ===")
    else:
        write_run_meta(run_dir, raw, seed, extra={"config_path": args.config, "variant": variant,
                                                  "threads": args.threads, "n_params": n_params(net)})
    log(f"run directory: {run_dir}")
    log(f"seed {seed}; {summary(c, net)}")

    try:
        done_path = run_dir / "checkpoints" / "final.pt"
        if args.resume and done_path.exists():
            log("training already finished; final evaluations only")
            ck = load_ck(done_path, net)
            res = {"step": ck["step"], "stop": ck.get("stop")}
        else:
            res = train_baseline(net, model, c, seed, run_dir, resume=bool(args.resume), log=log, deadline=deadline)
        if res.get("paused"):
            log(f"paused after {time.time() - t_start:.0f} s at step {res['step']}")
            return
        pilot = args.final_lengths is not None
        evals = ((False, "final_eval"), (True, "final_eval_long"))
        if args.long_slots is not None:
            if not done_path.exists():
                log(f"--long-slots: {done_path} missing (training not finished); nothing done")
                return
            evals = ((True, f"final_eval_long_slots{args.long_slots}"),)
        for long, name in evals:
            out = run_dir / f"{name}{'_pilot' if pilot else ''}.json"
            if out.exists():
                log(f"{out.name} exists; skipped")
                continue
            if deadline is not None and time.time() > deadline - 3600 * args.final_reserve:
                log(f"less than {args.final_reserve} h left: {out.name} is left to the next job")
                return
            cfg = c.long if long else c.base
            conds = None
            if pilot:
                conds = [x for x in eval_conditions(cfg.eval, cfg.route, cfg.train.rules, cfg.train.k_max)
                         if x["L"] in args.final_lengths]
                if not conds:
                    log(f"{name}: no condition with L in {args.final_lengths}; skipped")
                    continue
            log(f"{name}: {'L ' + str(args.final_lengths) + ' only (pilot)' if pilot else 'all conditions'} ...")
            fe = final_eval(net, model, c, seed, long=long, conds=conds)
            lines = final_report(fe, c, seed, res, long=long)
            out.write_text(json.dumps({"seed": seed, "variant": variant, **res, **net_kwargs(c, long), **fe},
                                      default=jsonable))
            out.with_name(out.stem.replace("final_eval", "final_report") + ".txt").write_text("\n".join(lines) + "\n")
            log(f"{name}: {fe['seconds']:.0f} s")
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
