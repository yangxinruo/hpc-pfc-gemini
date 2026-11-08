"""M3 training: stage B on top of stage A from a stage-A checkpoint (hpcpfc_lab/tasks/m3_train.py).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m3_train --config configs/v11/m3_train.json --seed 0
    .venv/bin/python -m scripts.v11_m3_train --resume <run dir>                 # continue from latest.pt
    .venv/bin/python -m scripts.v11_m3_train --resume <run dir> --continue-failed --pause-at 20000
    .venv/bin/python -m scripts.v11_m3_train --config ... --seed 0 --max-steps 20 --eval-every 10   # smoke run

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ with run_meta.json, train.log, history.json, evals.json,
checkpoints/ (latest.pt, step<N>.pt, final.pt) and final_eval.json.

--init-run: the source run's directory, instead of $HPC_PFC_RUNS / init.run (e.g. a copy on the cluster).
--hours: stop at the first step boundary after this many hours (latest.pt written; resume later) without the final
evaluation, for jobs with a time limit.
--exit1-file: the pretrained exit 1 of a config with an "exit1" block, instead of $HPC_PFC_RUNS / exit1.pretrained.
--continue-failed (with --resume): a run that a fail_check stopped goes on as if it had not stopped (same random
streams); its final.pt and final_eval.json are kept as final_failed_step<N>.pt / final_eval_failed_step<N>.json.
--pause-at: pause at this step, after its evaluation (latest.pt written; resume later), without the final evaluation.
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
from hpcpfc_lab.tasks.m3_train import (config_summary, final_eval_ab, format_eval_ab, init_source_m3,
                                       load_m3_train_config, make_pfc_ab, train)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="training config (new runs)")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's first seed")
    ap.add_argument("--resume", default=None, help="run directory to continue (its run_meta.json's config and seed)")
    ap.add_argument("--init-run", default=None, help="source run directory (default: $HPC_PFC_RUNS / init.run)")
    ap.add_argument("--exit1-file", default=None,
                    help="pretrained exit 1 (default: $HPC_PFC_RUNS / exit1.pretrained, if the config has one)")
    ap.add_argument("--max-steps", type=int, default=None, help="override curriculum.max_steps (new runs)")
    ap.add_argument("--eval-every", type=int, default=None, help="override eval.every (new runs)")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="override run.checkpoint_every (new runs)")
    ap.add_argument("--final-n", type=int, default=None, help="override eval.final_n and rooms_eval.final_n (new runs)")
    ap.add_argument("--hours", type=float, default=None, help="pause after this many hours (resume later)")
    ap.add_argument("--continue-failed", action="store_true",
                    help="with --resume: go on after a fail_check stopped the run")
    ap.add_argument("--pause-at", type=int, default=None, help="pause at this step (resume later)")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default="v11_m3_train")
    args = ap.parse_args()
    if args.continue_failed and not args.resume:
        ap.error("--continue-failed needs --resume")
    torch.set_num_threads(args.threads)
    t_start = time.time()
    deadline = None if args.hours is None else t_start + 3600 * args.hours

    if args.resume:
        run_dir = Path(args.resume)
        meta = json.loads((run_dir / "run_meta.json").read_text())
        raw, seed, init = meta["config"], int(meta["seed"]), None
    else:
        if not args.config:
            ap.error("--config is required for a new run")
        raw = json.loads(Path(args.config).read_text())
        overrides = {("curriculum", "max_steps"): args.max_steps, ("eval", "every"): args.eval_every,
                     ("run", "checkpoint_every"): args.checkpoint_every, ("eval", "final_n"): args.final_n,
                     ("rooms_eval", "final_n"): args.final_n}
        for (block, key), v in overrides.items():
            if v is not None:
                raw.setdefault(block, {})[key] = v
        seed = int(raw["seeds"][0] if args.seed is None else args.seed)
        init = init_source_m3(raw, args.init_run)
        run_dir = new_run_dir(f"{args.tag}_s{seed}")
    c = load_m3_train_config(raw)

    log_file = open(run_dir / "train.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    model = build_model(c.model, int(raw["init"]["model_seed"]))
    pfc = make_pfc_ab(model, c.rooms, seed)
    if args.resume:
        rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "command": [sys.executable, *sys.argv],
               "threads": args.threads, **{k: v for k, v in git_state().items() if k in ("commit", "branch", "dirty")}}
        path = run_dir / "resumes.json"
        prev = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps(prev + [rec], indent=1))
        log(f"=== resume {rec['time']} (commit {rec['commit'][:7]}, dirty {rec['dirty']}) ===")
    else:
        write_run_meta(run_dir, raw, seed, extra={"config_path": args.config, "threads": args.threads,
                                                  "counts": model_counts(model, pfc), "init": init,
                                                  "exit1_file": args.exit1_file})
    log(f"run directory: {run_dir}")
    log(f"seed {seed} (HPC: model seed {raw['init']['model_seed']}); {config_summary(c)}")

    try:
        done_path = run_dir / "checkpoints" / "final.pt"
        if args.continue_failed:
            ck = torch.load(done_path, weights_only=False)
            if ck.get("stop") != "failed":
                raise ValueError(f"--continue-failed: {done_path} stopped with {ck.get('stop')!r}, not 'failed'")
            for p in (done_path, run_dir / "final_eval.json"):
                if p.exists():
                    p.rename(p.with_name(f"{p.stem}_failed_step{ck['step']:06d}{p.suffix}"))
            log(f"continuing after the fail check at step {ck['step']} (final.pt, final_eval.json kept as "
                f"*_failed_step{ck['step']:06d})")
        if args.resume and done_path.exists():
            log("training already finished; running the final evaluation only")
            ck = load_params(done_path, model, pfc)
            res = {"step": ck["step"], "stop": ck.get("stop")}
        else:
            res = train(model, pfc, c, seed, run_dir, resume=bool(args.resume), log=log,
                        init=None if init is None else Path(init["checkpoint"]), deadline=deadline,
                        exit1_path=args.exit1_file, clear_failed=args.continue_failed, pause_at=args.pause_at)
            if res.get("paused"):
                log(f"paused after {time.time() - t_start:.0f} s at step {res['step']}")
                return
        log(f"training: {time.time() - t_start:.0f} s; final evaluation ...")
        fe = final_eval_ab(model, pfc, c, seed)
        (run_dir / "final_eval.json").write_text(json.dumps({"seed": seed, **res, **fe}, default=jsonable))
        log(f"final evaluation: {fe['seconds_a']:.0f} + {fe['seconds_b']:.0f} s")
        for line in format_eval_ab(fe, c):
            log("  " + line)
        log(f"done; run directory: {run_dir}")
    except BaseException:
        log(traceback.format_exc())
        raise
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
