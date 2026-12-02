"""Train or fine-tune a unified GRU PFC on all 9 dual-environment Stage A + Stage B tasks.

Run from agent-lab/:
    HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs \
        .venv/bin/python -m scripts.v35_dual_train --config configs/v35/dual_9task_m4_light.json --seed 0 --threads 4
    HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs \
        .venv/bin/python -m scripts.v35_dual_train --resume <run dir> --threads 4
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
from hpcpfc_lab.tasks.route_dual_train import (
    config_summary,
    final_eval,
    final_report,
    init_checkpoint_path,
    init_from_checkpoint,
    load_dual_train_config,
    make_dual_pfc,
    train,
)
from hpcpfc_lab.tasks.route_train import setup_exit1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="training config JSON (new runs)")
    ap.add_argument("--seed", type=int, default=None, help="default: config's first seed")
    ap.add_argument("--resume", default=None, help="run directory to continue from checkpoints/latest.pt")
    ap.add_argument("--init-run", default=None, help="override init run directory for fine-tuning")
    ap.add_argument("--max-steps", type=int, default=None, help="override curriculum.max_steps")
    ap.add_argument("--anneal-steps", type=int, default=None, help="override anneal.steps")
    ap.add_argument("--anneal-lr-scale", type=float, default=None, help="override anneal.lr_scale")
    ap.add_argument("--lr", type=float, default=None, help="override train.lr")
    ap.add_argument("--lr-warmup", type=int, default=None, help="override train.lr_warmup")
    ap.add_argument("--min-jump-blank", default=None,
                    help="override train.min_jump_blank (float in (0, 1), or 'none'/'null')")
    ap.add_argument("--eval-every", type=int, default=None, help="override eval.every")
    ap.add_argument("--eval-n", type=int, default=None, help="override eval.n")
    ap.add_argument("--final-n", type=int, default=None, help="override eval.final_n")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="override run.checkpoint_every")
    ap.add_argument("--keep-every", type=int, default=None, help="override run.keep_every (0 disables)")
    ap.add_argument("--batch", type=int, default=None, help="override train.batch")
    ap.add_argument("--hours", type=float, default=None, help="pause at a step boundary after this many hours")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default="v35_dual_9task", help="run directory tag")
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
        overrides = {
            ("curriculum", "max_steps"): args.max_steps,
            ("anneal", "steps"): args.anneal_steps,
            ("anneal", "lr_scale"): args.anneal_lr_scale,
            ("train", "lr"): args.lr,
            ("train", "lr_warmup"): args.lr_warmup,
            ("eval", "every"): args.eval_every,
            ("eval", "n"): args.eval_n,
            ("eval", "final_n"): args.final_n,
            ("run", "checkpoint_every"): args.checkpoint_every,
            ("run", "keep_every"): (None if args.keep_every == 0 else args.keep_every),
            ("train", "batch"): args.batch,
        }
        for (block, key), v in overrides.items():
            if v is not None or (key == "keep_every" and args.keep_every == 0):
                raw.setdefault(block, {})[key] = v
        if args.min_jump_blank is not None:
            low = args.min_jump_blank.strip().lower()
            raw.setdefault("train", {})["min_jump_blank"] = None if low in ("none", "null") else float(low)
        seed = int(raw["seeds"][0] if args.seed is None else args.seed)
    c = load_dual_train_config(raw)

    model = build_model(c.model, seed)
    pfc = make_dual_pfc(model, c.route, seed)
    init_info = None
    if not args.resume:
        ck_path = init_checkpoint_path(c, seed, args.init_run)
        if ck_path is not None:
            if not ck_path.exists():
                ap.error(f"init checkpoint {ck_path} does not exist")
            init_info = init_from_checkpoint(ck_path, model, pfc)
        run_dir = new_run_dir(f"{args.tag}_s{seed}")
    exit1 = setup_exit1(model, c.exit1, seed, load=not args.resume)

    log_file = open(run_dir / "train.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    if args.resume:
        rec = {
            "time": dt.datetime.now().isoformat(timespec="seconds"),
            "command": [sys.executable, *sys.argv],
            "threads": args.threads,
            **{k: v for k, v in git_state().items() if k in ("commit", "branch", "dirty")},
        }
        path = run_dir / "resumes.json"
        prev = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps(prev + [rec], indent=1))
        log(f"=== resume {rec['time']} (commit {rec['commit'][:7]}, dirty {rec['dirty']}) ===")
    else:
        write_run_meta(run_dir, raw, seed, extra={
            "config_path": args.config, "threads": args.threads,
            "counts": model_counts(model, pfc), "exit1": exit1, "init": init_info,
        })

    log(f"run directory: {run_dir}")
    log(f"seed {seed}; {config_summary(c)}")
    if init_info is not None:
        log(f"init: {init_info['path']} (step {init_info['step']}); "
            f"widened {init_info['widened']}, copied {len(init_info['copied'])} params")
    else:
        log("init: from scratch (PyTorch default initialization)")
    log(f"exit 1: {exit1}")

    try:
        t0 = time.time()
        done_path = run_dir / "checkpoints" / "final.pt"
        if args.resume and done_path.exists():
            log("training already finished; running final evaluation only")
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
