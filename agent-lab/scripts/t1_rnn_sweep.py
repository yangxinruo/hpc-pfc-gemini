"""Rank sweep for T1's trained PFC: runs a training script (--train-module: scripts.t1_rnn_train for the first
form, scripts.t1_seek_train for variant 2, scripts.t1_cue_train for variant 1, scripts.t1_query_train for the first
form with the I-query interface) for every (rank, seed) in parallel subprocesses, each in its own run directory inside
one sweep directory. --axis readback (default) sweeps the readback rank (--ranks, --readback-v); --axis content sweeps
the content channel's rank (--content-ranks; variants 1 and 2); --axis query sweeps the query channel's rank
(--query-ranks; I-query); --axis envs sweeps the number of training environments (--n-train-envs; split.n_train_envs,
"fresh" = a new placement every trial); --axis rooms sweeps the number of training rooms (--n-train-rooms;
rooms.n_train_rooms, "fresh" = a new room every batch; the config needs a rooms section, see configs/t1_rooms/); --axis
none runs the config as it is (with --set) for every seed. The rest from the config and --set.

Run from agent-lab/ (long: start with nohup; the sweep can be resumed with --sweep-dir):
    nohup .venv/bin/python -m scripts.t1_rnn_sweep --config configs/t1_rnn/ring1d.json \\
        --ranks 1 2 4 8 16 32 64 full --readback-v learned random --seeds 0 1 2 --jobs 6 --threads 2 \\
        > /dev/null 2>&1 &
    .venv/bin/python -m scripts.t1_rnn_sweep --sweep-dir <sweep dir>        # resume: skip finished runs,
                                                                           # continue unfinished ones
    nohup .venv/bin/python -m scripts.t1_rnn_sweep --train-module scripts.t1_seek_train \
        --config configs/t1_seek/ring1d.json --axis content --content-ranks 0 1 4 16 32 64 full \
        --set pfc.readback_rank=8 --jobs 6 --threads 2 > /dev/null 2>&1 &

Writes $HPC_PFC_RUNS/lab/<stamp>_<task>_sweep_<config stem>/ (task: t1_rnn, t1_seek or t1_cue) with run_meta.json,
sweep.json (the runs and their arguments), sweep.log, logs/<run>.log, and one run directory per (rank, seed):
<readback>_s<seed>/ (readback: full, r<rank>_learned, r<rank>_random; "full" has no V, so it runs once per seed
whatever --readback-v is), or with --axis content <content>_s<seed>/ (content: c<rank>, cfull; c0 = no content
channel), with --axis query <query>_s<seed>/ (query: q<rank>, qfull), with --axis envs e<n>_s<seed>/ (efresh), with
--axis rooms rooms<n>_s<seed>/ (roomsfresh), with --axis none run_s<seed>/. Figures:
scripts/plot_t1_rnn.py / scripts/plot_t1_seek.py / scripts/plot_t1_cue.py / scripts/plot_t1_query.py
--run-dirs <sweep dir>/*_s*/.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from hpcpfc_lab.paths import new_run_dir, write_run_meta


def plan_runs(args) -> list[dict]:
    runs = []
    if args.axis == "none":
        return [{"name": f"run_s{s}", "seed": s, "set": [f"train.torch_threads={args.threads}"] + list(args.set)}
                for s in args.seeds]
    if args.axis == "envs":
        for e in args.n_train_envs:
            for s in args.seeds:
                sets = [f"split.n_train_envs={'null' if e == 'fresh' else int(e)}",
                        f"train.torch_threads={args.threads}"] + list(args.set)
                runs.append({"name": f"e{e}_s{s}", "seed": s, "set": sets})
        return runs
    if args.axis == "rooms":
        for e in args.n_train_rooms:
            for s in args.seeds:
                sets = [f"rooms.n_train_rooms={'null' if e == 'fresh' else int(e)}",
                        f"train.torch_threads={args.threads}"] + list(args.set)
                runs.append({"name": f"rooms{e}_s{s}", "seed": s, "set": sets})
        return runs
    if args.axis == "query":
        for c in args.query_ranks:
            name = "qfull" if c == "full" else f"q{int(c)}"
            for s in args.seeds:
                sets = [f"pfc.query_rank={'null' if c == 'full' else int(c)}",
                        f"train.torch_threads={args.threads}"] + list(args.set)
                runs.append({"name": f"{name}_s{s}", "seed": s, "set": sets})
        return runs
    if args.axis == "content":
        for c in args.content_ranks:
            name = "cfull" if c == "full" else f"c{int(c)}"
            for s in args.seeds:
                sets = [f"pfc.content_rank={'null' if c == 'full' else int(c)}",
                        f"train.torch_threads={args.threads}"] + list(args.set)
                runs.append({"name": f"{name}_s{s}", "seed": s, "set": sets})
        return runs
    for r in args.ranks:
        kinds = ["learned"] if r == "full" else args.readback_v
        for v in kinds:
            name = "full" if r == "full" else f"r{int(r)}_{v}"
            for s in args.seeds:
                sets = [f"pfc.readback_rank={'null' if r == 'full' else int(r)}", f"pfc.readback_v={v}",
                        f"train.torch_threads={args.threads}"] + list(args.set)
                runs.append({"name": f"{name}_s{s}", "seed": s, "set": sets})
    return runs


def launch(sweep_dir: Path, run: dict, config: str, threads: int, module: str) -> subprocess.Popen:
    rd = sweep_dir / run["name"]
    if rd.exists():
        cmd = [sys.executable, "-m", module, "--resume", str(rd)]
    else:
        cmd = [sys.executable, "-m", module, "--config", config, "--seed", str(run["seed"]),
               "--run-dir", str(rd)]
        for s in run["set"]:
            cmd += ["--set", s]
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "VECLIB_MAXIMUM_THREADS": str(threads)}
    log = (sweep_dir / "logs" / f"{run['name']}.log").open("a")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--ranks", nargs="+", default=["1", "2", "4", "8", "16", "32", "64", "full"])
    ap.add_argument("--readback-v", nargs="+", default=["learned", "random"], choices=["learned", "random"])
    ap.add_argument("--train-module", default="scripts.t1_rnn_train",
                    choices=["scripts.t1_rnn_train", "scripts.t1_seek_train", "scripts.t1_cue_train",
                             "scripts.t1_query_train"])
    ap.add_argument("--axis", default="readback", choices=["readback", "content", "query", "envs", "rooms", "none"])
    ap.add_argument("--n-train-envs", nargs="+", default=["1", "4", "16", "64"])
    ap.add_argument("--n-train-rooms", nargs="+", default=["4", "16", "64"])
    ap.add_argument("--content-ranks", nargs="+", default=["0", "1", "4", "16", "32", "64", "full"])
    ap.add_argument("--query-ranks", nargs="+", default=["1", "2", "4", "8", "16", "32", "full"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--set", action="append", default=[], help="extra config overrides for every run")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2, help="torch / BLAS threads per run")
    ap.add_argument("--sweep-dir", default=None, help="resume this sweep")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    if args.sweep_dir:
        sweep_dir = Path(args.sweep_dir)
        spec = json.loads((sweep_dir / "sweep.json").read_text())
    else:
        if not args.config:
            ap.error("--config is required unless --sweep-dir is given")
        task = args.train_module.rsplit(".", 1)[-1].removesuffix("_train")
        sweep_dir = new_run_dir(args.tag or f"{task}_sweep_{Path(args.config).stem}")
        spec = {"config": args.config, "jobs": args.jobs, "threads": args.threads, "runs": plan_runs(args),
                "train_module": args.train_module, "args": vars(args)}
        (sweep_dir / "sweep.json").write_text(json.dumps(spec, indent=1))
        (sweep_dir / "logs").mkdir()
        write_run_meta(sweep_dir, config=spec, seed=args.seeds)
    slog = (sweep_dir / "sweep.log").open("a")

    def say(msg):
        slog.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
        slog.flush()
        print(msg, flush=True)

    todo = [r for r in spec["runs"] if not (sweep_dir / r["name"] / "summary.json").exists()]
    say(f"sweep {sweep_dir}: {len(spec['runs'])} runs, {len(todo)} to do, {spec['jobs']} at a time")
    running: dict[str, subprocess.Popen] = {}
    failed = []
    while todo or running:
        while todo and len(running) < spec["jobs"]:
            run = todo.pop(0)
            running[run["name"]] = launch(sweep_dir, run, spec["config"], spec["threads"],
                                          spec.get("train_module", "scripts.t1_rnn_train"))
            say(f"start {run['name']}")
        time.sleep(5)
        for name, p in list(running.items()):
            if p.poll() is not None:
                del running[name]
                ok = p.returncode == 0 and (sweep_dir / name / "summary.json").exists()
                say(f"{'done' if ok else 'FAILED'} {name} (exit {p.returncode})")
                if not ok:
                    failed.append(name)
    say(f"finished; failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
