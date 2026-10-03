"""Readback-rank sweep for T1's trained PFC: runs scripts/t1_rnn_train.py for every (readback, seed) in
parallel subprocesses, each in its own run directory inside one sweep directory.

Run from agent-lab/ (long: start with nohup; the sweep can be resumed with --sweep-dir):
    nohup .venv/bin/python -m scripts.t1_rnn_sweep --config configs/t1_rnn/ring1d.json \\
        --ranks 1 2 4 8 16 32 64 full --readback-v learned random --seeds 0 1 2 --jobs 6 --threads 2 \\
        > /dev/null 2>&1 &
    .venv/bin/python -m scripts.t1_rnn_sweep --sweep-dir <sweep dir>        # resume: skip finished runs,
                                                                           # continue unfinished ones

Writes $HPC_PFC_RUNS/lab/<stamp>_t1_rnn_sweep_<config stem>/ with run_meta.json, sweep.json (the runs and
their arguments), sweep.log, logs/<run>.log, and one run directory per (readback, seed):
<readback>_s<seed>/ (readback: full, r<rank>_learned, r<rank>_random). "full" has no V, so it runs once
per seed whatever --readback-v is. Figures: scripts/plot_t1_rnn.py --run-dirs <sweep dir>/*_s*/.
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
    for r in args.ranks:
        kinds = ["learned"] if r == "full" else args.readback_v
        for v in kinds:
            name = "full" if r == "full" else f"r{int(r)}_{v}"
            for s in args.seeds:
                sets = [f"pfc.readback_rank={'null' if r == 'full' else int(r)}", f"pfc.readback_v={v}",
                        f"train.torch_threads={args.threads}"] + list(args.set)
                runs.append({"name": f"{name}_s{s}", "seed": s, "set": sets})
    return runs


def launch(sweep_dir: Path, run: dict, config: str, threads: int) -> subprocess.Popen:
    rd = sweep_dir / run["name"]
    if rd.exists():
        cmd = [sys.executable, "-m", "scripts.t1_rnn_train", "--resume", str(rd)]
    else:
        cmd = [sys.executable, "-m", "scripts.t1_rnn_train", "--config", config, "--seed", str(run["seed"]),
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
        sweep_dir = new_run_dir(args.tag or f"t1_rnn_sweep_{Path(args.config).stem}")
        spec = {"config": args.config, "jobs": args.jobs, "threads": args.threads, "runs": plan_runs(args),
                "args": vars(args)}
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
            running[run["name"]] = launch(sweep_dir, run, spec["config"], spec["threads"])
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
