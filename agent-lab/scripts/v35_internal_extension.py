"""Matched continuation from a first-round checkpoint with short or longer queries."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from scripts.v35_internal_traversal import evaluate, run_ceiling, train_seed
from scripts.v35_paper_capacity import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=("short","long"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    torch.set_num_threads(1)
    if args.run is None:
        old = json.loads((source/"run_meta.json").read_text())["config"]
        seed = old["seeds"][0]
        cfg = dict(old, updates=old["updates"]+6000, seeds=[seed], copies=[8,32],
                   train_hops=old["train_hops"] if args.condition=="short" else list(range(1,9)),
                   test_hops=[2,4,6,8,10],test_loads=[8,24,32],test_seed=old["test_seed"]+19047)
        run = new_run_dir("v35_internal_"+args.condition)
        orig = json.loads((source/"frozen_hashes.json").read_text())
        write_run_meta(run,cfg,cfg["train_seed"],extra=dict(source=str(source), condition=args.condition,
                       parents={k:v for k,v in orig.items() if k.endswith(f"_{seed}.pt")}))
    else:
        run = args.run.resolve()
    meta = json.loads((run/"run_meta.json").read_text())
    if source != Path(meta["source"]) or args.condition != meta["condition"]:
        raise ValueError("Incompatible continuation")
    cfg = meta["config"]
    print(run, flush=True)
    if args.detach:
        with (run/"continuation.log").open("a") as log:
            command = [sys.executable, "-m","scripts.v35_internal_extension",args.condition,
                       "--source",str(source),"--run",str(run)]
            subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                             start_new_session=True)
        return
    if not (run/"ceiling.json").exists():
        run_ceiling(cfg,run)
    for filename, expected in meta["parents"].items():
        if digest(source/filename) != expected:
            raise ValueError("Parent checkpoint changed")
        if not (run/filename).exists():
            shutil.copyfile(source/filename,run/filename)
    train_seed(cfg,run,cfg["seeds"][0])
    evaluate(cfg,run)


if __name__ == "__main__":
    main()
