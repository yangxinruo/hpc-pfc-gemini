"""v3-M3: how large is each loss term's gradient through HPC next to its gradient through PFC alone?
(hpcpfc_lab.tasks.v3_m3_check.gradient_paths). Measured while a fresh GRU PFC overfits the fixed batch of
scripts/v3_m3_overfit.py with no gradient through HPC. It is the reason for v3-M3's gradient paths (train.hpc_grad =
"answer_open"): the imitation terms' gradient through HPC grows to 10 - 1000 times the direct one within a few
hundred steps, so they go back through PFC alone; the answer term's is reported with the closed loop (PFC's later
commands react, in the derivative, to earlier ones) and with the open loop that training uses.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m3_grad_paths --config configs/v3/m3_checks.json --seeds 0 1 2

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_m3_grad_paths/ with run_meta.json, log.txt and results.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, table
from hpcpfc_lab.tasks.v3_m3_check import build_training_model, gradient_paths
from scripts.v3_m3_check import load_check_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="v3_m3_grad_paths")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    c, prm, _, raw = load_check_config(args.config)
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, args.seeds, extra={"config_path": args.config, "steps": args.steps,
                                                    "every": args.every, "threads": args.threads})
    log_file = open(run_dir / "log.txt", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    results = {}
    for s in args.seeds:
        model, _ = build_training_model(c, s)
        results[s] = gradient_paths(model, c, prm, s, args.steps, args.every, log)
    measured = [r for res in results.values() for r in res["rows"] if r["step"] > 0]
    rows = []
    for name, key, base in (("answer, closed loop", "answer_hpc", "answer_direct"),
                            ("answer, open loop", "answer_open", "answer_direct"),
                            ("command (imitation)", "cmd_hpc", "cmd_direct"),
                            ("cue (imitation)", "cue_hpc", "cue_direct")):
        hpc = [r[key] for r in measured]
        ratio = [r[key] / r[base] for r in measured]
        rows.append([name, f"{np.median(hpc):.3g}", f"{np.max(hpc):.3g}", f"{np.median(ratio):.3g}",
                     f"{np.max(ratio):.3g}"])
    log("gradient through HPC, over the measured steps after step 0 and the seeds "
        f"{args.seeds} (norm on the trained parameters; ratio to the same term's direct gradient):")
    log(table(["term", "median", "max", "median ratio", "max ratio"], rows))
    (run_dir / "results.json").write_text(json.dumps({"seeds": args.seeds, "results": results}, default=jsonable))
    log_file.close()


if __name__ == "__main__":
    main()
