"""M2a: seconds per training step (rollout with labels, backward, Adam) for the settings in m2.timing_settings, at
one or more torch thread counts (hpcpfc_lab.tasks.m2_check.time_training). Used to estimate M2b's length.

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2_timing --config configs/v11/m2_checks.json --threads 1 2 4 8

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_m2_timing/ with run_meta.json and results.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_check import load_m2_config, time_training


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--threads", type=int, nargs="*", default=[4])
    ap.add_argument("--seed", type=int, default=None, help="default: the config's first seed")
    ap.add_argument("--tag", default="v11_m2_timing")
    args = ap.parse_args()

    cfg, sp, tp, prm, seeds, raw = load_m2_config(args.config)
    seed = seeds[0] if args.seed is None else args.seed
    run_dir = new_run_dir(args.tag)
    machine = {"platform": platform.platform(), "processor": platform.processor(), "torch": torch.__version__}
    write_run_meta(run_dir, raw, seed, extra={"config_path": args.config, "threads": args.threads,
                                              "machine": machine})
    print(f"run directory: {run_dir}", flush=True)
    model = build_model(cfg, seed)
    rows = []
    for n in args.threads:
        torch.set_num_threads(n)
        t0 = time.time()
        rows += time_training(model, sp, tp, prm, seed, log=lambda s: print(s, flush=True))["rows"]
        print(f"threads {n}: {time.time() - t0:.0f} s", flush=True)
    (run_dir / "results.json").write_text(json.dumps({"seed": seed, "machine": machine, "rows": rows}, indent=1,
                                                     default=jsonable))
    print(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
