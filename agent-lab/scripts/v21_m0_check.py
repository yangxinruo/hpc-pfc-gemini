"""Run v2.1-M0 no-training checks (T-A through T-F) and optional zero-shot m3 diagnostic.

Run from agent-lab/:
    HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs \
        .venv/bin/python -m scripts.v21_m0_check --config configs/v35/v21_m0.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.v21_m0_check import format_report, run_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v35/v21_m0.json", help="check config JSON")
    ap.add_argument("--tag", default="v21_m0_check", help="run directory tag")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    raw = json.loads(Path(args.config).read_text())
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, seed=int(raw.get("seeds", [0])[0]),
                   extra={"config_path": args.config, "threads": args.threads})

    res = run_all(raw)
    lines = format_report(res)
    (run_dir / "results.json").write_text(json.dumps(res, indent=1, default=jsonable))
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    for line in lines:
        print(line, flush=True)
    print(f"run directory: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
