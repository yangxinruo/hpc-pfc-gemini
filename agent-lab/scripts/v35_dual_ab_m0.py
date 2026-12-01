"""Run v3.5 dual-environment Stage A & B no-training M0 checks and zero-shot evaluations.

Run from agent-lab/ (with HPC_PFC_RUNS set):
    .venv/bin/python -m scripts.v35_dual_ab_m0 --config configs/v35/dual_ab_m0.json
    .venv/bin/python -m scripts.v35_dual_ab_m0 --config configs/v35/dual_ab_m0.json --checks A_JUMP B_ORACLE
"""

from __future__ import annotations

import argparse
import json

import torch

from hpcpfc_lab.model.config import load_json
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.v35_dual_ab_m0 import ALL_CHECKS, format_report, run_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checks", nargs="*", default=None, choices=ALL_CHECKS)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v35_dual_ab_m0")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    raw = load_json(args.config)
    if args.seeds is not None:
        raw["seeds"] = list(args.seeds)

    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, seed=int(raw.get("seeds", [0])[0]),
                   extra={"config_path": args.config, "threads": args.threads,
                          "checks": args.checks or list(ALL_CHECKS)})

    res = run_all(raw, checks=None if args.checks is None else tuple(args.checks))
    lines = format_report(res)
    report_txt = "\n".join(lines) + "\n"
    (run_dir / "report.txt").write_text(report_txt)
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, default=jsonable))
    print(report_txt)
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
