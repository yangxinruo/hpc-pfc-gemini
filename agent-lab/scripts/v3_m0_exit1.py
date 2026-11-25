"""v3-M0 check 15: exit 1 pretrained on the whole square, at least 5 P_r seeds; each P_r frozen, then a new reader
trained in the training region only (hpcpfc_lab.model.v3_m0_exit1). Report only: no pass line, it does not block
the milestone (model spec v3.3 section 10).

Run from agent-lab/ (about a minute per training run of 12000 steps):
    .venv/bin/python -m scripts.v3_m0_exit1 --config configs/v3/m0.json
    .venv/bin/python -m scripts.v3_m0_exit1 --config configs/v3/m0.json --steps 300 --p-seeds 0 --tag v3_m0_exit1_smoke

The config's "exit1" block names the codes (of its "codes" list) and the sizes. The model seed equals the P_r seed
(the lattice CA3 does not depend on it; the random CA3 does). Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>/ with
run_meta.json, log.txt, results.json (rows and the per-stage summary) and exit1_<code>_seed<k>.pt, the pretrained
P_r of stage "whole" ({"weight": (d_r, N_h) acting on h itself, ...}). Figure: scripts/v3_plot_m0.py --exit1.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
from pathlib import Path

import torch

from hpcpfc_lab.model.v3_m0_check import load_v3_m0_config, make_model
from hpcpfc_lab.model.v3_m0_exit1 import Exit1Params, run_exit1, summarize
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override exit1.steps")
    ap.add_argument("--p-seeds", type=int, nargs="*", help="override exit1.p_seeds")
    ap.add_argument("--codes", nargs="*", help="override exit1.codes")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_m0_exit1")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    codes, _, _, raw = load_v3_m0_config(args.config)
    prm = Exit1Params.from_dict(raw["exit1"])
    changes = {k: v for k, v in (("steps", args.steps), ("p_seeds", tuple(args.p_seeds) if args.p_seeds else None),
                                 ("codes", tuple(args.codes) if args.codes else None)) if v is not None}
    prm = dataclasses.replace(prm, **changes)
    by_name = {c.name: c for c in codes}
    unknown = set(prm.codes) - set(by_name)
    if unknown:
        raise SystemExit(f"exit1.codes {sorted(unknown)} are not codes of {args.config}")
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, list(prm.p_seeds),
                   extra={"config_path": args.config, "exit1": dataclasses.asdict(prm),
                          "model_configs": {n: dataclasses.asdict(by_name[n].cfg) for n in prm.codes}})
    log_file = (run_dir / "log.txt").open("a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    results = {}
    for name in prm.codes:
        cfg = by_name[name].cfg
        rows = []
        for s in prm.p_seeds:
            t0 = time.time()
            log(f"{name}, P_r seed {s} (N_h {cfg.ca3_cells}, d_r {cfg.d_r}, {prm.steps} steps per training run)")
            r, weight = run_exit1(make_model(cfg, s), prm, s, log)
            rows += r
            torch.save({"weight": weight, "code": name, "p_seed": s, "d_r": cfg.d_r, "steps": prm.steps,
                        "regions": prm.regions, "note": "stage 'whole': pretrained on the whole square; acts on h"},
                       run_dir / f"exit1_{re.sub(r'[^A-Za-z0-9.]+', '-', name)}_seed{s}.pt")
            log(f"  {time.time() - t0:.0f}s")
            results[name] = {"rows": rows, "summary": summarize(rows)}
            (run_dir / "results.json").write_text(json.dumps(
                {"exit1": dataclasses.asdict(prm), "results": results}, indent=1, default=jsonable))
    chance = 1 / (2 * prm.disp_max + 1) ** 2
    lines = [f"exit 1, displacement (dx, dy in -{prm.disp_max} .. {prm.disp_max}) from r = P_r h at two points; chance "
             f"{chance:.4f}; regions {prm.regions}; accuracy per P_r seed {list(prm.p_seeds)} (readers averaged)", ""]
    body = []
    for name, res in results.items():
        for stage, v in res["summary"].items():
            body.append([name, stage, " ".join(f"{a:.3f}" for a in v["train"]), " ".join(f"{a:.3f}" for a in v["test"]),
                         f"{min(v['test']):.3f}", f"{sorted(v['test'])[len(v['test']) // 2]:.3f}"])
    lines.append(table(["code", "stage", "training region", "test region", "test min", "test median"], body))
    report = "\n".join(lines)
    log(report)
    (run_dir / "report.txt").write_text(report + "\n")
    log(f"\nrun directory: {run_dir}")


if __name__ == "__main__":
    main()
