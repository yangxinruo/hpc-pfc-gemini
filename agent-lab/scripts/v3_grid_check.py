"""Checks without training of the field grid: the scripted controller of each of the 12 cells through the complete
step(), and recovery from one wrong command (hpcpfc_lab.tasks.v3_grid_check).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_grid_check --config configs/v3/grid_check.json
    .venv/bin/python -m scripts.v3_grid_check --config configs/v3/grid_check.json --seeds 0 --n 8     # quick

Prints, per region, the episode accuracy of every (cell, L) (the lowest over delays and seeds), the controller's steps
against the query length, the recovery table and the pass / fail of each criterion per seed; writes
$HPC_PFC_RUNS/lab/<stamp>_v3_grid_check/ with run_meta.json, report.txt and results.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from collections import defaultdict

import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.route_grid import CELL_NAMES, EXISTING, SPLITS
from hpcpfc_lab.tasks.v3_grid_check import CHECKS, evaluate, load_grid_check_config, run_grid_checks

ALIAS = {cell: rule for rule, cell in EXISTING.items()}


def held_mark(cell: str) -> str:
    """Which split holds the cell out (M = main, 2, 3), for the tables."""
    tags = [{"main": "M", "split2": "2", "split3": "3"}[s] for s in ("main", "split2", "split3") if cell in SPLITS[s]]
    return ",".join(tags)


def report(results: dict, verdicts: dict, rp, prm) -> list[str]:
    seeds = list(results)
    lines = [f"seeds {seeds}; {prm.n_per_condition} episodes per (cell, L, delay, region); delays {list(rp.delays)}; "
             f"k uniform on 1 .. L; objects '{prm.items}' (fresh embeddings per episode)", ""]
    if "ceiling" in results[seeds[0]]:
        rows = [r for s in seeds for r in results[s]["ceiling"]["rows"]]
        for region in prm.regions:
            low = defaultdict(lambda: 1.0)
            n = defaultdict(int)
            for r in rows:
                if r["region"] == region:
                    low[(r["cell"], r["L"])] = min(low[(r["cell"], r["L"])], r["acc"])
                    n[(r["cell"], r["L"])] += r["n"]
            lines.append(f"== ceiling, region '{region}': lowest episode accuracy over delays and seeds "
                         f"(held out in split: M = main, 2, 3)")
            lines.append(f"{'cell':>12s} {'':>5s} {'held':>5s}" + "".join(f"{'L' + str(L):>8s}" for L in rp.lengths)
                         + f"{'episodes':>10s}")
            for cell in CELL_NAMES:
                lines.append(f"{cell:>12s} {ALIAS.get(cell, ''):>5s} {held_mark(cell):>5s}"
                             + "".join(f"{low[(cell, L)]:8.3f}" for L in rp.lengths)
                             + f"{sum(n[(cell, L)] for L in rp.lengths):10d}")
            lines.append("")
        lines.append("== ceiling: steps after t_act until the last answer (max over everything) against the worst case "
                     "that sets the query length")
        lines.append(f"{'cell':>12s}" + "".join(f"{'L' + str(L):>10s}" for L in rp.lengths))
        for cell in CELL_NAMES:
            cells = []
            for L in rp.lengths:
                rs = [r for r in rows if r["cell"] == cell and r["L"] == L]
                cells.append(f"{max(r['steps_max'] for r in rs):>4d}/{rs[0]['oracle_steps']:<4d}")
            lines.append(f"{cell:>12s}" + "".join(f"{c:>10s}" for c in cells))
        lines.append("")
    if "recovery" in results[seeds[0]]:
        rows = [r for s in seeds for r in results[s]["recovery"]["rows"]]
        lines.append("== recovery: one random wrong command before the last answer; accuracy strict / lenient (lowest "
                     "over seeds), extra steps (max)")
        lines.append(f"{'cell':>12s}" + "".join(f"{'L' + str(L):>22s}" for L in prm.recovery_lengths))
        for cell in CELL_NAMES:
            cells = []
            for L in prm.recovery_lengths:
                rs = [r for r in rows if r["cell"] == cell and r["L"] == L]
                ex = max((r["extra_max"] for r in rs if r["extra_max"] is not None), default=0)
                cells.append(f"{min(r['strict_acc'] for r in rs):.3f} / {min(r['lenient_acc'] for r in rs):.3f} "
                             f"+{ex:<3d}")
            lines.append(f"{cell:>12s}" + "".join(f"{c:>22s}" for c in cells))
        lines.append("")
    lines.append("== criteria")
    for name in verdicts[seeds[0]]:
        lines.append(f"  {name:32s} " + "  ".join(f"seed {s}: {'PASS' if verdicts[s][name] else 'FAIL'}"
                                                   for s in seeds))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v3/grid_check.json")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--checks", nargs="*", default=list(CHECKS), choices=CHECKS)
    ap.add_argument("--n", type=int, default=None, help="override check.n_per_condition and check.n_recovery")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="v3_grid_check")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg, rp, cp, gp, prm, seeds, raw = load_grid_check_config(args.config)
    if args.n is not None:
        prm = dataclasses.replace(prm, n_per_condition=args.n, n_recovery=args.n)
        raw.setdefault("check", {}).update(n_per_condition=args.n, n_recovery=args.n)
    seeds = seeds if args.seeds is None else args.seeds
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, seeds[0], extra={"seeds": seeds, "checks": args.checks, "config_path": args.config})
    print(f"run directory: {run_dir}", flush=True)
    t0 = time.time()
    results, verdicts = {}, {}
    for s in seeds:
        results[s] = run_grid_checks(cfg, rp, cp, gp, prm, s, args.checks, log=lambda m: print(m, flush=True))
        verdicts[s] = evaluate(results[s], prm)
    lines = report(results, verdicts, rp, prm)
    lines.append(f"\n{time.time() - t0:.0f} s")
    print("\n".join(lines))
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    (run_dir / "results.json").write_text(json.dumps({"results": results, "verdicts": verdicts}, default=jsonable))


if __name__ == "__main__":
    main()
