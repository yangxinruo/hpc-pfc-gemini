"""M1 checks without training: stage A's oracle ceiling, HPC alone, recovery (hpcpfc_lab.tasks.m1_check).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m1_check --config configs/v11/m1_stage_a.json
    .venv/bin/python -m scripts.v11_m1_check --config configs/v11/m1_stage_a.json --seeds 0 --checks recovery

Prints a report and the pass / fail of each criterion per seed, and writes
$HPC_PFC_RUNS/lab/<stamp>_v11_<config stem>/ with run_meta.json, report.txt and results.json.
Figures: scripts/v11_plot_m1.py.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.tasks.m1_check import CHECKS, DRIVERS, HPC_ALONE_RULES, driver_name, evaluate, load_m1_config, run_m1


def _pool(rows: list[dict], keys: tuple, value: str, weight: str | None = None) -> dict:
    """Mean of `value` over rows grouped by `keys` (rows of one seed)."""
    acc = defaultdict(list)
    for r in rows:
        acc[tuple(r[k] for k in keys)].append(r[value])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def format_report(results: dict, verdicts: dict, cfg, sp, prm) -> str:
    seeds = list(results)
    R = [results[s] for s in seeds]
    out = [f"seeds: {seeds}  (floats mean+-sd over seeds; integers per seed)",
           f"model: periods {cfg.periods}, N_h {cfg.n_h}, N_s {cfg.n_s}, V {cfg.n_items}+3, write {cfg.write_rule} "
           f"(delta {cfg.rls_delta:g}), {cfg.dtype}",
           f"stage A: L {list(sp.lengths)}, D {list(sp.delays)}, regions {sp.regions}, objects {sp.item_sets}, "
           f"T_q = oracle steps + {sp.query_slack}; {prm.n_per_condition} episodes per (rule, L, D, region, objects)", ""]

    if "ceiling" in R[0]:
        out.append(f"== ceiling: the oracle in PFC's place; episode accuracy per (driver, L), pooled over D, regions "
                   f"and objects. Non-fixed scaffold points: {stats([r['ceiling']['n_nonfixed'] for r in R])}")
        per = [_pool(r["ceiling"]["rows"], ("driver", "L"), "episode_acc") for r in R]
        rows = [[driver_name(*d), str(L), stats([p[(driver_name(*d), L)] for p in per])]
                for d in DRIVERS for L in sp.lengths]
        out.append(table(["driver", "L", "episode acc"], rows))
        out.append("lowest condition per driver, and wrong episodes (all / with a slot on a non-fixed point):")
        rows = []
        for d in DRIVERS:
            name = driver_name(*d)
            mins, wrong, expl, steps = [], [], [], []
            for r in R:
                rs = [x for x in r["ceiling"]["rows"] if x["driver"] == name]
                mins.append(min(x["episode_acc"] for x in rs))
                wrong.append(sum(x["n_wrong"] for x in rs))
                expl.append(sum(x["n_wrong_nonfixed"] for x in rs))
                steps.append(max(x["steps_max"] - x["oracle_steps"] for x in rs))
            rows.append([name, stats(mins), stats(wrong), stats(expl), stats(steps)])
        out.append(table(["driver", "min acc", "wrong", "wrong, non-fixed", "max(steps - oracle_steps)"], rows))
        per_split = [_pool(r["ceiling"]["rows"], ("region", "items"), "episode_acc") for r in R]
        out.append("by split (all drivers): " + ", ".join(
            f"region {k[0]} / objects {k[1]}: {stats([p[k] for p in per_split])}" for k in per_split[0]))
        n_set = {(x["L"], x["items"]): x["n_from_set"] for x in R[0]["ceiling"]["rows"]}
        short = sorted({(L, it, n) for (L, it), n in n_set.items() if n < L})
        if short:
            out.append("objects per sequence from the requested set where the set is too small: "
                       + ", ".join(f"L {L} {it}: {n}" for L, it, n in short))
        out.append("")

    if "hpc_alone" in R[0]:
        out.append("== HPC alone (cue BEGIN + jump, then +x; answer = item nearest to x_rec); A4 not scored")
        per_e = [_pool(r["hpc_alone"]["rows"], ("rule", "L"), "episode_acc") for r in R]
        per_a = [_pool(r["hpc_alone"]["rows"], ("rule", "L"), "answer_acc") for r in R]
        rows = [[rule, str(L), stats([p[(rule, L)] for p in per_e]), stats([p[(rule, L)] for p in per_a])]
                for rule in HPC_ALONE_RULES for L in sp.lengths]
        out.append(table(["rule", "L", "episode acc", "answer acc"], rows))
        out.append("")

    if "recovery" in R[0]:
        out.append("== recovery: one random wrong command before the last answer (D = 0, training region / objects)")
        keys = [(r["driver"], r["L"]) for r in R[0]["recovery"]["rows"]]
        rows = []
        for i, (name, L) in enumerate(keys):
            get = lambda k: [r["recovery"]["rows"][i][k] for r in R]
            rows.append([name, str(L), stats(get("ref_acc")), stats(get("acc")), stats(get("n_wrong")),
                         stats(get("n_wrong_nonfixed")), stats(get("acc_within_Tq")), stats(get("extra_mean")),
                         stats(get("extra_max")), stats(get("acc_jump_perturb")), stats(get("acc_move_perturb"))])
        out.append(table(["driver", "L", "unperturbed", "perturbed", "wrong", "wrong, non-fixed", "within T_q",
                          "extra steps", "max extra", "acc (wrong jump)", "acc (wrong move)"], rows))
        out.append("")

    out.append("== pass / fail")
    keys = list(verdicts[seeds[0]])
    out.append(table(["criterion"] + [f"seed {s}" for s in seeds],
                     [[k] + ["pass" if verdicts[s][k] else "FAIL" for s in seeds] for k in keys]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--checks", nargs="*", choices=list(CHECKS), help="run only these checks")
    ap.add_argument("--tag", default=None, help="run directory tag (default: v11_<config stem>)")
    args = ap.parse_args()

    cfg, sp, prm, seeds, raw = load_m1_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"v11_{Path(args.config).stem}")
    counts = model_counts(build_model(cfg, seeds[0]))
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "checks": args.checks or list(CHECKS),
                                               "counts": counts})
    print(f"run directory: {run_dir}", flush=True)
    results, verdicts = {}, {}
    for s in seeds:
        t0 = time.time()
        results[s] = run_m1(cfg, sp, prm, s, args.checks)
        verdicts[s] = evaluate(results[s], prm)
        print(f"seed {s}: {time.time() - t0:.1f}s, {sum(verdicts[s].values())}/{len(verdicts[s])} criteria pass",
              flush=True)
    report = format_report(results, verdicts, cfg, sp, prm)
    print(report)
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "results.json").write_text(json.dumps({"seeds": seeds, "results": results, "verdicts": verdicts,
                                                      "counts": counts}, indent=1, default=jsonable))
    print(f"\nrun directory: {run_dir}")
    if not all(all(v.values()) for v in verdicts.values()):
        raise SystemExit("some M1 criteria failed")


if __name__ == "__main__":
    main()
