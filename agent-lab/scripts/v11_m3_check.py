"""M3 checks without training: stage B's oracle ceiling, HPC alone, recovery (hpcpfc_lab.tasks.m3_check).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m3_check --config configs/v11/m3_stage_b.json --workers 3 --threads 3
    .venv/bin/python -m scripts.v11_m3_check --config configs/v11/m3_stage_b.json --seeds 0 --checks recovery

Prints a report and the pass / fail of each criterion per seed, and writes
$HPC_PFC_RUNS/lab/<stamp>_v11_<config stem>/ with run_meta.json, report.txt and results.json.
--workers runs the seeds in parallel processes (each with --threads torch threads).
Figures: scripts/v11_plot_m3.py.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.tasks.m3_check import CHECKS, HPC_ALONE_RULES, evaluate, load_m3_config, run_m3
from hpcpfc_lab.tasks.room import ROOM_RULES


def _pool(rows: list[dict], keys: tuple, value: str) -> dict:
    """Mean of `value` over rows grouped by `keys` (rows of one seed)."""
    acc = defaultdict(list)
    for r in rows:
        acc[tuple(r[k] for k in keys)].append(r[value])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def _fmt_q(q: dict | None) -> str:
    return "-" if q is None else f"{q['0.0']:.1e} / {q['0.5']:.1e} / {q['1.0']:.1e}"


def format_report(results: dict, verdicts: dict, cfg, rp, prm) -> str:
    seeds = list(results)
    R = [results[s] for s in seeds]
    out = [f"seeds: {seeds}  (floats mean+-sd over seeds; integers per seed)",
           f"model: periods {cfg.periods}, N_h {cfg.n_h}, N_s {cfg.n_s}, V {cfg.n_items}+3, write {cfg.write_rule} "
           f"(delta {cfg.rls_delta:g}), {cfg.dtype}",
           f"stage B: n {list(rp.sides)}, K {list(rp.n_objects)}, D_walk {list(rp.walks)}, regions {rp.regions}, "
           f"objects {rp.item_sets} (resampled E: {list(rp.resample_sets)}), T_q = oracle steps + {rp.query_slack}; "
           f"{prm.n_per_condition} episodes per (rule, n, K, D_walk, region, objects)", ""]

    if "ceiling" in R[0]:
        out.append(f"== ceiling: the oracle in PFC's place; episode accuracy per (rule, n, K), pooled over D_walk, "
                   f"regions and objects. Non-fixed scaffold points: {stats([r['ceiling']['n_nonfixed'] for r in R])}")
        per = [_pool(r["ceiling"]["rows"], ("rule", "n", "K"), "episode_acc") for r in R]
        keys = list(per[0])
        out.append(table(["rule", "n", "K", "episode acc"],
                         [[k[0], str(k[1]), str(k[2]), stats([p[k] for p in per])] for k in keys]))
        out.append("lowest condition per rule; wrong episodes (all / with a room cell on a non-fixed point); "
                   "episodes leaving the room (all / non-fixed); max(steps - oracle_steps):")
        rows = []
        for rule in ROOM_RULES:
            mins, wrong, expl, left, left_nf, steps = [], [], [], [], [], []
            for r in R:
                rs = [x for x in r["ceiling"]["rows"] if x["rule"] == rule]
                mins.append(min(x["episode_acc"] for x in rs))
                wrong.append(sum(x["n_wrong"] for x in rs))
                expl.append(sum(x["n_wrong_nonfixed"] for x in rs))
                left.append(sum(x["n_left_room"] for x in rs))
                left_nf.append(sum(x["n_left_room_nonfixed"] for x in rs))
                steps.append(max(x["steps_max"] - x["oracle_steps"] for x in rs))
            rows.append([rule, stats(mins), stats(wrong), stats(expl), stats(left), stats(left_nf), stats(steps)])
        out.append(table(["rule", "min acc", "wrong", "wrong, non-fixed", "left room", "left, non-fixed",
                          "max(steps - oracle)"], rows))
        for keyname in ("D_walk", "region", "items"):
            per_k = [_pool(r["ceiling"]["rows"], (keyname,), "episode_acc") for r in R]
            out.append(f"by {keyname} (all rules): " + ", ".join(f"{k[0]}: {stats([p[k] for p in per_k])}"
                                                                 for k in per_k[0]))
        nu = [x["nu_in_room_max"] for r in R for x in r["ceiling"]["rows"] if x["nu_in_room_max"] is not None]
        if nu:
            out.append(f"address novelty nu on the oracle's query steps inside the room: max {max(nu):.1e}")
        short = sorted({(x["K"], x["items"], x["n_from_set"]) for x in R[0]["ceiling"]["rows"]
                        if x["n_from_set"] < x["K"]})
        if short:
            out.append("objects per room from the requested set where the set is too small: "
                       + ", ".join(f"K {K} {it}: {n}" for K, it, n in short))
        out.append("")

    if "hpc_alone" in R[0]:
        out.append("== HPC alone (stay; answer = item nearest to x_rec); B1, B3, B4 not scored")
        per = [_pool(r["hpc_alone"]["rows"], ("rule", "n", "K"), "episode_acc") for r in R]
        keys = list(per[0])
        out.append(table(["rule", "n", "K", "episode acc"],
                         [[k[0], str(k[1]), str(k[2]), stats([p[k] for p in per])] for k in keys]))
        for rule in HPC_ALONE_RULES:
            mins = [min(x["episode_acc"] for x in r["hpc_alone"]["rows"] if x["rule"] == rule) for r in R]
            out.append(f"{rule}: lowest condition {stats(mins)}")
        out.append("")

    if "recovery" in R[0]:
        out.append(f"== recovery: one random wrong command before the answer (K {prm.recovery_K}, D_walk "
                   f"{prm.recovery_walk}, training region / objects); nu = address novelty on query steps "
                   f"(min / median / max), tau = {prm.nu_threshold}")
        n_rows = len(R[0]["recovery"]["rows"])
        rows = []
        for i in range(n_rows):
            get = lambda k: [r["recovery"]["rows"][i][k] for r in R]
            r0 = R[0]["recovery"]["rows"][i]
            rows.append([r0["rule"], str(r0["n"]), stats(get("ref_acc")), stats(get("acc")), stats(get("n_wrong")),
                         stats(get("n_wrong_nonfixed")), stats(get("acc_within_Tq")), stats(get("extra_mean")),
                         stats(get("extra_max")), stats(get("frac_left_room")), stats(get("acc_left_room"))])
        out.append(table(["rule", "n", "unperturbed", "perturbed", "wrong", "wrong, non-fixed", "within T_q",
                          "extra steps", "max extra", "left room", "acc if left"], rows))
        rows = []
        for i in range(n_rows):
            get = lambda k: [r["recovery"]["rows"][i][k] for r in R]
            r0 = R[0]["recovery"]["rows"][i]
            rows.append([r0["rule"], str(r0["n"]), " | ".join(_fmt_q(q) for q in get("nu_in_room")),
                         " | ".join(_fmt_q(q) for q in get("nu_out_room")), stats(get("frac_in_above_tau")),
                         stats(get("frac_out_above_tau"))])
        out.append(table(["rule", "n", "nu in room (per seed)", "nu outside (per seed)", "in > tau", "out > tau"],
                         rows))
        out.append("")

    out.append("== pass / fail")
    keys = list(verdicts[seeds[0]])
    out.append(table(["criterion"] + [f"seed {s}" for s in seeds],
                     [[k] + ["pass" if verdicts[s][k] else "FAIL" for s in seeds] for k in keys]))
    return "\n".join(out)


def _run_seed(config: str, seed: int, checks, threads: int | None):
    if threads:
        torch.set_num_threads(threads)
    cfg, rp, prm, _, _ = load_m3_config(config)
    t0 = time.time()
    res = run_m3(cfg, rp, prm, seed, checks)
    return seed, res, evaluate(res, prm), time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--checks", nargs="*", choices=list(CHECKS), help="run only these checks")
    ap.add_argument("--workers", type=int, default=1, help="seeds run in parallel processes")
    ap.add_argument("--threads", type=int, default=None, help="torch threads per process")
    ap.add_argument("--tag", default=None, help="run directory tag (default: v11_<config stem>)")
    args = ap.parse_args()

    cfg, rp, prm, seeds, raw = load_m3_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"v11_{Path(args.config).stem}")
    counts = model_counts(build_model(cfg, seeds[0]))
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "checks": args.checks or list(CHECKS),
                                               "counts": counts, "workers": args.workers, "threads": args.threads})
    print(f"run directory: {run_dir}", flush=True)
    results, verdicts = {}, {}
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_seed, args.config, s, args.checks, args.threads) for s in seeds]
            for f in futs:
                s, res, ver, dt = f.result()
                results[s], verdicts[s] = res, ver
                print(f"seed {s}: {dt:.1f}s, {sum(ver.values())}/{len(ver)} criteria pass", flush=True)
    else:
        for s in seeds:
            _, results[s], verdicts[s], dt = _run_seed(args.config, s, args.checks, args.threads)
            print(f"seed {s}: {dt:.1f}s, {sum(verdicts[s].values())}/{len(verdicts[s])} criteria pass", flush=True)
    report = format_report(results, verdicts, cfg, rp, prm)
    print(report)
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "results.json").write_text(json.dumps({"seeds": seeds, "results": results, "verdicts": verdicts,
                                                      "counts": counts}, indent=1, default=jsonable))
    print(f"\nrun directory: {run_dir}")
    if not all(all(v.values()) for v in verdicts.values()):
        raise SystemExit("some M3 criteria failed")


if __name__ == "__main__":
    main()
