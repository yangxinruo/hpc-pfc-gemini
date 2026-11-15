"""v3-M2, part 1: the gradient diagnostic on the route tasks (hpcpfc_lab.tasks.route_grad). No training.

Run from agent-lab/ (a few minutes per seed; run scripts.v3_m2_grad_check first):
    .venv/bin/python -m scripts.v3_m2_grad_diag --config configs/v3/m2_grad.json
    .venv/bin/python -m scripts.v3_m2_grad_diag --config configs/v3/m2_grad.json --seeds 0 --rules A2 --lengths 4

For every probe (rule, L) and walk variant: the scripted controller's own run, then for each trajectory (own, one
wrong command, one wrong cue) the true change Delta of the answer loss for every alternative command and cue at every
step, and the change d predicted by one backward pass for every backward variant (exact, and backward-only soft
gains of the two CA1 queries). Prints the pooled comparison of d with Delta (floats mean+-sd over seeds) and the
pass / fail of each criterion per seed. A failed criterion is a result, not an error.

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_m2_grad/ with run_meta.json, log.txt, report.txt, results.json (the summary rows
of every probe, the pooled summaries, the criteria) and arrays_seed<k>.npz (Delta, d and the trajectories of every
probe; keys "<probe>/<align>/<name>"). Figures: scripts/v3_plot_m2.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.tasks import route_grad as rg

REF_M2D = "v1.2's M2d (trained PFC in the loop, closed): A4 start pick 0.26-0.28 (chance 0.23), cue 0.45-0.46 " \
          "(0.37); after a wrong command A2 / A3 pick 0.42 / 0.33; HPC exact, PFC linearized: 0.57-0.82"


def run_seed(cfg, rp, cp, gp, seed: int, run_dir, log) -> dict:
    model = build_model(cfg, seed)
    rows, gaps, infos, store = [], [], [], {}
    for probe in gp.probes:
        for align in gp.aligns:
            t0 = time.time()
            res = rg.run_probe(model, rp, cp, gp, probe, align, seed, log)
            rows += rg.summarize(res["arrays"], gp, res["info"])
            gaps += rg.by_gap(res["arrays"], gp, res["info"])
            infos.append({**res["info"], "seconds": time.time() - t0})
            for k, v in res["arrays"].items():
                store[f"{probe.name}/{align}/{k}"] = v
    np.savez_compressed(run_dir / f"arrays_seed{seed}.npz", **store)
    pooled = rg.pool(rows)
    return {"rows": rows, "gap_rows": gaps, "info": infos, "pooled": {"|".join(k): v for k, v in pooled.items()},
            "pooled_by_rule": {"|".join(k): v for k, v in rg.pool(rows, ("rule",) + rg.POOL_KEYS).items()},
            "criteria": rg.criteria(pooled, gp)}


def _cell(per_seed: list[dict], key: str, name: str) -> str:
    return stats([p[key][name] for p in per_seed if key in p and p[key].get(name) is not None])


def _block(title: str, per_seed: list[dict], keys: list[tuple], labels: list[list[str]], head: list[str],
           names=("matters", "pick", "chance", "sign", "d_zero", "fix", "label_near", "label_best", "ratio")) -> list:
    body = [lab + [_cell(per_seed, "|".join(k), n) for n in names] for k, lab in zip(keys, labels)]
    return [title, table(head + list(names), body), ""]


def format_report(results: dict, cfg, gp) -> str:
    seeds = list(results)
    P = [results[s]["pooled"] for s in seeds]
    PR = [results[s]["pooled_by_rule"] for s in seeds]
    rules = sorted({p.rule for p in gp.probes})
    out = [f"seeds: {seeds}  (floats mean+-sd over seeds)",
           f"model: periods {cfg.phasor_periods}, CA3 {cfg.ca3_code} N_h {cfg.ca3_cells}, slots beta_h "
           f"{cfg.slot_beta_h:g} tau_h {cfg.slot_tau_h:g}, beta_x {cfg.slot_beta_x:g} tau_x {cfg.slot_tau_x:g}",
           f"probes: {[p.name for p in gp.probes]}, {gp.batch} episodes each, delay {gp.delay}, region {gp.region}, "
           f"items {gp.items}; walk variants {list(gp.aligns)}",
           f"loss: scripted reader (beta_y {gp.reader_beta:g}) at the controller's answer events, summed (nats); an "
           f"alternative counts when |Delta| > {gp.tau:g}; |d| < {gp.d_floor:g} is taken as 0",
           "matters: rows (episode, step) on which some alternative changes the loss, of the candidate rows. pick: d's "
           "recommendation is within tau of the best option (chance: a uniformly drawn option). sign: alternatives "
           "whose d has the sign of Delta (d = 0 is wrong). d_zero: alternatives with d = 0. fix (wrong trajectories, "
           "at the replaced step): d recommends the controller's choice again. label_near: the controller's choice is "
           "within tau of the best option there. label_best (own): no alternative beats the executed choice. ratio: "
           "median d / Delta",
           f"reference: {REF_M2D}", ""]

    out.append("== the controller's own run per (rule, walk variant), pooled over L: valid episodes, jumps and events "
               "per episode, events at which the reader's argmax is the target, the own run's loss (nats per episode)")
    body = []
    for rule in rules:
        for align in gp.aligns:
            sel = [[i for i in results[s]["info"] if i["rule"] == rule and i["align"] == align] for s in seeds]
            get = lambda f, how=np.mean: stats([float(how([i[f] for i in x])) for x in sel])
            body.append([rule, align, stats([int(sum(i["n_valid"] for i in x)) for x in sel]),
                         stats([int(sum(i["n"] for i in x)) for x in sel]), get("jumps_mean"), get("events_mean"),
                         get("reader_right", min), get("own_loss_mean"), stats([int(sum(i["n_lost"] for i in x))
                                                                               for x in sel])])
    out.append(table(["rule", "align", "valid", "episodes", "jumps", "events", "reader right (min)", "own loss",
                      "lost walks"], body))
    out.append("")

    keys, labels = [], []
    for align in gp.aligns:
        for traj, kind, sk in (("own", "cmd", "walk"), ("own", "cmd", "jump"), ("wrong_cmd", "cmd", "walk"),
                               ("wrong_cmd", "cmd", "jump"), ("own", "cue", "jump"), ("wrong_cue", "cue", "jump")):
            keys.append((align, traj, kind, sk, "exact"))
            labels.append([align, traj, kind, sk])
    out += _block("== exact gradient, pooled over rules and L", P, keys, labels, ["align", "trajectory", "kind", "steps"])

    keys, labels = [], []
    for align in gp.aligns:
        for rule in rules:
            for traj, sk in (("own", "walk"), ("own", "jump"), ("wrong_cmd", "walk"), ("wrong_cmd", "jump")):
                keys.append((rule, align, traj, "cmd", sk, "exact"))
                labels.append([align, rule, traj, sk])
    out += _block("== commands, exact gradient, per rule (pooled over L)", PR, keys, labels,
                  ["align", "rule", "trajectory", "steps"])

    variants = [rg.variant_key(v) for v in gp.variants]
    keys, labels = [], []
    for align in gp.aligns:
        for traj in ("own", "wrong_cue"):
            for v in variants:
                keys.append((align, traj, "cue", "jump", v))
                labels.append([align, traj, v])
    out += _block("== cues on jump steps, by backward variant (bx: gain of the query by content in the backward pass, "
                  "forward 50; bh: of the query by position, forward 16)", P, keys, labels,
                  ["align", "trajectory", "backward"], names=("matters", "pick", "chance", "sign", "d_zero", "fix",
                                                               "ratio"))
    keys, labels = [], []
    for align, sk in (("none", "walk"), ("jump", "jump")):
        if align not in gp.aligns:
            continue
        for traj in ("own", "wrong_cmd"):
            for v in variants:
                keys.append((align, traj, "cmd", sk, v))
                labels.append([align, sk, traj, v])
    out += _block("== commands, by backward variant", P, keys, labels, ["align", "steps", "trajectory", "backward"],
                  names=("pick", "chance", "sign", "d_zero", "fix", "ratio"))

    out.append("== commands on walking steps of the own run, exact gradient, by the steps to the next answer event "
               "(pooled over rules and L)")
    G = [rg.pool(results[s]["gap_rows"], ("align", "gap")) for s in seeds]
    body = []
    for align in gp.aligns:
        for gap in sorted({k[1] for g in G for k in g if k[0] == align}):
            get = lambda n: stats([g[(align, gap)][n] for g in G if (align, gap) in g and g[(align, gap)][n] is not None])
            body.append([align, str(gap), get("n_candidates"), get("matters"), get("pick"), get("chance"), get("sign"),
                         get("ratio")])
    out.append(table(["align", "steps to event", "candidates", "matters", "pick", "chance", "sign", "ratio"], body))
    out.append("")

    out.append("== criteria (M2d's line on the exact gradient; a FAIL is a result, not an error)")
    names = list(results[seeds[0]]["criteria"])
    out.append(table(["criterion"] + [f"seed {s}" for s in seeds],
                     [[n] + ["pass" if results[s]["criteria"][n] else "FAIL" for s in seeds] for n in names]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--rules", nargs="*", help="only the probes of these rules")
    ap.add_argument("--lengths", type=int, nargs="*", help="only the probes of these L")
    ap.add_argument("--batch", type=int, default=None, help="override v3_m2_grad.batch")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_m2_grad")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg, rp, cp, gp, seeds, raw = rg.load_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    probes = tuple(p for p in gp.probes if (not args.rules or p.rule in args.rules)
                   and (not args.lengths or p.L in args.lengths))
    gp = dataclasses.replace(gp, probes=probes, **({"batch": args.batch} if args.batch else {}))
    run_dir = new_run_dir(args.tag)
    counts = model_counts(build_model(cfg, seeds[0]))
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "probes": [p.name for p in gp.probes],
                                               "batch": gp.batch, "counts": counts,
                                               "variants": [rg.variant_key(v) for v in gp.variants]})
    log_file = (run_dir / "log.txt").open("a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    results = {}
    for s in seeds:
        t0 = time.time()
        log(f"seed {s}")
        results[s] = run_seed(cfg, rp, cp, gp, s, run_dir, log)
        n_pass = sum(results[s]["criteria"].values())
        log(f"seed {s}: {time.time() - t0:.0f}s, {n_pass}/{len(results[s]['criteria'])} criteria pass")
        (run_dir / "results.json").write_text(json.dumps({"seeds": list(results), "results": results,
                                                          "counts": counts}, indent=1, default=jsonable))
    report = format_report(results, cfg, gp)
    log(report)
    (run_dir / "report.txt").write_text(report + "\n")
    log(f"\nrun directory: {run_dir}")


if __name__ == "__main__":
    main()
