"""v3-M1 checks without training: the route tasks of task spec v2.0 with their scripted controllers through the
complete step(), HPC alone, PFC alone, recovery (hpcpfc_lab.tasks.v3_m1_check).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m1_check --config configs/v3/m1.json
    .venv/bin/python -m scripts.v3_m1_check --config configs/v3/m1.json --seeds 0 --checks ceiling recovery

Prints a report (floats mean+-sd over seeds) and the pass / fail of each criterion per seed, and writes
$HPC_PFC_RUNS/lab/<stamp>_v3_<config stem>/ with run_meta.json, report.txt and results.json (which also holds one
recorded episode per rule). Figures: scripts/v3_plot_m1.py.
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
from hpcpfc_lab.tasks.route import REPLAY_RULES, RULES
from hpcpfc_lab.tasks.route_oracle import HPC_ALONE_VARIANTS
from hpcpfc_lab.tasks.v3_m1_check import CHECKS, RECOVERY_RULES, evaluate, load_v3_m1_config, run_v3_m1


def pool(rows: list[dict], keys: tuple, value: str, how=np.mean) -> dict:
    """`how` of `value` over the rows of one seed grouped by `keys` (rows without the value are skipped)."""
    acc = defaultdict(list)
    for r in rows:
        if r.get(value) is not None:
            acc[tuple(r[k] for k in keys)].append(r[value])
    return {k: float(how(v)) for k, v in acc.items()}


def _cells(per_seed: list[dict], key) -> str:
    return stats([p[key] for p in per_seed if key in p])


def format_report(results: dict, verdicts: dict, cfg, rp, cp, prm) -> str:
    seeds = list(results)
    R = [results[s] for s in seeds]
    out = [f"seeds: {seeds}  (floats mean+-sd over seeds; integers per seed)",
           f"model: periods {cfg.phasor_periods}, CA3 {cfg.ca3_code} N_h {cfg.ca3_cells}, slots N_a {cfg.n_a} "
           f"(beta_h {cfg.slot_beta_h:g}, tau_h {cfg.slot_tau_h:g}), heading {cfg.heading}, N_s {cfg.n_s}, "
           f"V {cfg.n_items}+3, {cfg.dtype}",
           f"tasks: sites {rp.site_origin} + {rp.site_gap} i (i < {rp.n_sites}); regions (site columns) {rp.regions}; "
           f"L {list(rp.lengths)}; D {list(rp.delays)} (B0: carried over {list(rp.b0_segments)} sites); objects "
           f"{rp.item_sets}, resampled per episode: {list(rp.resample_sets)}; query = controller's worst case + "
           f"{rp.query_slack}",
           f"controller: BLANK where a_0 > {cp.blank_threshold:g}; route ends where |heading| < {cp.heading_min:g}; "
           f"lost after {cp.lost_after} blank steps; {prm.n_per_condition} episodes per condition", ""]

    if "routes" in R[0]:
        out.append(f"== routes ({prm.n_route_stats} per (L, region), no model): fraction of segments along x, of "
                   "turning landmarks, of routes that come back next to themselves; B0: the stop site holds a "
                   "landmark (per carried segments); B2: questions whose answer is not X's route neighbour when drawn "
                   "uniformly, routes that have such a question, sites walked")
        keys = [(r["L"], r["region"]) for r in R[0]["routes"]["rows"]]
        rows = []
        for i, (L, region) in enumerate(keys):
            get = lambda k: [r["routes"]["rows"][i][k] for r in R]
            occ = " / ".join(stats([r["routes"]["rows"][i]["b0_occupied"][str(s)] for r in R]) for s in rp.b0_segments)
            rows.append([str(L), region, stats(get("x_segment_frac")), stats(get("turn_frac")),
                         stats(get("near_not_adjacent_frac")), occ, stats(get("b2_far_frac_uniform")),
                         stats(get("b2_routes_with_far")), stats(get("b2_sites_mean")), stats(get("b2_sites_max"))])
        out.append(table(["L", "region", "x segments", "turns", "near, not adjacent", "B0 occupied", "B2 far (uniform)",
                          "B2 routes with far", "B2 sites", "max"], rows))
        out.append("")

    if "ceiling" in R[0]:
        out.append("== ceiling: the scripted controller in PFC's place; episode accuracy per (rule, L) pooled over "
                   "delays, regions and item sets; lowest condition; wrong episodes; steps after t_act until the "
                   "last answer against the worst case that sets the query length; steps per landmark hop")
        C = [r["ceiling"]["rows"] for r in R]
        mean = [pool(c, ("rule", "L"), "episode_acc") for c in C]
        low = [pool(c, ("rule", "L"), "episode_acc", min) for c in C]
        wrong = [{k: int(v) for k, v in pool(c, ("rule", "L"), "n_wrong", sum).items()} for c in C]
        smean = [pool(c, ("rule", "L"), "steps_mean") for c in C]
        smax = [{k: int(v) for k, v in pool(c, ("rule", "L"), "steps_max", max).items()} for c in C]
        worst = [{k: int(v) for k, v in pool(c, ("rule", "L"), "oracle_steps", max).items()} for c in C]
        hop = [pool(c, ("rule", "L"), "hop_mean") for c in C]
        hmax = [{k: int(v) for k, v in pool(c, ("rule", "L"), "hop_max", max).items()} for c in C]
        n_ep = [{k: int(v) for k, v in pool(c, ("rule", "L"), "n", sum).items()} for c in C]
        rows = [[rule, str(L), _cells(n_ep, (rule, L)), _cells(mean, (rule, L)), _cells(low, (rule, L)),
                 _cells(wrong, (rule, L)), _cells(smean, (rule, L)), _cells(smax, (rule, L)), _cells(worst, (rule, L)),
                 _cells(hop, (rule, L)), _cells(hmax, (rule, L))] for rule in RULES for L in rp.lengths]
        out.append(table(["rule", "L", "episodes", "episode acc", "min", "wrong", "steps", "max", "worst case",
                          "hop steps", "max"], rows))
        for name, key in (("region", ("region",)), ("item set", ("items",)), ("delay (not B0)", ("delay",))):
            sel = [[x for x in c if not (name.startswith("delay") and x["rule"] == "B0")] for c in C]
            per = [pool(c, key, "episode_acc") for c in sel]
            out.append(f"by {name}: " + ", ".join(f"{k[0]}: {stats([p[k] for p in per])}" for k in per[0]))
        b2 = [pool([x for x in c if x["rule"] == "B2"], ("L",), "far_frac") for c in C]
        b0 = [pool([x for x in c if x["rule"] == "B0"], ("L",), "occupied_frac") for c in C]
        out.append("B2, answer not X's route neighbour (per L): " + ", ".join(
            f"{L}: {_cells(b2, (L,))}" for L in rp.lengths))
        out.append("B0, stop site holds a landmark (per L): " + ", ".join(
            f"{L}: {_cells(b0, (L,))}" for L in rp.lengths))
        flags = ("n_off", "n_lost", "n_stuck", "unfinished")
        out.append("over all conditions: " + ", ".join(
            f"{f} {stats([int(sum(x[f] for x in c)) for c in C])}" for f in flags) + "; study checks failed "
            + stats([int(sum(not (x["headings_ok"] and x["end_has_no_departure"] and x["n_cells_ok"]) for x in c))
                     for c in C]))
        out.append("")

    if "hpc_alone" in R[0] or "pfc_alone" in R[0]:
        out.append("== controls: episode accuracy per (rule, L), pooled over the control conditions "
                   f"(D {list(prm.control_delays)}, B0 segments {list(prm.control_segments)}, items "
                   f"{list(prm.control_items)}, both regions). HPC alone: fixed drivers that ignore the rule "
                   "('here': no command; 'begin_plus_x': cue BEGIN + jump, then +x). PFC alone: the scripted "
                   "controller on the lesioned model (it keeps nothing of the study itself)")
        cols, head = [], ["rule", "L"]
        if "ceiling" in R[0]:
            cols.append([pool(r["ceiling"]["rows"], ("rule", "L"), "episode_acc") for r in R])
            head.append("scripted")
        if "hpc_alone" in R[0]:
            for v in HPC_ALONE_VARIANTS:
                cols.append([pool([x for x in r["hpc_alone"]["rows"] if x["variant"] == v], ("rule", "L"),
                                  "episode_acc") for r in R])
                head.append(f"HPC alone ({v})")
        if "pfc_alone" in R[0]:
            cols.append([pool(r["pfc_alone"]["rows"], ("rule", "L"), "episode_acc") for r in R])
            head.append("PFC alone (scripted, lesion)")
        out.append(table(head, [[rule, str(L)] + [_cells(c, (rule, L)) for c in cols]
                                for rule in RULES for L in rp.lengths]))
        if "hpc_alone" in R[0]:
            for rule in REPLAY_RULES:
                per = [pool([x for x in r["hpc_alone"]["rows"] if x["variant"] == "begin_plus_x" and x["rule"] == rule],
                            ("L",), "prefix_read_mean") for r in R]
                out.append(f"HPC alone (begin_plus_x) on {rule}: leading landmarks of the answer read in order "
                           "(of L + 2), per L: " + ", ".join(f"{L}: {_cells(per, (L,))}" for L in rp.lengths))
        if "pfc_alone" in R[0]:
            out.append("PFC alone: conditions in which the pointer moved in the query: "
                       + stats([int(sum(x["moved"] for x in r["pfc_alone"]["rows"])) for r in R]))
        out.append("")

    if "recovery" in R[0]:
        out.append("== recovery: one random wrong command (a move, or a jump to a random landmark of the route) "
                   f"before the last answer; delay 0, training region and items, {prm.recovery_extra} extra query "
                   "steps. strict: the spec's scoring; lenient: repeated reports of a jump back dropped (equal for "
                   "the single-answer rules)")
        keys = [(r["rule"], r["L"]) for r in R[0]["recovery"]["rows"]]
        rows = []
        for i, (rule, L) in enumerate(keys):
            get = lambda k: [r["recovery"]["rows"][i][k] for r in R]
            rows.append([rule, str(L), stats(get("ref_acc")), stats(get("strict_acc")), stats(get("lenient_acc")),
                         stats(get("n_wrong")), stats(get("unfinished")), stats(get("within_T_q")),
                         stats(get("extra_mean")), stats(get("extra_max")), stats(get("acc_wrong_jump")),
                         stats(get("acc_wrong_move")), stats(get("n_lost"))])
        out.append(table(["rule", "L", "unperturbed", "strict", "lenient", "wrong", "unfinished", "within T_q",
                          "extra steps", "max", "acc (wrong jump)", "acc (wrong move)", "lost walks"], rows))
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
    ap.add_argument("--tag", default=None, help="run directory tag (default: v3_<config stem>)")
    args = ap.parse_args()

    cfg, rp, cp, prm, seeds, raw = load_v3_m1_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"v3_{Path(args.config).stem}")
    counts = model_counts(build_model(cfg, seeds[0]))
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "checks": args.checks or list(CHECKS),
                                               "counts": counts, "rules": list(RULES),
                                               "recovery_rules": list(RECOVERY_RULES)})
    print(f"run directory: {run_dir}", flush=True)
    results, verdicts = {}, {}
    for s in seeds:
        t0 = time.time()
        results[s] = run_v3_m1(cfg, rp, cp, prm, s, args.checks)
        verdicts[s] = evaluate(results[s], prm)
        print(f"seed {s}: {time.time() - t0:.1f}s, {sum(verdicts[s].values())}/{len(verdicts[s])} criteria pass",
              flush=True)
    report = format_report(results, verdicts, cfg, rp, cp, prm)
    print(report)
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "results.json").write_text(json.dumps({"seeds": seeds, "results": results, "verdicts": verdicts,
                                                      "counts": counts}, indent=1, default=jsonable))
    print(f"\nrun directory: {run_dir}")
    if not all(all(v.values()) for v in verdicts.values()):
        raise SystemExit("some v3-M1 criteria failed")


if __name__ == "__main__":
    main()
