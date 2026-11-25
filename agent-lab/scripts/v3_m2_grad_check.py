"""v3-M2, part 1: checks of the gradient diagnostic itself, before it is used (hpcpfc_lab.tasks.route_grad).

Run from agent-lab/ (about 20 s per seed):
    .venv/bin/python -m scripts.v3_m2_grad_check --config configs/v3/m2_grad.json

On small batches of every probe rule and both walk variants:
    a  query_step equals step() bit for bit on the controller's own run (full memory)
    b  the same commands open loop on the compact memory give the same readouts (to rounding)
    c  every episode of the controller's own run is valid (its answers are the correct ones, in order), with both
       walk variants, and the scripted reader's argmax is the target at every event
    d  the forward pass does not depend on the backward gains
    e  a backward gain equal to the forward gain gives the exact gradient
    f  Delta is 0 at the executed choice
    g  d (exact) equals the central finite difference of the loss along the edge to each alternative

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_m2_grad_check/ with run_meta.json, report.txt and results.json; exits non-zero
if a check fails.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, table
from hpcpfc_lab.tasks import route_grad as rg
from hpcpfc_lab.tasks.route import RULES
from hpcpfc_lab.tasks.route_oracle import ALIGNS
from hpcpfc_lab.tasks.seq import make_rng

CHECK_KEY = 621


def run_seed(cfg, rp, cp, gp, ck: dict, seed: int) -> list[dict]:
    model = build_model(cfg, seed)
    small = dataclasses.replace(gp, batch=int(ck["batch"]))
    rows = []
    for rule in ck["rules"]:
        probe = rg.Probe(rule, int(ck["L"]))
        for align in gp.aligns:
            ctl = rg.controller_for(cp, small, align)
            key = (seed, CHECK_KEY, RULES.index(rule), ALIGNS.index(align))
            eq = rg.check_step_equality(model, rg.probe_batch(model, rp, small, probe, make_rng(*key)), ctl)
            base = rg.own_run(model, rg.probe_batch(model, rp, small, probe, make_rng(*key)), ctl, small)
            row = {"rule": rule, "align": align, "n": base.B, "Q": base.Q, **eq, "n_valid": int(base.valid.sum()),
                   "n_lost": int(base.n_lost.sum()),
                   "reader_right": float(base.n_reader_right.sum() / max(1, base.n_events.sum()))}
            rng = make_rng(*key, 1)
            for name in rg.TRAJECTORIES:
                res = rg.check_trajectory(model, base, rg.make_trajectory(base, name, rng), small,
                                          int(ck["n_fd_steps"]), float(ck["fd_eps"]), seed)
                row[name] = res
            rows.append(row)
    return rows


def verdicts(rows: list[dict], ck: dict) -> dict:
    trajs = [r[name] for r in rows for name in rg.TRAJECTORIES]
    fd_ok = all(t[f"fd_abs_err_{k}"] <= float(ck["fd_tol"]) * max(1.0, t[f"max_abs_d_{k}"]) for t in trajs
                for k in rg.KINDS)
    return {
        "a query_step equals step() bit for bit": all(r["bit_identical"] for r in rows),
        "b compact memory gives the same readouts": all(r["compact_max_abs_diff"] <= float(ck["compact_tol"])
                                                        for r in rows),
        "c every episode valid, reader right at every event": all(r["n_valid"] == r["n"] and r["reader_right"] == 1.0
                                                                  for r in rows),
        "d forward pass independent of the backward gains": all(t["forward_invariant"] for t in trajs),
        "e backward gain = forward gain gives the exact gradient": all(
            t["bwd_at_forward_gain_max_abs_diff"] <= 1e-12 for t in trajs),
        "f Delta = 0 at the executed choice": all(t[f"delta_at_executed_{k}"] <= float(ck["zero_tol"]) for t in trajs
                                                  for k in rg.KINDS),
        "g d equals the finite difference": fd_ok,
    }


def format_report(results: dict, verd: dict) -> str:
    seeds = list(results)
    out = [f"seeds: {seeds}", ""]
    for s in seeds:
        body = []
        for r in results[s]:
            worst = lambda f: max(r[name][f] for name in rg.TRAJECTORIES)
            body.append([r["rule"], r["align"], str(r["Q"]), "y" if r["bit_identical"] else "N",
                         f"{r['compact_max_abs_diff']:.1e}", f"{r['n_valid']}/{r['n']}", f"{r['reader_right']:.3f}",
                         "y" if all(r[name]["forward_invariant"] for name in rg.TRAJECTORIES) else "N",
                         f"{worst('bwd_at_forward_gain_max_abs_diff'):.1e}",
                         f"{max(worst('delta_at_executed_cmd'), worst('delta_at_executed_cue')):.1e}",
                         f"{worst('fd_abs_err_cmd'):.1e}", f"{worst('max_abs_d_cmd'):.2g}",
                         f"{worst('fd_abs_err_cue'):.1e}", f"{worst('max_abs_d_cue'):.2g}"])
        out.append(f"== seed {s} (worst over the three trajectories)")
        out.append(table(["rule", "align", "Q", "a bits", "b compact", "c valid", "reader", "d fwd", "e bwd=fwd",
                          "f Delta(cur)", "g fd err cmd", "max |d| cmd", "g fd err cue", "max |d| cue"], body))
        out.append("")
    out.append("== pass / fail")
    keys = list(verd[seeds[0]])
    out.append(table(["check"] + [f"seed {s}" for s in seeds],
                     [[k] + ["pass" if verd[s][k] else "FAIL" for s in seeds] for k in keys]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_m2_grad_check")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg, rp, cp, gp, seeds, raw = rg.load_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    ck = {k: v for k, v in raw["check"].items() if not k.startswith("_")}
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config})
    print(f"run directory: {run_dir}", flush=True)
    results, verd = {}, {}
    for s in seeds:
        t0 = time.time()
        results[s] = run_seed(cfg, rp, cp, gp, ck, s)
        verd[s] = verdicts(results[s], ck)
        print(f"seed {s}: {time.time() - t0:.1f}s, {sum(verd[s].values())}/{len(verd[s])} checks pass", flush=True)
    report = format_report(results, verd)
    print(report)
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "results.json").write_text(json.dumps({"seeds": seeds, "results": results, "verdicts": verd},
                                                     indent=1, default=jsonable))
    print(f"\nrun directory: {run_dir}")
    if not all(all(v.values()) for v in verd.values()):
        raise SystemExit("some checks of the gradient diagnostic failed")


if __name__ == "__main__":
    main()
