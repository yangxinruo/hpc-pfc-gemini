"""M2a checks without training: (a) the oracle through the mixed pipeline, (b) perfect imitation, (c) gradients of a
random GRU PFC (hpcpfc_lab.tasks.m2_check).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2_check --config configs/v11/m2_checks.json
    .venv/bin/python -m scripts.v11_m2_check --config configs/v11/m2_checks.json --seeds 0 --checks gradients

(a) is compared condition by condition with M1's run (config key m1_reference_run, under $HPC_PFC_RUNS), which used
the same episodes. Prints a report and the pass / fail of each criterion per seed, and writes
$HPC_PFC_RUNS/lab/<stamp>_v11_m2_check/ with run_meta.json, report.txt and results.json.
Figures: scripts/v11_plot_m2a.py.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.tasks.m1_check import DRIVERS, driver_name
from hpcpfc_lab.tasks.m2_check import CHECKS, TERMS, compare_with_m1, evaluate, load_m2_config, run_checks
from hpcpfc_lab.tasks.train import make_pfc


def per_seed(vals) -> str:
    """Per-seed values joined by '/' (the lowest condition is per seed, not a mean over seeds)."""
    return "/".join(f"{v:.4f}" for v in vals)


def format_report(results: dict, verdicts: dict, cmp: dict, cfg, sp, prm) -> str:
    seeds = list(results)
    R = [results[s] for s in seeds]
    out = [f"seeds: {seeds}  (floats mean+-sd over seeds; integers per seed)",
           f"model: N_h {cfg.n_h}, N_s {cfg.n_s}, write {cfg.write_rule}, {cfg.dtype}; PFC: GRU n_z {cfg.n_z}, "
           f"R_p / R_r rank {cfg.d_read}, d_r {cfg.d_r}, sigma {cfg.noise_sigma:g}, lambda_z {cfg.activity_cost:g}, "
           f"heads bound to E: {cfg.tie_item_heads}", ""]

    if "ceiling" in R[0]:
        out.append(f"== (a) the oracle through mixed batches ({prm.ceiling_groups_per_batch} conditions per batch, "
                   f"left-aligned, padded; {prm.ceiling_n} episodes per condition, M1's episodes)")
        out.append("batches per seed: " + stats([r["ceiling"]["n_batches"] for r in R])
                   + ", mean padding per episode: " + stats([r["ceiling"]["padding_frac"] for r in R]))
        rows = []
        for d in DRIVERS:
            name = driver_name(*d)
            get = lambda f: [f([x for x in r["ceiling"]["rows"] if x["driver"] == name]) for r in R]
            rows.append([name, per_seed(get(lambda rs: min(x["episode_acc"] for x in rs))),
                         per_seed(get(lambda rs: min(x["episode_acc_fixed"] for x in rs
                                                     if x["episode_acc_fixed"] is not None))),
                         stats(get(lambda rs: float(np.mean([x["episode_acc"] for x in rs])))),
                         stats(get(lambda rs: sum(x["n_wrong"] for x in rs))),
                         stats(get(lambda rs: sum(x["n_wrong_nonfixed"] for x in rs))),
                         stats(get(lambda rs: max(x["steps_max"] - x["oracle_steps"] for x in rs)))])
        out.append(table(["driver", "min acc", "min acc, non-fixed left out", "mean acc", "wrong", "wrong, non-fixed",
                          "max(steps - oracle_steps)"], rows))
        out.append("(min acc: lowest condition, per seed; 128 episodes per condition, so one wrong episode = 0.992)")
        if cmp:
            out.append("compared with M1, per condition (max |difference| over conditions):")
            out.append(table(["seed", "conditions", "missing", "episode acc", "mean steps", "max steps"],
                             [[str(s), str(c["n_compared"]), str(c["n_missing"]), f"{c['max_abs_diff_acc']:g}",
                               f"{c['max_abs_diff_steps_mean']:g}", f"{c['max_abs_diff_steps_max']:g}"]
                              for s, c in cmp.items()]))
        out.append("")

    if "imitation" in R[0]:
        out.append(f"== (b) perfect imitation (oracle labels as logits {prm.imitation_scale:g} * one-hot) on mixed batches "
                   f"of A1-A5, L {list(prm.imitation_lengths)}, every D")
        rows = []
        for s, r in zip(seeds, R):
            for x in r["imitation"]["rows"]:
                rows.append([str(s), str(x["batch"]), str(x["B"]), str(x["n_groups"]), f"{x['loss_cmd']:.2e}",
                             f"{x['loss_cue']:.2e}", f"{x['max_episode_cmd']:.2e}", f"{x['max_episode_cue']:.2e}",
                             f"{x['loss_answer']:.2e}", f"{x['max_answer_ce_correct']:.2e}",
                             f"{x['n_wrong']}/{x['n_wrong_nonfixed']}", f"{x['cmd_agree']:.4f}", f"{x['cue_agree']:.4f}"])
        out.append(table(["seed", "batch", "B", "groups", "cmd CE", "cue CE", "max ep cmd", "max ep cue", "answer CE",
                          "max ans CE (right ep)", "wrong/non-fixed", "cmd agree", "cue agree"], rows))
        out.append("")

    if "gradients" in R[0]:
        g0 = R[0]["gradients"]
        out.append(f"== (c) gradients of a random GRU PFC, one backward pass (B {g0['B']}, rules {g0['rules']}, "
                   f"A4 answer steps {g0['n_answer_steps_A4']}); gradient norm per parameter, by loss term "
                   "(weighted as in the total)")
        out.append("losses: " + ", ".join(f"{k} {stats([r['gradients']['losses'][k] for r in R])}"
                                         for k in ("total",) + TERMS))
        rows = []
        for i, x in enumerate(g0["rows"]):
            cells = [x["name"], "x".join(str(c) for c in x["shape"])]
            for t in ("total",) + TERMS:
                vals = [r["gradients"]["rows"][i][f"grad_{t}"] for r in R]
                cells.append("none" if any(v is None for v in vals) else f"{np.mean(vals):.2e}")
            cells.append(f"{np.mean([r['gradients']['rows'][i]['rms_grad_total'] for r in R]):.2e}")
            rows.append(cells)
        out.append(table(["parameter", "shape", "total"] + list(TERMS) + ["rms per entry"], rows))
        out.append("buffers with a gradient: " + str([r["gradients"]["buffers_with_grad"] for r in R]))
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
    ap.add_argument("--tag", default="v11_m2_check")
    args = ap.parse_args()

    cfg, sp, tp, prm, seeds, raw = load_m2_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag)
    model0 = build_model(cfg, seeds[0])
    counts = model_counts(model0, make_pfc(model0, seeds[0]))
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "checks": args.checks or list(CHECKS),
                                               "counts": counts})
    print(f"run directory: {run_dir}", flush=True)
    m1 = None
    if raw.get("m1_reference_run") and "ceiling" in (args.checks or CHECKS):
        path = runs_root() / raw["m1_reference_run"] / "results.json"
        m1 = json.loads(path.read_text())["results"] if path.exists() else None
        print(f"M1 reference: {path}" + ("" if m1 else " (not found, not compared)"), flush=True)
    results, verdicts, cmp = {}, {}, {}
    for s in seeds:
        t0 = time.time()
        results[s] = run_checks(cfg, sp, tp, prm, s, args.checks)
        if m1 is not None and str(s) in m1:
            cmp[s] = compare_with_m1(results[s]["ceiling"]["rows"], m1[str(s)]["ceiling"]["rows"])
        verdicts[s] = evaluate(results[s], prm, cmp.get(s))
        print(f"seed {s}: {time.time() - t0:.1f}s, {sum(verdicts[s].values())}/{len(verdicts[s])} criteria pass",
              flush=True)
    report = format_report(results, verdicts, cmp, cfg, sp, prm)
    print(report)
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "results.json").write_text(json.dumps({"seeds": seeds, "results": results, "verdicts": verdicts,
                                                      "m1_comparison": cmp, "counts": counts},
                                                     indent=1, default=jsonable))
    print(f"\nrun directory: {run_dir}")
    if not all(all(v.values()) for v in verdicts.values()):
        raise SystemExit("some M2a criteria failed")


if __name__ == "__main__":
    main()
