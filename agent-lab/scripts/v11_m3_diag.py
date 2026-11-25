"""Why PFC does not learn B1, B3, B4 in M3 training (hpcpfc_lab/tasks/m3_diag.py): no training.

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m3_diag --config configs/v11/m3_diag.json
    .venv/bin/python -m scripts.v11_m3_diag --config configs/v11/m3_diag.json --per-condition 8 --probe-steps 200 \
        --decode-steps 200 --tag v11_m3_diag_smoke                                          # smoke run

Reads the training run's run_meta.json (model, rooms, seed) and checkpoints; writes $HPC_PFC_RUNS/lab/<stamp>_<tag>/
with run_meta.json, log.txt, report.txt and results.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.exit1_decode import mec_phase_features
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.m3_diag import (DIAG_KEY, DiagParams, collect_episodes, exit1_check, format_rule,
                                      probe_rule)
from hpcpfc_lab.tasks.m3_train import load_m3_train_config, make_pfc_ab
from hpcpfc_lab.tasks.seq import make_rng


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="training run directory (default: $HPC_PFC_RUNS / source_run)")
    ap.add_argument("--checkpoints", nargs="+", default=None, help="override diag.checkpoints (file names)")
    ap.add_argument("--per-condition", type=int, default=None)
    ap.add_argument("--probe-steps", type=int, default=None)
    ap.add_argument("--decode-steps", type=int, default=None, help="override decode.steps of the exit1 check")
    ap.add_argument("--skip-exit1", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v11_m3_diag")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    raw = json.loads(Path(args.config).read_text())
    d = dict(raw["diag"])
    if args.checkpoints is not None:
        d["checkpoints"] = args.checkpoints
    if args.per_condition is not None:
        d["per_condition"] = args.per_condition
    if args.probe_steps is not None:
        d["probe_steps"] = args.probe_steps
    if args.decode_steps is not None:
        d["decode"] = {**d.get("decode", {}), "steps": args.decode_steps}
    raw["diag"] = d
    dp = DiagParams.from_dict(d)
    src = Path(args.run) if args.run else runs_root() / raw["source_run"]
    meta = json.loads((src / "run_meta.json").read_text())
    c = load_m3_train_config(meta["config"])
    train_seed = int(meta["seed"])

    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, int(raw["seed"]), extra={"config_path": args.config, "source_run": str(src),
                                                          "threads": args.threads})
    log_file = open(run_dir / "log.txt", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    log(f"source: {src} (training seed {train_seed}, HPC model seed {meta['config']['init']['model_seed']})")
    model = build_model(c.model, int(meta["config"]["init"]["model_seed"]))
    pfc = make_pfc_ab(model, c.rooms, train_seed)
    n_vocab = model.cortex.n_vocab
    phase = mec_phase_features(model.mec.grid)
    alt = {"mec_phase": phase / np.sqrt((phase ** 2).mean())}
    results, report = {"checkpoints": {}}, []
    for ci, name in enumerate(dp.checkpoints):
        t0 = time.perf_counter()
        ck = load_params(src / "checkpoints" / name, model, pfc)
        log(f"== {name} (step {ck['step']})")
        res = {"step": int(ck["step"])}
        if not args.skip_exit1:
            res["exit1"] = exit1_check(model, dp, int(raw["seed"]), log)
        t1 = time.perf_counter()
        eps = collect_episodes(model, pfc, c.rooms, dp, make_rng(int(raw["seed"]), DIAG_KEY, ci, 0),
                               int(raw["seed"]) * 1000 + ci, c.seq.k_scale)
        t2 = time.perf_counter()
        log(f"   episodes: {sum(len(e['ok']) for e in eps.values())} in {t2 - t1:.0f} s (exit1 {t1 - t0:.0f} s)")
        res["rules"] = {}
        for ri, rule in enumerate(dp.rules):
            res["rules"][rule] = probe_rule(eps[rule], rule, dp, c.rooms.disp_max, n_vocab,
                                            make_rng(int(raw["seed"]), DIAG_KEY, ci, 1 + ri), int(raw["seed"]), alt)
            lines = format_rule(rule, res["rules"][rule])
            for line in lines:
                log("   " + line)
            report += [f"{name} (step {ck['step']})  " + lines[0], *lines[1:]]
        res["by_condition"] = {rule: {f"n{n}|K{K}|D{D}": float(e["ok"][(e["n"] == n) & (e["K"] == K) & (e["D"] == D)]
                                                             .mean())
                                      for n in dp.sides for K in dp.n_objects for D in dp.walks}
                               for rule, e in eps.items()}
        log(f"   probes {time.perf_counter() - t2:.0f} s")
        results["checkpoints"][name] = res
    (run_dir / "results.json").write_text(json.dumps(results, default=jsonable))
    if not args.skip_exit1:
        for name, res in results["checkpoints"].items():
            for row in res["exit1"]:
                report.append(f"{name} exit1 {row['target']:15s} train {row['acc_train']:.3f} test {row['acc_test']:.3f}"
                              + (f" derived {row['acc_derived_train']:.3f} / {row['acc_derived_test']:.3f}"
                                 if "acc_derived_train" in row else ""))
    (run_dir / "report.txt").write_text("\n".join(report) + "\n")
    log("done")
    log_file.close()


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
