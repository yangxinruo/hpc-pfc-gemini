"""Train one PFC RNN on T1 variant 2 (hpcpfc_lab.t1_seek) and evaluate it on the test environments.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_seek_train --config configs/t1_seek/ring1d.json --seed 0 --set pfc.readback_rank=8
    .venv/bin/python -m scripts.t1_seek_train --config configs/t1_seek/ring1d.json --seed 0 \\
        --set pfc.readback_rank=8 --set pfc.content_rank=0                  # no content channel
    .venv/bin/python -m scripts.t1_seek_train --resume <run dir>             # continue from checkpoint.pt

Writes $HPC_PFC_RUNS/lab/<stamp>_t1_seek_<config stem>_<readback>_<content>_s<seed>/ (or --run-dir) with
run_meta.json, config.json, train_log.jsonl, checkpoint.pt, model.pt, summary.json, outputs.npz, report.txt.
Long runs: start with nohup, the log goes to stdout. Figures: scripts/plot_t1_seek.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, table
from hpcpfc_lab.t1_rnn import build_world
from hpcpfc_lab.t1_seek import (SEEK_OUTCOMES, evaluate, load_t1_seek_config, seek_config_dict, seek_config_from_raw,
                                train)


def _f(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def format_report(summary: dict, conf, seed: int, n_params: dict, train_time: float) -> str:
    variant = "2A (goal in the cell)" if conf.pfc.content_source == "state" else "2B (goal only in the content channel)"
    out = [f"seed {seed}; room size {conf.t1.env_size} (dim {conf.hpc.dim}); vocabulary K = {conf.task.n_items}; "
           f"k = {conf.test_k[0]}..{conf.test_k[-1]}, horizon {conf.horizon}; variant {variant}",
           f"PFC: {conf.pfc.cell}, H = {conf.pfc.hidden}, readback {conf.pfc.readback_name}, content "
           f"{conf.pfc.content_name}; trainable parameters {n_params}; {conf.train.n_steps} steps, {train_time:.0f} s",
           f"test: {summary['n_present']} present-goal + {summary['n_absent']} absent-goal trials in "
           f"{conf.split.n_test_envs} new placements", ""]
    out.append("== by condition: accuracy (present: stopped at the target after k moves; absent: never stopped) "
               "and present-goal outcomes")
    rows = []
    for c in summary["conditions"]:
        o, p, a = c["overall"], c["present"], c["absent"]
        rows.append([c["name"], _f(o["acc"]), _f(p["acc"]), _f(a["acc"] if a else None), _f(o["seq_ok"])]
                    + [_f(p[x]) for x in SEEK_OUTCOMES[1:]] + [_f(p["frac_resumed"])])
    out.append(table(["condition", "acc", "present", "absent", "all actions right", "target wrong count",
                      "false in env", "false out env", "not found", "moved after stop"], rows))
    out.append("")
    cond = {c["name"]: c for c in summary["conditions"]}
    out.append("== by k, present goals (closed loop unless noted); count err = moves before the first stay - k")
    rows = []
    for i, r in enumerate(cond["closed"]["by_k"]):
        h = {int(k): v for k, v in r["count_err_hist"].items()}
        n_stop = sum(h.values())
        rows.append([str(r["k"]), _f(cond["teacher"]["by_k"][i]["seq_ok"]), _f(r["acc"]), _f(r["false_in_env"]),
                     _f(r["not_found"]), _f(sum(v for k, v in h.items() if k < 0) / n_stop if n_stop else None),
                     _f(sum(v for k, v in h.items() if k > 0) / n_stop if n_stop else None),
                     _f(cond["cut_readback"]["by_k"][i]["acc"]), _f(cond["cut_content"]["by_k"][i]["acc"]),
                     _f(cond["cut_velocity"]["by_k"][i]["not_found"])])
    out.append(table(["k", "teacher all right", "acc", "false in env", "not found", "stop early", "stop late",
                      "cut readback", "cut content", "cut velocity: not found"], rows))
    out.append("")
    noisy = [c for c in summary["conditions"] if c["q"] is not None]
    if noisy:
        out.append("== velocity noise on moving steps (closed loop): accuracy vs P(first reaching the target at "
                   "step k) (hand-set prediction, full readback)")
        rows = [[str(r["k"])] + sum([[_f(c["by_k"][i]["acc"]), _f(c["by_k"][i]["pred_right"])] for c in noisy], [])
                for i, r in enumerate(noisy[0]["by_k"])]
        out.append(table(["k"] + sum([[f"{c['name']} acc", "pred"] for c in noisy], []), rows))
        out.append("")
    e = summary["teacher_e_mse"]
    out.append(f"teacher-forced ||e||^2 / Ns (min/median/max): at the target {e['target']}, before it {e['before_target']}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's first seed")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override a config value (JSON), e.g. pfc.readback_rank=8")
    ap.add_argument("--run-dir", default=None, help="write here instead of a new $HPC_PFC_RUNS/lab/ directory")
    ap.add_argument("--resume", default=None, help="continue the run in this directory from its checkpoint")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    if args.resume:
        run_dir = Path(args.resume)
        saved = json.loads((run_dir / "config.json").read_text())
        raw, seed = saved["raw"], saved["seed"]
        conf = seek_config_from_raw(raw, str(run_dir / "config.json"))
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        meta_dir = run_dir / f"resume_{stamp}"
        meta_dir.mkdir()
        write_run_meta(meta_dir, config=saved, seed=seed)
    else:
        if not args.config:
            ap.error("--config is required unless --resume is given")
        conf, raw = load_t1_seek_config(args.config, args.set)
        seed = conf.seeds[0] if args.seed is None else args.seed
        if args.run_dir:
            run_dir = Path(args.run_dir).expanduser()
            run_dir.mkdir(parents=True, exist_ok=False)
        else:
            run_dir = new_run_dir(args.tag or f"t1_seek_{Path(args.config).stem}_{conf.pfc.readback_name}_"
                                              f"{conf.pfc.content_name}_s{seed}")
        saved = {"raw": raw, "seed": seed, "config_path": args.config, "overrides": args.set,
                 "resolved": seek_config_dict(conf)}
        (run_dir / "config.json").write_text(json.dumps(saved, indent=1))
        write_run_meta(run_dir, config=saved, seed=seed)
    print(f"run directory: {run_dir}", flush=True)

    t0 = time.time()
    world = build_world(conf, seed)
    print(f"world built in {time.time() - t0:.1f} s", flush=True)
    t0 = time.time()
    model = train(world, run_dir, log=lambda s: print(s, flush=True))
    train_time = time.time() - t0
    torch.save(model.state_dict(), run_dir / "model.pt")
    model.eval()
    t0 = time.time()
    summary, arrays = evaluate(model, world)
    print(f"evaluated in {time.time() - t0:.1f} s", flush=True)
    summary.update(seed=seed, readback=conf.pfc.readback_name, content=conf.pfc.content_name,
                   content_source=conf.pfc.content_source, n_params=model.n_params(), train_time=train_time,
                   config=seek_config_dict(conf))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=jsonable))
    np.savez_compressed(run_dir / "outputs.npz", **arrays)
    report = format_report(summary, conf, seed, model.n_params(), train_time)
    (run_dir / "report.txt").write_text(report + "\n")
    print("\n" + report)
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
