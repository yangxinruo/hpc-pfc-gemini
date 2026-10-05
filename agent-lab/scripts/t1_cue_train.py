"""Train one PFC RNN on T1 variant 1 (hpcpfc_lab.t1_cue) and evaluate it on the test environments.

Run from agent-lab/:
    .venv/bin/python -m scripts.t1_cue_train --config configs/t1_cue/ring1d.json --seed 0 --set pfc.readback_rank=8
    .venv/bin/python -m scripts.t1_cue_train --config configs/t1_cue/ring1d.json --seed 0 \\
        --set pfc.readback_rank=4 --set pfc.content_rank=64                  # content channel of rank 64
    .venv/bin/python -m scripts.t1_cue_train --resume <run dir>             # continue from checkpoint.pt

Writes $HPC_PFC_RUNS/lab/<stamp>_t1_cue_<config stem>_<readback>_<content>_s<seed>/ (or --run-dir) with
run_meta.json, config.json, train_log.jsonl, checkpoint.pt, model.pt, summary.json, outputs.npz, report.txt.
Long runs: start with nohup, the log goes to stdout. Figures: scripts/plot_t1_cue.py.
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
from hpcpfc_lab.t1_cue import cue_config_dict, cue_config_from_raw, evaluate, load_t1_cue_config, train
from hpcpfc_lab.t1_rnn import build_world


def _f(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def format_report(summary: dict, conf, seed: int, n_params: dict, train_time: float) -> str:
    src = "X's one-hot (the cell never sees X)" if conf.pfc.content_source == "goal" else "the RNN state (X in the cell)"
    out = [f"seed {seed}; room size {conf.t1.env_size} (dim {conf.hpc.dim}); vocabulary K = {conf.task.n_items}; "
           f"k = {conf.test_k[0]}..{conf.test_k[-1]}, horizon {conf.horizon}; content read from {src}",
           f"PFC: {conf.pfc.cell}, H = {conf.pfc.hidden}, readback {conf.pfc.readback_name}, content "
           f"{conf.pfc.content_name}; trainable parameters {n_params}; {conf.train.n_steps} steps, {train_time:.0f} s",
           f"test: {summary['n_test']} queries in {conf.split.n_test_envs} new placements; chance {summary['chance']:.4f}; "
           f"teacher-forced ||s~ - X||^2 / Ns at the jump {_f(summary['content_err_at_jump'])}", ""]
    out.append("== by condition (answer right = the item at A + k d)")
    keys = ["acc", "recall_ok", "addr_ok", "acc_given_recall_ok", "right_despite_wrong_recall", "seq_ok",
            "answer_is_final_item", "answer_is_goal", "answer_is_p_kd_item", "auc_jump_e_detects_wrong_recall"]
    rows = [[c["name"]] + [_f(c["overall"][k]) for k in keys] for c in summary["conditions"]]
    out.append(table(["condition", "answer right", "recall ok", "final address ok", "right | recall ok",
                      "right, recall wrong", "all actions right", "answer = final item", "answer = X",
                      "answer = item at P+kd", "AUC jump e"], rows))
    out.append("")
    cond = {c["name"]: c for c in summary["conditions"]}
    out.append("== by k (closed loop unless noted); count err = moves in d after the jump - k")
    rows = []
    for i, r in enumerate(cond["closed"]["by_k"]):
        h = {int(k): v for k, v in r["count_err_hist"].items()}
        n_c = sum(h.values())
        rows.append([str(r["k"]), _f(cond["teacher"]["by_k"][i]["acc"]), _f(r["acc"]), _f(r["recall_ok"]),
                     _f(r["addr_ok"]), _f(sum(v for k, v in h.items() if k < 0) / n_c if n_c else None),
                     _f(sum(v for k, v in h.items() if k > 0) / n_c if n_c else None),
                     _f(cond["cut_readback"]["by_k"][i]["acc"]), _f(cond["cut_complete"]["by_k"][i]["acc"]),
                     _f(cond["cut_velocity"]["by_k"][i]["answer_is_goal"])])
    out.append(table(["k", "teacher acc", "acc", "recall ok", "final address ok", "too few", "too many",
                      "cut readback", "cut complete", "cut velocity: answer = X"], rows))
    out.append("")
    noisy = [c for c in summary["conditions"] if c["q"] is not None]
    if noisy:
        out.append("== velocity noise on moving steps (closed loop): accuracy vs recall-free prediction p_zero "
                   "(the extra moves sum to 0)")
        rows = [[str(r["k"])] + sum([[_f(c["by_k"][i]["acc"]), _f(c["by_k"][i]["p_zero"])] for c in noisy], [])
                for i, r in enumerate(noisy[0]["by_k"])]
        out.append(table(["k"] + sum([[f"{c['name']} acc", "p_zero"] for c in noisy], []), rows))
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
        conf = cue_config_from_raw(raw, str(run_dir / "config.json"))
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        meta_dir = run_dir / f"resume_{stamp}"
        meta_dir.mkdir()
        write_run_meta(meta_dir, config=saved, seed=seed)
    else:
        if not args.config:
            ap.error("--config is required unless --resume is given")
        conf, raw = load_t1_cue_config(args.config, args.set)
        seed = conf.seeds[0] if args.seed is None else args.seed
        if args.run_dir:
            run_dir = Path(args.run_dir).expanduser()
            run_dir.mkdir(parents=True, exist_ok=False)
        else:
            run_dir = new_run_dir(args.tag or f"t1_cue_{Path(args.config).stem}_{conf.pfc.readback_name}_"
                                              f"{conf.pfc.content_name}_s{seed}")
        saved = {"raw": raw, "seed": seed, "config_path": args.config, "overrides": args.set,
                 "resolved": cue_config_dict(conf)}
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
                   config=cue_config_dict(conf))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=jsonable))
    np.savez_compressed(run_dir / "outputs.npz", **arrays)
    report = format_report(summary, conf, seed, model.n_params(), train_time)
    (run_dir / "report.txt").write_text(report + "\n")
    print("\n" + report)
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
