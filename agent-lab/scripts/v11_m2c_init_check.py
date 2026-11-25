"""M2c, no training: does a run that starts from an M2b checkpoint start where M2b ended?

For each seed, the model is built from the M2c config, PFC and exit 1 get the source run's checkpoint (the config's
"init" block, tasks.m2_train.init_source), and the source run's own final evaluation is repeated: its config's
rules, splits and random streams. The rows must equal the source run's final_eval.json (episode counts per
(split, rule, L, D), and A3's per-episode k and correctness): any difference means the parameters did not load as
trained, or the M2c config builds a different HPC or task.

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2c_init_check --config configs/v11/m2c_train.json --seeds 0 1 2

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_m2c_init_check/ with run_meta.json, report.txt and results.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import final_eval, init_source, load_params, load_train_config
from hpcpfc_lab.tasks.train import make_pfc

KEYS = ("split", "rule", "L", "D")
COMPARED = ("n", "correct", "k", "ok")


def check_seed(raw: dict, seed: int) -> dict:
    init = init_source(raw, seed)
    cfg, *_ = load_train_config(raw)
    model = build_model(cfg, seed)
    pfc = make_pfc(model, seed)
    load_params(Path(init["checkpoint"]), model, pfc)
    src = Path(init["checkpoint"]).parent.parent
    src_meta = json.loads((src / "run_meta.json").read_text())
    _, sp_s, tp_s, _, ep_s, *_ = load_train_config(src_meta["config"])
    t0 = time.perf_counter()
    rows = final_eval(model, pfc, sp_s, tp_s, ep_s, seed)["rows"]
    ref = {tuple(r[k] for k in KEYS): r for r in json.loads((src / "final_eval.json").read_text())["rows"]}
    got = {tuple(r[k] for k in KEYS): r for r in rows}
    differ = [k for k in ref if k not in got or any(ref[k].get(c) != got[k].get(c) for c in COMPARED)]
    extra = [k for k in got if k not in ref]
    max_acc = max(abs(ref[k]["acc"] - got[k]["acc"]) for k in ref if k in got)
    return {"seed": seed, **init, "rows": len(ref), "differ": [list(k) for k in differ],
            "extra": [list(k) for k in extra], "max_acc_diff": max_acc,
            "a3_episodes": sum(len(r.get("k", [])) for r in rows), "seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the config's seeds")
    ap.add_argument("--threads", type=int, default=4, help="torch threads (the M2b runs used 4)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(Path(args.config).read_text())
    seeds = args.seeds if args.seeds is not None else [int(s) for s in raw["seeds"]]
    run_dir = new_run_dir("v11_m2c_init_check")
    write_run_meta(run_dir, raw, None, extra={"config_path": args.config, "seeds": seeds, "threads": args.threads})
    results, lines = [], []
    for seed in seeds:
        r = check_seed(raw, seed)
        results.append(r)
        line = (f"seed {seed}: {r['source_run']} {Path(r['checkpoint']).name} (step {r['source_step']}): "
                f"{r['rows']} rows of its final evaluation, {len(r['differ'])} differ, {len(r['extra'])} extra, "
                f"max |acc diff| {r['max_acc_diff']:.4f}; A3 episodes with k compared {r['a3_episodes']} "
                f"({r['seconds']:.0f} s)")
        print(line, flush=True)
        lines.append(line)
    ok = all(not r["differ"] and not r["extra"] for r in results)
    lines.append("PASS: every seed repeats its source run's final evaluation exactly" if ok
                 else "FAIL: see the rows that differ in results.json")
    print(lines[-1])
    (run_dir / "results.json").write_text(json.dumps(results, default=jsonable, indent=1))
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
