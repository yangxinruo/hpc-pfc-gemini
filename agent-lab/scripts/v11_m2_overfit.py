"""M2a check (d): train a fresh GRU PFC on one fixed small batch (default A1, L = 4, D = 0, 16 episodes) with PFC's own
choices and the oracles' labels at every step (hpcpfc_lab.tasks.m2_check.overfit). The loss should fall close to 0.

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2_overfit --config configs/v11/m2_checks.json
    .venv/bin/python -m scripts.v11_m2_overfit --config configs/v11/m2_checks.json --seed 1 --steps 500

Prints the loss terms every m2.overfit_log_every steps and writes $HPC_PFC_RUNS/lab/<stamp>_v11_m2_overfit/ with
run_meta.json and results.json (the full history). Figures: scripts/v11_plot_m2a.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_check import load_m2_config, overfit
from hpcpfc_lab.tasks.train import make_pfc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: the config's first seed")
    ap.add_argument("--steps", type=int, default=None, help="override m2.overfit_steps")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default="v11_m2_overfit")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cfg, sp, tp, prm, seeds, raw = load_m2_config(args.config)
    seed = seeds[0] if args.seed is None else args.seed
    if args.steps is not None:
        prm = dataclasses.replace(prm, overfit_steps=args.steps)
    run_dir = new_run_dir(args.tag)
    model = build_model(cfg, seed)
    counts = model_counts(model, make_pfc(model, seed))
    write_run_meta(run_dir, raw, seed, extra={"config_path": args.config, "overfit_steps": prm.overfit_steps,
                                              "threads": args.threads, "counts": counts})
    print(f"run directory: {run_dir}", flush=True)
    t0 = time.time()
    res = overfit(model, sp, tp, prm, seed, log=lambda s: print(s, flush=True))
    res["seconds"] = time.time() - t0
    last = res["history"][-1]
    print(f"done in {res['seconds']:.0f} s; last step: total {last['total']:.3g}, answer {last['answer']:.3g}, "
          f"cmd {last['cmd']:.3g}, cue {last['cue']:.3g}, episode acc {last['episode_acc']:.3f}")
    (run_dir / "results.json").write_text(json.dumps({"seed": seed, **res}, indent=1, default=jsonable))
    print(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
