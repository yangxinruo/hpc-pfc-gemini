"""Field grid: short checks that the training pipeline runs with the new tokens (not training runs).

    imitation  the scripted controllers in PFC's place as logits 30 x one-hot (tasks.route_rollout.RouteMixedOraclePFC)
               on training batches of the split: every episode right and every loss term ~0, i.e. the labels, masks
               and scoring of the training rollout agree with GridOracle
    modes      one optimizer step of a fresh PFC for each token mode (fields, onehot, random): the token width, a finite
               loss and the seconds per step
    overfit    a fresh PFC (token --token) trained on one fixed small batch (--per-cell episodes of every trained cell
               at L = --L, delay 0) for --steps steps, as in training (PFC's own choices, DAgger labels, noise, the
               gradient paths of the config). Expected: the loss falls and the batch accuracy rises; v3-M3 needed
               about 3000 steps to have every episode right, so a few hundred steps only show that it learns

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_grid_overfit --config configs/v3/grid_train.json --steps 600
Writes $HPC_PFC_RUNS/lab/<stamp>_v3_grid_overfit_s<seed>/ with run_meta.json, overfit.log and results.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.route_grid import GridParams, make_grid_batch
from hpcpfc_lab.tasks.route_grid_train import draw_batch, load_grid_train_config, make_grid_pfc
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_rollout import RouteMixedOraclePFC, losses, rollout, score
from hpcpfc_lab.tasks.route_train import make_optimizer, setup_exit1, train_step
from hpcpfc_lab.tasks.seq import make_rng


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v3/grid_train.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default=None, help="override grid.split")
    ap.add_argument("--token", default="fields", help="token mode of the overfit")
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(Path(args.config).read_text())
    raw.setdefault("grid", {})["token"] = args.token
    if args.split:
        raw["grid"]["split"] = args.split
    c = load_grid_train_config(raw)
    run_dir = new_run_dir(f"v3_grid_overfit_s{args.seed}")
    write_run_meta(run_dir, raw, args.seed, extra={"args": vars(args)})
    logf = open(run_dir / "overfit.log", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    model = build_model(c.model, args.seed)
    setup_exit1(model, c.exit1, args.seed)
    E = model.cortex.E.detach().cpu().numpy()
    out = {}

    log(f"== imitation: split {c.split}, trained cells {list(c.cells)}")
    rng = make_rng(args.seed, 61)
    rows = []
    with torch.no_grad():
        for i in range(2):
            mb = draw_batch(model, c, rng)
            ro = rollout(model, RouteMixedOraclePFC(model, mb, scale=30.0, cp=c.controller), mb, labels=True,
                         cp=c.controller)
            lo = {k: float(v) for k, v in losses(ro, mb, c.train.lambda_aux, 0.0).items()}
            sc = score(ro, mb)
            rows.append({"B": mb.B, "T": mb.T, "acc": sc["episode_acc"], **lo})
            log(f"  batch {i}: B {mb.B}, T {mb.T}, groups {len(mb.groups)}, episode acc {sc['episode_acc']:.3f}, "
                f"answer {lo['answer']:.2e}, cmd {lo['cmd']:.2e}, cue {lo['cue']:.2e}")
    out["imitation"] = rows

    log("== one step per token mode")
    out["modes"] = {}
    for mode in ("fields", "onehot", "random"):
        cm = dataclasses.replace(c, grid=GridParams(mode, c.grid.code_seed))
        pfc = make_grid_pfc(model, cm.grid, args.seed)
        opt = make_optimizer(model, pfc, cm.train)
        mb = draw_batch(model, cm, make_rng(args.seed, 62))
        t0 = time.perf_counter()
        r = train_step(model, pfc, opt, mb, cm.train, cm.controller)
        out["modes"][mode] = {"token_dim": int(mb.token.shape[-1]), "gru_in": int(pfc.gru.weight_ih.shape[1]),
                              "total": r["total"], "sec": time.perf_counter() - t0}
        log(f"  {mode:7s} token {mb.token.shape[-1]:2d}, GRU input {pfc.gru.weight_ih.shape[1]}, loss "
            f"{r['total']:.3f}, {time.perf_counter() - t0:.2f} s")

    log(f"== overfit: token {args.token}, {args.per_cell} episodes of each trained cell at L = {args.L}, delay 0, "
        f"{args.steps} steps")
    rng = make_rng(args.seed, 63)
    groups = [make_grid_batch(cell, args.L, 0, args.per_cell, rng, model.cfg.n_items, c.route, c.grid,
                              c.train.region, c.train.items, E, c.train.k_range) for cell in c.cells]
    mb = merge_routes(groups, E)
    pfc = make_grid_pfc(model, c.grid, args.seed)
    opt = make_optimizer(model, pfc, c.train)
    keys = ("total", "answer", "cmd", "cue", "episode_acc", "cmd_agree", "cue_agree", "grad_norm")
    hist = {k: [] for k in keys}
    t0 = time.time()
    for i in range(args.steps):
        r = train_step(model, pfc, opt, mb, c.train, c.controller)
        for k in keys:
            hist[k].append(r[k])
        if (i + 1) % args.log_every == 0 or i == 0:
            w = slice(-min(args.log_every, i + 1), None)
            m = {k: float(np.mean(hist[k][w])) for k in keys}
            log(f"  step {i + 1:5d}  total {m['total']:.4f}  answer {m['answer']:.4f}  cmd {m['cmd']:.4f}  "
                f"cue {m['cue']:.4f}  batch acc {m['episode_acc']:.3f}  agree cmd {m['cmd_agree']:.3f} "
                f"cue {m['cue_agree']:.3f}  |grad| {m['grad_norm']:.2f}  ({time.time() - t0:.0f} s)")
    first, last = np.mean(hist["total"][:20]), np.mean(hist["total"][-20:])
    log(f"loss over the first 20 steps {first:.3f}, the last 20 {last:.3f}; batch accuracy over the last 50 steps "
        f"{np.mean(hist['episode_acc'][-50:]):.3f}")
    out["overfit"] = {"history": hist, "B": mb.B, "T": mb.T, "loss_first": first, "loss_last": last}
    (run_dir / "results.json").write_text(json.dumps(out, default=jsonable))
    log(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
