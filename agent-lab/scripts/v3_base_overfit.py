"""Overfit check of a baseline (before the cluster runs): 24 fixed episodes (4 per rule, L = 3, delays drawn from the
config's), trained on as one batch until every episode is right (strict) or --max-steps. Expectation: every variant
gets all 24 right well within the limit (PFC alone's GRU 128 did from step 127 - 152).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_base_overfit --variant tf_rope_small --seed 0
Writes $HPC_PFC_RUNS/lab/<stamp>_v3_base_overfit_<variant>_s<seed>/ with run_meta.json, overfit.log, curve.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from hpcpfc_lab.baselines.inputs import answers_given
from hpcpfc_lab.baselines.train import build_net, forward_batch, load_baseline_config, n_params, net_kwargs, train_step
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.route import RULES, make_route_batch
from hpcpfc_lab.tasks.route_alone import alone_score
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_train import TRAIN_KEY, delay_of, n_delays
from hpcpfc_lab.tasks.seq import make_rng


def fixed_batch(model, c, seed: int, per_rule: int = 4, L: int = 3):
    rp = c.base.route
    rng = make_rng(seed, TRAIN_KEY, 7)
    E = model.cortex.E.numpy()
    groups = []
    for rule in RULES:
        for _ in range(per_rule):
            d = delay_of(rp, rule, int(rng.integers(n_delays(rp))))
            groups.append(make_route_batch(rule, L, d, 1, rng, model.cfg.n_items, rp, "train", "train", E,
                                           c.base.train.k_range))
    return merge_routes(groups, E)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v3/base_train.json")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None, help="default: the variant's")
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(open(args.config).read())
    if args.lr is not None:
        raw["variants"][args.variant]["lr"] = float(args.lr)
    c = load_baseline_config(raw, args.variant)
    run_dir = new_run_dir(f"v3_base_overfit_{args.variant}_s{args.seed}")
    write_run_meta(run_dir, raw, args.seed, extra={"variant": args.variant, "max_steps": args.max_steps})
    log_file = open(run_dir / "overfit.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")

    model = build_model(c.base.model, args.seed)
    E = model.cortex.E.numpy()
    net = build_net(c, model.cfg.n_s, args.seed)
    opt = torch.optim.Adam(net.parameters(), lr=c.lr)
    mb = fixed_batch(model, c, args.seed)
    log(f"{args.variant}: {n_params(net)} parameters, lr {c.lr}, {mb.B} fixed episodes (L = 3, 4 per rule), "
        f"T {mb.T}")
    curve, first = [], None
    for step in range(1, args.max_steps + 1):
        r = train_step(net, opt, mb, E, c.dtype, c.base.train.grad_clip, **net_kwargs(c))
        if step % args.every == 0:
            net.eval()
            with torch.no_grad():
                ab, y = forward_batch(net, mb, E, c.dtype, **net_kwargs(c))
            net.train()
            sc = alone_score(answers_given(y), ab)
            curve.append({"step": step, "loss": r["loss"], "episode_acc": sc["episode_acc"]})
            log(f"step {step:5d}  loss {r['loss']:.4f}  right {int(sc['episode_correct'].sum())} / {mb.B}  "
                f"{r['sec']:.2f} s/step")
            if sc["episode_acc"] == 1.0 and first is None:
                first = step
                log(f"all right from step {step}")
            if first is not None and step >= first + 4 * args.every:
                break
    (run_dir / "curve.json").write_text(json.dumps({"first_all_right": first, "curve": curve}))
    log(f"first step with every episode right: {first}; run directory: {run_dir}")
    log_file.close()


if __name__ == "__main__":
    main()
