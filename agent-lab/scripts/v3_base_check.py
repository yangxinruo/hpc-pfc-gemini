"""Checks of the baselines without training (plan agreed with the user 2026-11-18), with the expectations written
before running:

    params      each variant's trainable parameters within 1% of its target (130054: the main network's PFC;
                1085446: PFC alone's GRU 512)
    episodes    the final evaluations' episodes seen through a baseline's predictor are those eval_groups draws for the
                main network (rule, L, objects, route of every episode equal)
    ceiling     a predictor that gives the targets through the same packing, cutting and scoring: every episode right
                in both final evaluations (L 2 .. 12 and 2 .. 24); one step late: none right
    causal      on a real batch (L = 8, every rule), changing the inputs from a random step t0 on leaves every output
                before t0 bit for bit unchanged, for every variant
    init        an untrained network's answer loss is near log(103) = 4.635 and its accuracy near 0 (B0 aside)

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_base_check --config configs/v3/base_train.json --final-n 4
Writes $HPC_PFC_RUNS/lab/<stamp>_v3_base_check/ with run_meta.json, report.txt and results.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from hpcpfc_lab.baselines.inputs import answer_loss, answers_given, encode_inputs
from hpcpfc_lab.baselines.train import build_net, load_baseline_config, n_params, net_kwargs
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.route import RULES
from hpcpfc_lab.tasks.route_alone import alone_batch, alone_score, run_alone_eval
from hpcpfc_lab.tasks.route_train import (FINAL_KEY, TRAIN_KEY, draw_batch, eval_conditions, eval_groups, n_delays,
                                          pooled)
from hpcpfc_lab.tasks.seq import make_rng

TARGETS = {"small": 130054, "large": 1085446}


def cheat(ab, late: bool = False) -> np.ndarray:
    """The targets as answers (late: one step after they are due); -1 = no answer on every other step."""
    out = np.full(ab.target.shape, -1, dtype=np.int64)
    if late:
        out[1:] = ab.target[:-1]
    else:
        out[:] = ab.target
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v3/base_train.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final-n", type=int, default=4, help="episodes per (rule, L, delay, split) in the pipeline checks")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(open(args.config).read())
    variants = [k for k in raw["variants"] if not k.startswith("_")]
    run_dir = new_run_dir("v3_base_check")
    write_run_meta(run_dir, raw, args.seed, extra={"config_path": args.config, "final_n": args.final_n})
    lines, res = [], {}

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    c0 = load_baseline_config(raw, variants[0])
    model = build_model(c0.base.model, args.seed)
    E_fixed = model.cortex.E.numpy()

    say("params (target: within 1%)")
    res["params"] = {}
    for v in variants:
        c = load_baseline_config(raw, v)
        n = n_params(build_net(c, model.cfg.n_s, args.seed))
        tgt = TARGETS["large" if v.endswith("large") else "small"]
        res["params"][v] = {"n": n, "target": tgt, "ok": abs(n / tgt - 1) < 0.01}
        say(f"  {v:15s} {n:8d}  target {tgt:8d}  ratio {n / tgt:.4f}  {'ok' if res['params'][v]['ok'] else 'FAIL'}")

    for long in (False, True):
        cfg = c0.long if long else c0.base
        name = "long" if long else "short"
        conds = eval_conditions(cfg.eval, cfg.route, cfg.train.rules, cfg.train.k_max)
        counts = [args.final_n] * n_delays(cfg.route)
        seen = []

        def record(ab):
            seen.extend((g.rule, g.L, g.tokens.tobytes(), g.route.tobytes()) for g in ab.mb.groups)
            return cheat(ab)

        right = run_alone_eval(model, None, cfg.route, conds, counts, make_rng(args.seed, FINAL_KEY, 0), 0,
                               cfg.eval.batch_max, predict=record, chunk=c0.schedule.final_chunk)
        ref = eval_groups(model, cfg.route, conds, counts, make_rng(args.seed, FINAL_KEY, 0), cfg.eval.batch_max)
        same = sorted(seen) == sorted((g.rule, g.L, g.tokens.tobytes(), g.route.tobytes()) for _, _, g in ref)
        late = run_alone_eval(model, None, cfg.route, conds, counts, make_rng(args.seed, FINAL_KEY, 0), 0,
                              cfg.eval.batch_max, predict=lambda ab: cheat(ab, True), chunk=c0.schedule.final_chunk)
        n_ep = sum(r["n"] for r in right)
        ok_right = sum(r["correct"] for r in right)
        ok_late = sum(r["correct"] for r in late)
        res[f"pipeline_{name}"] = {"episodes": n_ep, "same_episodes": same, "ceiling": ok_right, "late": ok_late,
                                   "conditions": len(conds), "lengths": list(cfg.eval.lengths)}
        say(f"episodes / ceiling, final evaluation L {list(cfg.eval.lengths)} ({len(conds)} conditions, "
            f"{n_ep} episodes): same episodes as eval_groups {same}; targets as answers {ok_right} / {n_ep} right; "
            f"one step late {ok_late} / {n_ep}")

    say("causal (outputs before t0 unchanged when the inputs from t0 on change) and the untrained network")
    rp, tp = c0.base.route, c0.base.train
    tp8 = tp.__class__(**{**tp.__dict__, "lengths": (8,), "batch": 24})
    mb = draw_batch(model, rp, tp8, make_rng(args.seed, TRAIN_KEY, 99))
    ab = alone_batch(mb)
    gen = torch.Generator().manual_seed(args.seed)
    res["causal"], res["init"] = {}, {}
    for v in variants:
        c = load_baseline_config(raw, v)
        net = build_net(c, model.cfg.n_s, args.seed).eval()
        x, E = encode_inputs(ab.mb, E_fixed, c.dtype)
        t0 = int(torch.randint(1, x.shape[0] - 1, (1,), generator=gen))
        with torch.no_grad():
            y = net(x, E, **net_kwargs(c))
            x2 = x.clone()
            x2[t0:] = torch.randn(x2[t0:].shape, generator=gen, dtype=x.dtype)
            y2 = net(x2, E, **net_kwargs(c))
        causal = bool(torch.equal(y[:t0], y2[:t0])) and not bool(torch.allclose(y[t0:], y2[t0:]))
        loss = float(answer_loss(y, ab))
        sc = alone_score(answers_given(y), ab)
        res["causal"][v] = {"t0": t0, "T": int(x.shape[0]), "ok": causal}
        res["init"][v] = {"loss": loss, "episode_acc": sc["episode_acc"], "answer_acc": sc["answer_acc"]}
        say(f"  {v:15s} causal {causal} (t0 {t0} of {x.shape[0]})  initial loss {loss:.3f}  "
            f"accuracy {sc['episode_acc']:.3f} (per answer {sc['answer_acc']:.3f})")

    ok = (all(p["ok"] for p in res["params"].values()) and all(r["ok"] for r in res["causal"].values())
          and all(res[k]["same_episodes"] and res[k]["ceiling"] == res[k]["episodes"] and res[k]["late"] == 0
                  for k in ("pipeline_short", "pipeline_long")))
    res["all_ok"] = ok
    say(f"all checks pass: {ok}")
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    (run_dir / "results.json").write_text(json.dumps(res, default=jsonable, indent=1))
    say(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
