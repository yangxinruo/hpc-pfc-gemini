"""M2e-cue, no training: is the cue label for A4 sound before it trains?

For each seed (the M2e-cue config's init block gives the M2c run to start from):

  a  M2e repeats: with the new code and M2e's own config (rl_cue_label 0), the first --rerun-steps training steps
     from M2c's final.pt and the evaluation at step 0 equal the M2e run's history.json / evals.json exactly (the
     change leaves M2e unchanged).
  b  the terms at the start: on one M2e-cue training batch with M2c's parameters (A4's choices sampled, as in
     training), the cue label loss (against log of the number of cue classes for a uniform cue), how often the
     executed cue is Y on the labelled steps, and the gradient norm of every loss term over the trained parameters,
     with the parameters the cue label reaches.
  c  timing of one M2e-cue training step.

The labelled steps, the loss, and L_rl without those cues are unit tests (tests/test_v11_reinforce.py).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2e_cue_check --config configs/v11/m2e_cue_train.json --seeds 0 1 2
(check a compares with the M2e run bit for bit, so it only holds on the machine type M2e ran on.)

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_m2e_cue_check/ with run_meta.json, report.txt and results.json.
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
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import TRAIN_KEY, init_source, load_train_config, train
from hpcpfc_lab.tasks.reinforce import Baseline, cue_label_loss, cue_label_steps, rl_losses
from hpcpfc_lab.tasks.rollout import losses, rollout, score
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.train import draw_batch, make_optimizer, make_pfc, trainable, train_step
from scripts.v11_m2e_check import m2e_model

CHECK_KEY = 97          # random streams of this check (training 40-42, 91-95 other checks, 96 M2e readout)


def m2e_run(seed: int) -> Path:
    """The M2e training run of seed (the latest one under $HPC_PFC_RUNS/lab)."""
    runs = sorted((runs_root() / "lab").glob(f"*_v11_m2e_train_s{seed}"))
    if not runs:
        raise FileNotFoundError(f"no M2e training run of seed {seed} under {runs_root() / 'lab'}")
    return runs[-1]


# --- a ---------------------------------------------------------------------------------------------------------

def check_rerun(seed: int, n_steps: int, out_dir: Path) -> dict:
    m2e = m2e_run(seed)
    raw_e = json.loads((m2e / "run_meta.json").read_text())["config"]
    src = init_source(raw_e, seed)
    cfg, sp, tp, cp, ep, rp, *_ = load_train_config(raw_e)
    if tp.rl_cue_label != 0:
        raise ValueError(f"{m2e} has rl_cue_label {tp.rl_cue_label}")
    model = build_model(cfg, seed)
    pfc = make_pfc(model, seed)
    t0 = time.perf_counter()
    train(model, pfc, sp, tp, dataclasses.replace(cp, max_steps=n_steps), ep, dataclasses.replace(rp, keep_every=None),
          seed, out_dir, log=lambda s: None, init=Path(src["checkpoint"]), init_optimizer=src["optimizer"])
    hist = json.loads((out_dir / "history.json").read_text())
    evals = json.loads((out_dir / "evals.json").read_text())
    ref_h = json.loads((m2e / "history.json").read_text())
    ref_e = json.loads((m2e / "evals.json").read_text())
    keys = [k for k in ref_h if k != "sec"]
    diff_h = [k for k in keys if not np.array_equal(np.asarray(hist[k][:n_steps], dtype=float),
                                                    np.asarray(ref_h[k][:n_steps], dtype=float), equal_nan=True)]
    cols = ("split", "rule", "L", "D", "n", "correct", "cmd_agree")
    rows = lambda e: [tuple(r[c] for c in cols) + (json.dumps(r.get("a4", {}).get("strategy")),) for r in e["rows"]]
    return {"m2e_run": m2e.name, "steps": n_steps, "history_keys": keys, "history_differ": diff_h,
            "new_keys_nan": all(np.isnan(hist[k]).all() for k in ("cue_label", "cue_label_agree")),
            "eval_rows": len(ref_e[0]["rows"]), "eval_differ": rows(evals[0]) != rows(ref_e[0]),
            "seconds": time.perf_counter() - t0}


# --- b ---------------------------------------------------------------------------------------------------------

def check_terms(raw: dict, seed: int) -> dict:
    model, pfc, _ = m2e_model(raw, seed)
    _, sp, tp, cp, *_ = load_train_config(raw)
    tpl = dataclasses.replace(tp, lengths=cp.lengths(0))
    mb = draw_batch(model, sp, tpl, make_rng(seed, CHECK_KEY, 0))
    torch.manual_seed(int(make_rng(seed, CHECK_KEY, 1).integers(2 ** 62)))
    ro = rollout(model, pfc, mb, labels=True, sample=True)
    loss = losses(ro, mb, tp.lambda_aux, model.cfg.activity_cost)
    reward = score(ro, mb)["episode_correct"].astype(float)
    adv = np.where(mb.rl, reward - tp.rl_baseline_init, 0.0)
    rl = rl_losses(ro, mb, adv, cue_labelled=True)
    cl = cue_label_loss(ro, mb)
    terms = {"answer": loss["answer"], "aux (cmd + cue)": tp.lambda_aux * (loss["cmd"] + loss["cue"]),
             "rl": tp.rl_weight * rl["rl"] - tp.rl_entropy_cmd * rl["entropy_cmd"],
             "cue label": tp.rl_cue_label * cl["cue_label"]}
    params = trainable(model, pfc)
    grads = {}
    for name, term in terms.items():
        g = torch.autograd.grad(term, [p for _, p in params], retain_graph=True, allow_unused=True)
        per = {n: float(x.norm()) for (n, _), x in zip(params, g) if x is not None and float(x.norm()) > 0}
        grads[name] = {"norm": float(np.sqrt(sum(v ** 2 for v in per.values()))), "per_param": per}
    m = cue_label_steps(ro, mb)
    return {"B": mb.B, "a4_rows": int(mb.rl.sum()), "labelled_steps": int(m.sum()),
            "labelled_per_episode": float(m.sum(axis=0)[mb.rl].mean()), "cue_label": float(cl["cue_label"]),
            "uniform": float(np.log(ro.cue_logits.shape[-1])), "cue_label_agree": cl["cue_label_agree"],
            "terms": {k: float(v) for k, v in terms.items()}, "grads": grads}


# --- c ---------------------------------------------------------------------------------------------------------

def check_timing(raw: dict, seed: int, n_steps: int) -> dict:
    model, pfc, _ = m2e_model(raw, seed)
    _, sp, tp, cp, *_ = load_train_config(raw)
    opt = make_optimizer(model, pfc, tp)
    tpl = dataclasses.replace(tp, lengths=cp.lengths(0))
    rng = make_rng(seed, TRAIN_KEY)
    base = Baseline(tp.rl_baseline_decay, tp.rl_baseline_init)
    secs = []
    for i in range(n_steps + 1):
        mb = draw_batch(model, sp, tpl, rng)
        t0 = time.perf_counter()
        r = train_step(model, pfc, opt, mb, tpl, base)
        if i > 0:
            secs.append(time.perf_counter() - t0)
    return {"sec_per_step": float(np.mean(secs)), "steps": n_steps, "last": {k: r[k] for k in ("cue_label",
                                                                                             "cue_label_agree")}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the config's seeds")
    ap.add_argument("--threads", type=int, default=4, help="torch threads (the M2e runs used 4)")
    ap.add_argument("--rerun-steps", type=int, default=3)
    ap.add_argument("--timing-steps", type=int, default=3, help="0: skip check c")
    ap.add_argument("--skip", nargs="*", default=[], choices=list("abc"), help="checks to skip")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(Path(args.config).read_text())
    seeds = args.seeds if args.seeds is not None else [int(s) for s in raw["seeds"]]
    run_dir = new_run_dir("v11_m2e_cue_check")
    write_run_meta(run_dir, raw, None, extra={"config_path": args.config, "seeds": seeds, "threads": args.threads,
                                              "args": vars(args)})
    results, lines = {}, []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    ok = True
    for seed in seeds:
        r, a_ok = {}, True
        if "a" not in args.skip:
            r["a"] = a = check_rerun(seed, args.rerun_steps, run_dir / f"rerun_s{seed}")
            a_ok = not a["history_differ"] and not a["eval_differ"] and a["new_keys_nan"]
            say(f"seed {seed} a  M2e repeats ({a['m2e_run']}): first {a['steps']} steps, {len(a['history_keys'])} "
                f"history keys, differ {a['history_differ']}, new keys NaN {a['new_keys_nan']}; step-0 evaluation "
                f"{a['eval_rows']} rows, differ {a['eval_differ']} ({a['seconds']:.0f} s): {'pass' if a_ok else 'FAIL'}")
        if "b" not in args.skip:
            r["b"] = b = check_terms(raw, seed)
            say(f"seed {seed} b  start ({b['a4_rows']} A4 rows of {b['B']}, {b['labelled_steps']} labelled steps, "
                f"{b['labelled_per_episode']:.1f} per A4 episode): cue label {b['cue_label']:.3f} (uniform "
                f"{b['uniform']:.3f}), executed cue is Y on {b['cue_label_agree']:.3f} of them")
            for name, g in b["grads"].items():
                top = sorted(g["per_param"].items(), key=lambda kv: -kv[1])[:4]
                say(f"    {name:>16s}: value {b['terms'][name]:9.4f}, |grad| {g['norm']:9.4g}; largest "
                    + ", ".join(f"{n} {v:.3g}" for n, v in top))
            say(f"    cue label reaches: {', '.join(sorted(b['grads']['cue label']['per_param']))}")
        if args.timing_steps > 0 and "c" not in args.skip:
            r["c"] = c = check_timing(raw, seed, args.timing_steps)
            say(f"seed {seed} c  timing: {c['sec_per_step']:.2f} s per training step (mean of {c['steps']}); last "
                f"step cue label {c['last']['cue_label']:.3f}, on Y {c['last']['cue_label_agree']:.3f}")
        ok = ok and a_ok
        results[seed] = r
        (run_dir / "results.json").write_text(json.dumps(results, default=jsonable, indent=1))
    say("PASS: a on every seed" if ok else "FAIL: see above")
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
