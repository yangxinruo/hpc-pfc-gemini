"""M2e, no training: is the REINFORCE pipeline for A4 sound before it trains?

For each seed (the M2e config's init block gives the M2c run to start from):

  a  M2c repeats: with the new code, M2c's config and M2c's own starting point (its M2b final.pt), the first
     --rerun-steps training steps and the evaluation at step 0 equal M2c's history.json / evals.json exactly
     (the M2e changes leave every run without REINFORCE rows unchanged).
  b  the cut: on an M2e training batch with M2c's parameters, the answer loss's gradient with respect to every
     step's command and cue logits is exactly 0 on A4's rows and unchanged on the other rows; A4's answer then gives
     W_cmd no gradient at all (without the cut it does, through HPC).
  c  A4 at the start (M2c's PFC, sampling on): how sharp the executed choices are, how often a sampled choice
     differs from the argmax, the reward (greedy and sampled), and what PFC does (tasks.reinforce.trajectory_stats).
  d  ceiling: the A4 oracles ("compare", "scan") through the M2 pipeline, training and test region, every L.
  e  timing of one M2e training step (batch 64 + 32 A4) and of one periodic evaluation.

The estimator itself (REINFORCE against the exact gradient of a bandit), the sampling frequencies and the resume
with the baseline are unit tests (tests/test_v11_reinforce.py).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2e_check --config configs/v11/m2e_train.json --seeds 0 1 2
    .venv/bin/python -m scripts.v11_m2e_check --config configs/v11/m2e_train.json --seeds 0 --skip a   # elsewhere
(check a compares with M2c's own run bit for bit, so it only holds on the machine type M2c ran on.)

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_m2e_check/ with run_meta.json, report.txt and results.json.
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
from hpcpfc_lab.model.mec import JUMP
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import (TRAIN_KEY, init_source, load_params, load_train_config, periodic_eval,
                                       train)
from hpcpfc_lab.tasks.mixed import episode_embeddings, mark_rl, merge
from hpcpfc_lab.tasks.reinforce import STRATEGIES, Baseline, masks, summarize_stats, trajectory_stats
from hpcpfc_lab.tasks.rollout import MixedOraclePFC, episode_losses, rollout, score
from hpcpfc_lab.tasks.seq import make_batch, make_rng
from hpcpfc_lab.tasks.train import draw_batch, make_optimizer, make_pfc, train_step

CHECK_KEY = 95          # random streams of this check (training 40-42, stop diagnostics 91-92, M2d 93-94)


def m2e_model(raw: dict, seed: int):
    """Model and PFC from the M2e config with the M2c parameters the run starts from."""
    cfg, *_ = load_train_config(raw)
    model = build_model(cfg, seed)
    pfc = make_pfc(model, seed)
    init = init_source(raw, seed)
    load_params(Path(init["checkpoint"]), model, pfc)
    return model, pfc, init


# --- a ---------------------------------------------------------------------------------------------------------

def check_rerun(raw: dict, seed: int, n_steps: int, out_dir: Path) -> dict:
    m2c = runs_root() / raw["init"]["runs"][str(seed)]
    raw_c = json.loads((m2c / "run_meta.json").read_text())["config"]
    src = init_source(raw_c, seed)
    cfg, sp, tp, cp, ep, rp, *_ = load_train_config(raw_c)
    model = build_model(cfg, seed)
    pfc = make_pfc(model, seed)
    t0 = time.perf_counter()
    train(model, pfc, sp, tp, dataclasses.replace(cp, max_steps=n_steps), ep, dataclasses.replace(rp, keep_every=None),
          seed, out_dir, log=lambda s: None, init=Path(src["checkpoint"]))
    hist = json.loads((out_dir / "history.json").read_text())
    evals = json.loads((out_dir / "evals.json").read_text())
    ref_h = json.loads((m2c / "history.json").read_text())
    ref_e = json.loads((m2c / "evals.json").read_text())
    keys = [k for k in ref_h if k != "sec"]
    diff_h = [k for k in keys if not np.array_equal(np.asarray(hist[k][:n_steps], dtype=float),
                                                    np.asarray(ref_h[k][:n_steps], dtype=float), equal_nan=True)]
    cols = ("split", "rule", "L", "D", "n", "correct", "cmd_agree")
    rows = lambda e: [tuple(r[c] for c in cols) for r in e["rows"]]
    return {"m2c_run": m2c.name, "steps": n_steps, "history_keys": keys, "history_differ": diff_h,
            "eval_rows": len(ref_e[0]["rows"]), "eval_differ": rows(evals[0]) != rows(ref_e[0]),
            "seconds": time.perf_counter() - t0}


# --- b ---------------------------------------------------------------------------------------------------------

class Recorder:
    """A PFC wrapper that keeps every step's output logits with their gradients."""

    def __init__(self, pfc):
        self.pfc, self.outs = pfc, []

    def __call__(self, st, inp):
        out = self.pfc(st, inp)
        out.cmd_logits.retain_grad()
        out.cue_logits.retain_grad()
        self.outs.append(out)
        return out


def _answer_grads(model, pfc, mb, noise_seed: int) -> dict:
    rec = Recorder(pfc)
    torch.manual_seed(noise_seed)
    ro = rollout(model, rec, mb, labels=False)
    per_ep, _ = episode_losses(ro, mb)["answer"]
    a4 = torch.as_tensor(np.concatenate([np.full(g.B, g.rule == "A4") for g in mb.groups]))
    pfc.zero_grad(set_to_none=True)
    loss_a4 = per_ep[a4].mean()
    g_w, = torch.autograd.grad(loss_a4, pfc.W_cmd.weight, retain_graph=True, allow_unused=True)
    per_ep.mean().backward()
    stack = lambda name: torch.stack([torch.zeros_like(getattr(o, name)) if getattr(o, name).grad is None
                                      else getattr(o, name).grad for o in rec.outs])
    return {"cmd": stack("cmd_logits"), "cue": stack("cue_logits"), "a4": a4.numpy(), "ro": ro,
            "W_cmd": 0.0 if g_w is None else float(g_w.norm())}


def check_cut(raw: dict, seed: int) -> dict:
    model, pfc, _ = m2e_model(raw, seed)
    _, sp, tp, cp, *_ = load_train_config(raw)
    tpl = dataclasses.replace(tp, lengths=cp.lengths(0))
    mb = draw_batch(model, sp, tpl, make_rng(seed, CHECK_KEY, 0))
    plain = dataclasses.replace(mb, rl=None)
    g0 = _answer_grads(model, pfc, plain, 11)
    g1 = _answer_grads(model, pfc, mb, 11)
    a4 = g1["a4"]
    same_forward = (np.array_equal(g0["ro"].cmd, g1["ro"].cmd) and np.array_equal(g0["ro"].cue, g1["ro"].cue)
                    and np.array_equal(g0["ro"].pred, g1["ro"].pred))
    other = torch.as_tensor(~a4)
    return {"B": mb.B, "a4_rows": int(a4.sum()), "same_forward": bool(same_forward),
            "a4_cmd_grad_max_cut": float(g1["cmd"][:, a4].abs().max()),
            "a4_cue_grad_max_cut": float(g1["cue"][:, a4].abs().max()),
            "a4_cmd_grad_max_uncut": float(g0["cmd"][:, a4].abs().max()),
            "a4_cue_grad_max_uncut": float(g0["cue"][:, a4].abs().max()),
            "other_cmd_grad_max_diff": float((g1["cmd"][:, other] - g0["cmd"][:, other]).abs().max()),
            "other_cue_grad_max_diff": float((g1["cue"][:, other] - g0["cue"][:, other]).abs().max()),
            "other_cmd_grad_max": float(g1["cmd"][:, other].abs().max()),
            "a4_answer_to_W_cmd_uncut": g0["W_cmd"], "a4_answer_to_W_cmd_cut": g1["W_cmd"]}


# --- c ---------------------------------------------------------------------------------------------------------

def a4_batch(model, sp, tp, cp, rng, n_per: int):
    """n_per A4 episodes per (L, D) of the training level, fresh object embeddings (resample_items)."""
    groups = [make_batch("A4", L, D, n_per, rng, model.cfg.n_items, model.mec.grid.side, sp.regions[tp.region],
                         sp.item_sets[tp.items], sp.query_slack) for L in cp.lengths(0) for D in tp.delays]
    mb = merge(groups, ["compare"] * len(groups), sp.k_scale)
    if tp.resample_items:
        mb.E = episode_embeddings(model.cortex.E.detach().cpu().numpy(), model.cfg.n_items, mb.B, rng)
    return mark_rl(mb, ("A4",))


@torch.no_grad()
def check_start(raw: dict, seed: int, n_per: int) -> dict:
    model, pfc, _ = m2e_model(raw, seed)
    _, sp, tp, cp, *_ = load_train_config(raw)
    mb = a4_batch(model, sp, tp, cp, make_rng(seed, CHECK_KEY, 1), n_per)
    out = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(make_rng(seed, CHECK_KEY, 2).integers(2 ** 62)))
        for mode, sample in (("greedy", False), ("sampled", True)):
            ro = rollout(model, pfc, mb, labels=False, sample=sample)
            q, c = masks(ro, mb)
            p_cmd = torch.softmax(ro.cmd_logits, -1).numpy()
            p_cue = torch.softmax(ro.cue_logits, -1).numpy()
            top_cmd, top_cue = p_cmd.max(-1), p_cue.max(-1)
            exec_cmd = np.take_along_axis(p_cmd, ro.cmd[..., None], -1)[..., 0]
            off_cmd = ro.cmd != p_cmd.argmax(-1)
            off_cue = ro.cue != p_cue.argmax(-1)
            correct = score(ro, mb)["episode_correct"]
            stats = [trajectory_stats(ro, g, sl) for g, sl in zip(mb.groups, mb.slices)]
            per_L = {}
            for g, sl in zip(mb.groups, mb.slices):
                per_L.setdefault(g.L, []).append(correct[sl])
            out[mode] = {"reward": float(correct.mean()),
                         "reward_by_L": {L: float(np.concatenate(v).mean()) for L, v in per_L.items()},
                         "cmd_top_p_quantiles": np.quantile(top_cmd[q], [0.1, 0.25, 0.5]).tolist(),
                         "cmd_exec_p_median": float(np.median(exec_cmd[q])),
                         "cue_top_p_quantiles": np.quantile(top_cue[c], [0.1, 0.25, 0.5]).tolist(),
                         "cmd_off_argmax": float(off_cmd[q].mean()), "cue_off_argmax": float(off_cue[c].mean()),
                         "episodes_with_a_deviation": float(((off_cmd & q) | (off_cue & c)).any(axis=0).mean()),
                         "jump_steps": float((ro.cmd == JUMP)[q].mean()),
                         "trajectory": summarize_stats(stats)}
    out["n"] = mb.B
    return out


# --- d ---------------------------------------------------------------------------------------------------------

@torch.no_grad()
def check_ceiling(raw: dict, seed: int, n: int) -> dict:
    cfg, sp, tp, cp, ep, *_ = load_train_config(raw)
    model = build_model(cfg, seed)
    rng = make_rng(seed, CHECK_KEY, 3)
    out = {}
    for strategy in ("compare", "scan"):
        for region in ("train", "test"):
            for L in ep.lengths:
                b = make_batch("A4", L, 0, n, rng, cfg.n_items, model.mec.grid.side, sp.regions[region],
                               sp.item_sets[tp.items], sp.query_slack)
                mb = merge([b], [strategy], sp.k_scale)
                mb.E = episode_embeddings(model.cortex.E.detach().cpu().numpy(), cfg.n_items, b.B, rng)
                ro = rollout(model, MixedOraclePFC(model, mb, scale=50.0), mb, labels=False)
                s = trajectory_stats(ro, b, slice(0, b.B))
                out[f"{strategy} {region} L{L}"] = {"acc": float(score(ro, mb)["episode_acc"]),
                                                    "mean_last_active": float(s["last_active"].mean())}
    return out


# --- e ---------------------------------------------------------------------------------------------------------

def check_timing(raw: dict, seed: int, n_steps: int) -> dict:
    model, pfc, init = m2e_model(raw, seed)
    _, sp, tp, cp, ep, *_ = load_train_config(raw)
    opt = make_optimizer(model, pfc, tp)
    load_params(Path(init["checkpoint"]), model, pfc, opt)
    tpl = dataclasses.replace(tp, lengths=cp.lengths(0))
    rng = make_rng(seed, TRAIN_KEY)
    base = Baseline(tp.rl_baseline_decay, tp.rl_baseline_init)
    secs = []
    for i in range(n_steps + 1):
        mb = draw_batch(model, sp, tpl, rng)
        t0 = time.perf_counter()
        train_step(model, pfc, opt, mb, tpl, base)
        if i > 0:
            secs.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    periodic_eval(model, pfc, sp, tp, ep, seed, 0)
    return {"sec_per_step": float(np.mean(secs)), "steps": n_steps, "eval_seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the config's seeds")
    ap.add_argument("--threads", type=int, default=4, help="torch threads (the M2c runs used 4)")
    ap.add_argument("--rerun-steps", type=int, default=3)
    ap.add_argument("--start-n", type=int, default=12, help="A4 episodes per (L, D) for check c")
    ap.add_argument("--ceiling-n", type=int, default=100, help="episodes per (strategy, region, L) for check d")
    ap.add_argument("--timing-steps", type=int, default=5, help="0: skip check e")
    ap.add_argument("--skip", nargs="*", default=[], choices=list("abcde"), help="checks to skip")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(Path(args.config).read_text())
    seeds = args.seeds if args.seeds is not None else [int(s) for s in raw["seeds"]]
    run_dir = new_run_dir("v11_m2e_check")
    write_run_meta(run_dir, raw, None, extra={"config_path": args.config, "seeds": seeds, "threads": args.threads,
                                              "args": vars(args)})
    results, lines = {}, []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    ok = True
    for seed in seeds:
        r, a_ok, b_ok = {}, True, True
        if "a" not in args.skip:
            r["a"] = check_rerun(raw, seed, args.rerun_steps, run_dir / f"rerun_s{seed}")
            a_ok = not r["a"]["history_differ"] and not r["a"]["eval_differ"]
            say(f"seed {seed} a  M2c repeats ({r['a']['m2c_run']}): first {r['a']['steps']} steps, "
                f"{len(r['a']['history_keys'])} history keys, differ {r['a']['history_differ']}; step-0 evaluation "
                f"{r['a']['eval_rows']} rows, differ {r['a']['eval_differ']} ({r['a']['seconds']:.0f} s): "
                f"{'pass' if a_ok else 'FAIL'}")
        if "b" not in args.skip:
            r["b"] = b = check_cut(raw, seed)
            b_ok = (b["same_forward"] and b["a4_cmd_grad_max_cut"] == 0 and b["a4_cue_grad_max_cut"] == 0
                    and b["a4_cmd_grad_max_uncut"] > 0 and b["other_cmd_grad_max_diff"] <= 1e-14 * max(1.0, b["other_cmd_grad_max"])
                    and b["other_cue_grad_max_diff"] <= 1e-14 * max(1.0, b["other_cmd_grad_max"])
                    and b["a4_answer_to_W_cmd_cut"] == 0)
            say(f"seed {seed} b  cut ({b['a4_rows']} A4 rows of {b['B']}): same forward {b['same_forward']}; A4 "
                f"|d answer / d logits| max cut {b['a4_cmd_grad_max_cut']:.3g} / {b['a4_cue_grad_max_cut']:.3g} (cmd / cue), "
                f"uncut {b['a4_cmd_grad_max_uncut']:.3g} / {b['a4_cue_grad_max_uncut']:.3g}; other rows max diff "
                f"{b['other_cmd_grad_max_diff']:.3g} / {b['other_cue_grad_max_diff']:.3g} (max {b['other_cmd_grad_max']:.3g}); "
                f"|A4 answer -> W_cmd| uncut {b['a4_answer_to_W_cmd_uncut']:.3g}, cut {b['a4_answer_to_W_cmd_cut']:.3g}: "
                f"{'pass' if b_ok else 'FAIL'}")
        if "c" not in args.skip:
            r["c"] = c = check_start(raw, seed, args.start_n)
            for mode in ("greedy", "sampled"):
                m = c[mode]
                st = m["trajectory"]["strategy"]
                say(f"seed {seed} c  A4 start, {mode} ({c['n']} episodes): reward {m['reward']:.3f} "
                    f"(by L {', '.join(f'{L}: {v:.2f}' for L, v in sorted(m['reward_by_L'].items()))}); "
                    f"top cmd p q10/q25/q50 {', '.join(f'{x:.3f}' for x in m['cmd_top_p_quantiles'])}, top cue p "
                    f"{', '.join(f'{x:.3f}' for x in m['cue_top_p_quantiles'])}; off argmax cmd "
                    f"{m['cmd_off_argmax']:.3f} cue {m['cue_off_argmax']:.3f}, episodes with one "
                    f"{m['episodes_with_a_deviation']:.2f}; jumps {m['trajectory']['mean_n_jumps']:.2f}, steps used "
                    f"{m['trajectory']['mean_last_active']:.1f}; "
                    f"strategies {', '.join(f'{s} {st[s]:.2f}' for s in STRATEGIES)}")
        if "d" not in args.skip:
            r["d"] = d = check_ceiling(raw, seed, args.ceiling_n)
            for strategy in ("compare", "scan"):
                for region in ("train", "test"):
                    keys = [k for k in d if k.startswith(f"{strategy} {region} ")]
                    say(f"seed {seed} d  ceiling {strategy} {region}: min acc over L "
                        f"{min(d[k]['acc'] for k in keys):.3f} ({', '.join(f'{d[k]['acc']:.2f}' for k in keys)})")
        if args.timing_steps > 0 and "e" not in args.skip:
            r["e"] = e = check_timing(raw, seed, args.timing_steps)
            say(f"seed {seed} e  timing: {e['sec_per_step']:.2f} s per training step (mean of {e['steps']}), "
                f"periodic evaluation {e['eval_seconds']:.0f} s")
        ok = ok and a_ok and b_ok
        results[seed] = r
        (run_dir / "results.json").write_text(json.dumps(results, default=jsonable, indent=1))
    say("PASS: a and b on every seed" if ok else "FAIL: see above")
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
