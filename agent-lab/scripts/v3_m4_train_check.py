"""v3-M4: checks before training B1, B3, B4 (hpcpfc_lab.tasks.route_space_train). No training run; check "overfit"
takes optimizer steps on one small fixed batch.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m4_train_check --config configs/v3/m4_train_x32_all.json
    .venv/bin/python -m scripts.v3_m4_train_check --config configs/v3/m4_train_x32_all.json --checks same grad

    same      per seed of the config: the v3-M3 checkpoint in its own PFC and in the widened PFC (three more token
              inputs, 28 more answer classes), both with the checkpoint's own P_r, on the same episodes of the six
              old rules in both regions with the same noise. Expected: the same executed commands, cues and answers
              on every step, hence the same episodes right; item logits equal to rounding (the new token inputs
              start at zero and the new answer head does not touch the item logits).
    grad      seed 0, the config's exit 1, one training batch of every trained rule. Expected: with every episode
              executing the controller's labels (teacher forcing, so that every label of every rule occurs), every
              trained parameter has a non-zero gradient and the frozen P_r has none. Also reported: PFC's own run
              on the same batch, where the new rules' answers are labelled only once PFC makes their jumps (so the
              new answer head may have no gradient yet).
    overfit   seed 0, the config's exit 1: optimizer steps on one fixed batch of the new rules (PFC's own choices in
              the forward pass, noise on, Adam at the training learning rate without warm-up). Expected: the batch
              is learned: strict episode accuracy of every new rule at least 0.95 over the last 50 steps.

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_m4_train_check/ with run_meta.json, log.txt and results.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks import route_space_train as st
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route import RULES
from hpcpfc_lab.tasks.route_mixed import merge_routes, route_combos, sample_route_groups
from hpcpfc_lab.tasks.route_rollout import gradient_pfc, loss_masks, losses, rollout, score
from hpcpfc_lab.tasks.route_space import SPACE_RULES, TOKEN_DIM_SPACE
from hpcpfc_lab.tasks.route_train import make_optimizer, make_route_pfc, setup_exit1, train_step, trained_params
from hpcpfc_lab.tasks.seq import make_rng

CHECKS = ("same", "grad", "overfit")
KEY = 90


def rule_of(mb) -> np.ndarray:
    return np.concatenate([[g.rule] * g.B for g in mb.groups])


def check_same(c, seed: int, n: int, log) -> dict:
    """The checkpoint in its own PFC and in the widened one on the same old-rule episodes (module docstring)."""
    model = build_model(c.model, seed)
    path = st.init_checkpoint(c, seed)
    old = make_route_pfc(model, seed)
    load_params(path, model, old)                      # also the checkpoint's own P_r
    new = st.make_space_pfc(model, c.route, seed)
    info = st.init_from_m3(path, model, new)
    E = model.cortex.E.detach().cpu().numpy()
    combos = route_combos(RULES, c.train.lengths, c.route)
    out = {"seed": seed, "checkpoint": str(path), "step": info["step"], "n": 0, "same_episodes": 0, "correct_old": 0,
           "correct_new": 0, "same_steps": True, "max_logit_diff": 0.0}
    for ri, region in enumerate(c.route.regions):
        groups = sample_route_groups(make_rng(seed, KEY, 0, ri), combos, n, model.cfg.n_items, c.route, region,
                                     c.train.items, E, c.train.k_range)
        with torch.no_grad():
            torch.manual_seed(1000 + seed)
            mb = merge_routes(groups, E)
            a = rollout(model, old, mb, labels=True, cp=c.controller)
            torch.manual_seed(1000 + seed)
            b = rollout(model, new, merge_routes(groups, E, TOKEN_DIM_SPACE), labels=True, cp=c.controller)
        ok_a, ok_b = score(a, mb)["episode_correct"], score(b, mb)["episode_correct"]
        out["n"] += mb.B
        out["same_episodes"] += int((ok_a == ok_b).sum())
        out["correct_old"] += int(ok_a.sum())
        out["correct_new"] += int(ok_b.sum())
        out["same_steps"] &= bool(np.array_equal(a.cmd, b.cmd) and np.array_equal(a.cue, b.cue)
                                  and np.array_equal(a.pred, b.pred))
        out["max_logit_diff"] = max(out["max_logit_diff"], float((a.y - b.y).abs().max()))
    out["pass"] = bool(out["same_episodes"] == out["n"] and out["same_steps"] and out["max_logit_diff"] < 1e-6)
    log(f"same, seed {seed} (step {out['step']}): {out['same_episodes']} of {out['n']} episodes with the same outcome; "
        f"right {out['correct_old']} (own PFC) / {out['correct_new']} (widened); every step the same: "
        f"{out['same_steps']}; largest item-logit difference {out['max_logit_diff']:.1e}; "
        f"{'ok' if out['pass'] else 'FAILED'}")
    return out


def start(c, seed: int):
    """The model and the widened PFC as a training run starts them (the config's exit 1)."""
    model = build_model(c.model, seed)
    pfc = st.make_space_pfc(model, c.route, seed)
    st.init_from_m3(st.init_checkpoint(c, seed), model, pfc)
    exit1 = setup_exit1(model, c.exit1, seed)
    return model, pfc, exit1


def check_grad(c, seed: int, log) -> dict:
    model, pfc, exit1 = start(c, seed)
    mb = st.draw_batch(model, c, make_rng(seed, KEY, 1))
    rules = rule_of(mb)
    new_rules = [r for r in c.train.rules if r in SPACE_RULES]
    out = {"seed": seed, "batch": mb.B, "exit1_rms": exit1["rms_r"],
           "episodes": {r: int((rules == r).sum()) for r in c.train.rules}}
    for name, force in (("forced", np.ones(mb.B, dtype=bool)), ("own", None)):
        for p in trained_params(model, pfc):
            p.grad = None
        torch.manual_seed(2000 + seed)
        ro = rollout(model, gradient_pfc(pfc, c.train.hpc_grad), mb, labels=True, cp=c.controller, force=force)
        ls = losses(ro, mb, c.train.lambda_aux, model.cfg.activity_cost)
        ls["total"].backward()
        norms = {n: (0.0 if p.grad is None else float(p.grad.norm())) for n, p in pfc.named_parameters()}
        labelled = loss_masks(ro, mb)["answer"].any(axis=0)
        out[name] = {"losses": {k: float(v.detach()) for k, v in ls.items()}, "grad_norm": norms,
                     "zero_grad": sorted(n for n, v in norms.items() if v == 0.0),
                     "episode_acc": score(ro, mb)["episode_acc"],
                     "answer_labelled": {r: float(labelled[rules == r].mean()) for r in new_rules if (rules == r).any()}}
        log(f"grad, {name}: total loss {out[name]['losses']['total']:.3f} (answer {out[name]['losses']['answer']:.3f}, "
            f"cmd {out[name]['losses']['cmd']:.3f}, cue {out[name]['losses']['cue']:.3f}); parameters without "
            f"gradient: {out[name]['zero_grad'] or 'none'}; new-rule episodes with a labelled answer: "
            f"{out[name]['answer_labelled']}")
    out["exit1_requires_grad"] = bool(model.exit1.weight.requires_grad)
    out["exit1_grad"] = None if model.exit1.weight.grad is None else float(model.exit1.weight.grad.norm())
    out["pass"] = bool(not out["forced"]["zero_grad"] and not out["exit1_requires_grad"] and out["exit1_grad"] is None)
    log(f"grad: exit 1 trained: {out['exit1_requires_grad']}, its gradient: {out['exit1_grad']}; "
        f"{'ok' if out['pass'] else 'FAILED'}")
    return out


def check_overfit(c, seed: int, steps: int, batch: int, log) -> dict:
    model, pfc, _ = start(c, seed)
    new_rules = [r for r in c.train.rules if r in SPACE_RULES]
    E = model.cortex.E.detach().cpu().numpy()
    groups = sample_route_groups(make_rng(seed, KEY, 2), route_combos(new_rules, (2, 4, 8), c.route, c.space), batch,
                                 model.cfg.n_items, c.route, c.train.region, c.train.items, E, None, c.space)
    mb = merge_routes(groups, E, TOKEN_DIM_SPACE)
    rules = rule_of(mb)
    tp = dataclasses.replace(c.train, lr_warmup=0)
    opt = make_optimizer(model, pfc, tp)
    torch.manual_seed(3000 + seed)
    hist = {"total": [], "answer": [], "cmd": [], "cue": [], "acc": {r: [] for r in new_rules}}
    t0 = time.time()
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        ro = rollout(model, gradient_pfc(pfc, tp.hpc_grad), mb, labels=True, cp=c.controller)
        ls = losses(ro, mb, tp.lambda_aux, model.cfg.activity_cost)
        ok = score(ro, mb)["episode_correct"]
        ls["total"].backward()
        torch.nn.utils.clip_grad_norm_(trained_params(model, pfc), tp.grad_clip)
        opt.step()
        for k in ("total", "answer", "cmd", "cue"):
            hist[k].append(float(ls[k].detach()))
        for r in new_rules:
            hist["acc"][r].append(float(ok[rules == r].mean()))
        if (s + 1) % 50 == 0:
            log(f"overfit step {s + 1:5d}: total {np.mean(hist['total'][-50:]):.4f}, answer "
                f"{np.mean(hist['answer'][-50:]):.4f}, cmd {np.mean(hist['cmd'][-50:]):.4f}, cue "
                f"{np.mean(hist['cue'][-50:]):.4f}; strict accuracy "
                + ", ".join(f"{r} {np.mean(hist['acc'][r][-50:]):.3f}" for r in new_rules)
                + f" ({(time.time() - t0) / (s + 1):.2f} s/step)")
            if all(np.mean(hist["acc"][r][-50:]) >= 0.995 for r in new_rules) and s + 1 >= 100:
                break
    last = {r: float(np.mean(hist["acc"][r][-50:])) for r in new_rules}
    out = {"seed": seed, "batch": mb.B, "episodes": {r: int((rules == r).sum()) for r in new_rules},
           "steps": len(hist["total"]), "last50": last, "history": hist, "pass": bool(min(last.values()) >= 0.95)}
    log(f"overfit: {out['steps']} steps on {mb.B} fixed episodes {out['episodes']}; strict accuracy over the last 50 "
        f"steps {last}; {'ok' if out['pass'] else 'FAILED'}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checks", nargs="*", default=list(CHECKS), choices=list(CHECKS))
    ap.add_argument("--same-n", type=int, default=720, help="episodes per region and seed of check 'same'")
    ap.add_argument("--overfit-steps", type=int, default=1500)
    ap.add_argument("--overfit-batch", type=int, default=48)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_m4_train_check")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(open(args.config).read())
    c = st.load_space_train_config(raw)
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, c.seeds, extra={"config_path": args.config, "checks": args.checks})
    log_file = (run_dir / "log.txt").open("a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    res = {}

    def save():
        (run_dir / "results.json").write_text(json.dumps(res, default=jsonable))

    if "same" in args.checks:
        res["same"] = [check_same(c, s, args.same_n, log) for s in c.seeds]
        save()
    if "grad" in args.checks:
        res["grad"] = check_grad(c, c.seeds[0], log)
        save()
    if "overfit" in args.checks:
        res["overfit"] = check_overfit(c, c.seeds[0], args.overfit_steps, args.overfit_batch, log)
        save()
    verdict = {k: (all(x["pass"] for x in v) if isinstance(v, list) else v["pass"]) for k, v in res.items()}
    res["pass"] = verdict
    save()
    log(f"checks: {verdict}")
    log(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
