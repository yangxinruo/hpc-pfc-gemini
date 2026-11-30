"""Light feasibility training for Stage II-2a extension: active PFC -> CA1 context selection.

Trains a GRUPFC (context_source='pfc', blank_strict=True, TOKEN_DIM_ACTIVE_CTX=17) warm-started from v3-M3
(with ctx_col_std symmetry breaking on [req_E1, req_E2]) on fresh two-environment A2 / B0(any,this) / B2(any,this)
episodes where StepInput.env NEVER receives e_q during delay or query.

Evaluates:
  - train, test_env (unseen 16..31), test_region, test_items across L in {2, 4, 6, 8}
  - per-site-class accuracy (shared, own_only, other_only, empty) and B2 diff_scope
  - causal controls on test_env (fixed_e2 and flip E1 <-> E2)
  - optional 100-step retention check with lambda_ctx = 0.0 (pure answer gradient through gamma_eff)

Run from agent-lab/:
    HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs \
      .venv/bin/python -m scripts.v35_active_ctx_train --config configs/v35/active_ctx_light.json --seed 0
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import PRESETS, load_json, model_config_from_dict
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import save_checkpoint, spread
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_active_context import (
    TOKEN_DIM_ACTIVE_CTX,
    OverrideCtxPFC,
    init_active_ctx_from_checkpoint,
    make_active_context_batch,
)
from hpcpfc_lab.tasks.route_context import CONTEXT_RULES, SCOPES, SITE_CLASSES, ContextParams
from hpcpfc_lab.tasks.route_context_train import context_combos, rule_scope_pairs
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch, merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_rollout import gradient_pfc, loss_masks, losses, rollout, score
from hpcpfc_lab.tasks.route_train import _strip_docs, delay_of, n_delays, setup_exit1, trained_params
from hpcpfc_lab.tasks.seq import make_rng

STREAM = 36


def draw_active_batch(model, raw_train: dict, rp: RouteParams, cp: ContextParams,
                      rng: np.random.Generator) -> RouteMixedBatch:
    combos = context_combos(tuple(raw_train["rules"]), tuple(raw_train["scopes"]),
                            tuple(raw_train["lengths"]), rp)
    counts = np.bincount(rng.integers(len(combos), size=int(raw_train["batch"])), minlength=len(combos))
    E_np = model.cortex.E.detach().cpu().numpy()
    groups = []
    for (rule, sc, L, delay), n in zip(combos, counts):
        if n == 0:
            continue
        n_diff = None
        if rule == "B2":
            want = cp.b2_diff_scope_frac * n
            n_diff = int(np.floor(want)) + int(rng.random() < want - np.floor(want))
        groups.append(make_active_context_batch(
            rule, L, delay, int(n), rng, model.cfg.n_items, rp, cp,
            region=raw_train["region"], items=raw_train["items"], env_set=raw_train["env_set"],
            scope=sc, E=E_np, n_diff=n_diff,
        ))
    return merge_routes(groups, E_np, token_dim=TOKEN_DIM_ACTIVE_CTX)


def eval_split(model, pfc, rules: tuple, scopes: tuple, lengths: tuple, split_spec: dict,
               rp: RouteParams, cp: ContextParams, ctrl: ControllerParams, counts: list[int],
               batch_max: int, rng: np.random.Generator, noise_seed: int) -> list[dict]:
    E_np = model.cortex.E.detach().cpu().numpy()
    lo, hi = rp.item_sets[split_spec["items"]]
    pairs = rule_scope_pairs(rules, scopes)
    conds = []
    for L in lengths:
        if hi - lo < 2 * L:
            continue
        for rule, sc in pairs:
            conds.append({"L": int(L), "rule": rule, "scope": sc})
    groups = []
    for ci, cond in enumerate(conds):
        for di, n in enumerate(counts):
            left = int(n)
            delay = delay_of(rp, cond["rule"], di)
            while left > 0:
                b = make_active_context_batch(
                    cond["rule"], cond["L"], delay, min(left, batch_max), rng, model.cfg.n_items,
                    rp, cp, region=split_spec["region"], items=split_spec["items"],
                    env_set=split_spec["env_set"], scope=cond["scope"], E=E_np,
                )
                groups.append((ci, di, delay, b))
                left -= b.B
    groups.sort(key=lambda g: g[3].T)
    packs, pack, size = [], [], 0
    for g in groups:
        if size + g[3].B > batch_max and pack:
            packs.append(pack)
            pack, size = [], 0
        pack.append(g)
        size += g[3].B
    if pack:
        packs.append(pack)

    acc = {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(noise_seed))
        for pack in packs:
            mb = merge_routes([g[3] for g in pack], E_np, token_dim=TOKEN_DIM_ACTIVE_CTX)
            ro = rollout(model, pfc, mb, labels=True, cp=ctrl)
            sc = score(ro, mb)
            m_cmd = loss_masks(ro, mb)["cmd"]
            m_ctx = loss_masks(ro, mb)["ctx"]
            own_ctx = ro.ctx_logits.argmax(dim=-1).cpu().numpy()
            ctx_ok = ((own_ctx == ro.lab_ctx) & m_ctx).sum(axis=0)
            ctx_tot = m_ctx.sum(axis=0)
            cmd_ok = ((ro.cmd == ro.lab_cmd) & m_cmd).sum(axis=0)
            cmd_tot = m_cmd.sum(axis=0)
            for (ci, di, delay, b), sl in zip(pack, mb.slices):
                row = acc.setdefault((ci, di), {
                    "delay": delay, "n": 0, "correct": 0, "ctx_ok": 0, "ctx_tot": 0,
                    "cmd_ok": 0, "cmd_tot": 0, "n_diff": 0, "correct_diff": 0,
                    "n_e1": 0, "correct_e1": 0, "n_e2": 0, "correct_e2": 0,
                    "n_e1_sh": 0, "correct_e1_sh": 0,
                    **{f"n_{c}": 0 for c in SITE_CLASSES},
                    **{f"correct_{c}": 0 for c in SITE_CLASSES},
                })
                ok = sc["episode_correct"][sl]
                e1 = ~b.query_is_e2
                sh = b.site_class == SITE_CLASSES.index("shared")
                row["n"] += b.B
                row["correct"] += int(ok.sum())
                row["ctx_ok"] += int(ctx_ok[sl].sum())
                row["ctx_tot"] += int(ctx_tot[sl].sum())
                row["cmd_ok"] += int(cmd_ok[sl].sum())
                row["cmd_tot"] += int(cmd_tot[sl].sum())
                row["n_e1"] += int(e1.sum())
                row["correct_e1"] += int(ok[e1].sum())
                row["n_e2"] += int((~e1).sum())
                row["correct_e2"] += int(ok[~e1].sum())
                row["n_e1_sh"] += int((e1 & sh).sum())
                row["correct_e1_sh"] += int(ok[e1 & sh].sum())
                for ci_s, cname in enumerate(SITE_CLASSES):
                    cm = b.site_class == ci_s
                    row[f"n_{cname}"] += int(cm.sum())
                    row[f"correct_{cname}"] += int(ok[cm].sum())
                if b.rule == "B2":
                    row["n_diff"] += int(b.diff_scope.sum())
                    row["correct_diff"] += int(ok[b.diff_scope].sum())

    rows = []
    for (ci, di), r in sorted(acc.items()):
        cond = conds[ci]
        rows.append({
            **cond, "delay": r["delay"], "n": r["n"], "correct": r["correct"],
            "acc": r["correct"] / max(r["n"], 1),
            "ctx_agree": r["ctx_ok"] / max(r["ctx_tot"], 1),
            "cmd_agree": r["cmd_ok"] / max(r["cmd_tot"], 1),
            "n_e1": r["n_e1"], "correct_e1": r["correct_e1"],
            "n_e2": r["n_e2"], "correct_e2": r["correct_e2"],
            "n_e1_sh": r["n_e1_sh"], "correct_e1_sh": r["correct_e1_sh"],
            "n_diff": r["n_diff"], "correct_diff": r["correct_diff"],
            **{f"n_{c}": r[f"n_{c}"] for c in SITE_CLASSES},
            **{f"correct_{c}": r[f"correct_{c}"] for c in SITE_CLASSES},
        })
    return rows


def summarize_rows(rows: list[dict], train_lengths: tuple | None = None) -> dict:
    by_cell = {}
    for r in rows:
        k = (r["rule"], r["scope"], r["L"])
        t = by_cell.setdefault(k, [0, 0])
        t[0] += r["correct"]
        t[1] += r["n"]
    cell_acc = {f"{r}({s})_L{L}": c / n for (r, s, L), (c, n) in sorted(by_cell.items()) if n > 0}
    tot_c = sum(r["correct"] for r in rows)
    tot_n = sum(r["n"] for r in rows)
    e1_c = sum(r["correct_e1"] for r in rows)
    e1_n = sum(r["n_e1"] for r in rows)
    e2_c = sum(r["correct_e2"] for r in rows)
    e2_n = sum(r["n_e2"] for r in rows)
    sh_c = sum(r["correct_e1_sh"] for r in rows)
    sh_n = sum(r["n_e1_sh"] for r in rows)
    diff_c = sum(r["correct_diff"] for r in rows)
    diff_n = sum(r["n_diff"] for r in rows)
    ctx_a = float(np.mean([r["ctx_agree"] for r in rows])) if rows else 0.0
    train_cells = [c / n for (r, s, L), (c, n) in by_cell.items()
                   if n > 0 and (train_lengths is None or L in train_lengths)]
    return {
        "overall": tot_c / max(tot_n, 1),
        "min_cell": min(train_cells) if train_cells else 0.0,
        "ctx_agree": ctx_a,
        "e1": e1_c / max(e1_n, 1),
        "e2": e2_c / max(e2_n, 1),
        "e1_shared": sh_c / max(sh_n, 1) if sh_n > 0 else None,
        "b2_diff_scope": diff_c / max(diff_n, 1) if diff_n > 0 else None,
        "cells": cell_acc,
    }


def main():
    p = argparse.ArgumentParser(description="Stage II-2a extension: active PFC -> CA1 context light training")
    p.add_argument("--config", default="configs/v35/active_ctx_light.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--anneal-steps", type=int, default=None)
    p.add_argument("--final-n", type=int, default=None)
    p.add_argument("--ret-steps", type=int, default=None)
    p.add_argument("--tag", default="v35_active_ctx_light")
    args = p.parse_args()

    raw = load_json(args.config)
    if args.max_steps is not None:
        raw["train"]["max_steps"] = int(args.max_steps)
    if args.anneal_steps is not None:
        raw["train"]["anneal_steps"] = int(args.anneal_steps)
    if args.final_n is not None:
        raw["eval"]["final_n"] = int(args.final_n)
    if args.ret_steps is not None:
        raw["train"]["retention_zero_ctx_steps"] = int(args.ret_steps)

    preset = raw.get("preset", "v3.5")
    cfg = model_config_from_dict({**PRESETS[preset], **_strip_docs(raw.get("model", {}))}, "active_ctx_train")
    rp = RouteParams.from_dict(raw.get("route", {}))
    cp = ContextParams.from_dict(raw.get("context", {}))
    ctrl = ControllerParams.from_dict(raw.get("controller", {}))
    tr, ev_cfg, run_cfg = raw["train"], raw["eval"], raw["run"]
    seed = int(args.seed)

    run_dir = new_run_dir(f"{args.tag}_s{seed}", "lab")
    ck_dir = run_dir / "checkpoints"
    log_path = run_dir / "train.log"

    def log(msg: str):
        print(msg, flush=True)
        with log_path.open("a") as f:
            f.write(msg + "\n")

    model = build_model(cfg, seed)
    e1_info = setup_exit1(model, _strip_docs(raw.get("exit1", {})), seed)
    torch.manual_seed(seed)
    pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_ACTIVE_CTX, 0)

    init_cfg = _strip_docs(raw.get("init", {}))
    init_info = None
    if init_cfg.get("runs") and str(seed) in init_cfg["runs"]:
        ck_path = runs_root() / "lab" / init_cfg["runs"][str(seed)] / "checkpoints" / init_cfg.get("checkpoint", "final.pt")
        init_info = init_active_ctx_from_checkpoint(ck_path, model, pfc, ctx_col_std=float(init_cfg.get("ctx_col_std", 0.0)))

    write_run_meta(run_dir, raw, seed=seed, extra={"counts": model_counts(model, pfc), "exit1": e1_info, "init": init_info})
    log(f"=== Active Context Light Training (seed={seed}, run={run_dir}) ===")
    if init_info:
        log(f"init from {init_info['path']} (step {init_info['step']}), widened={init_info['widened']}, new={init_info['new']}")

    opt = torch.optim.Adam(trained_params(model, pfc), lr=float(tr["lr"]))
    rng = make_rng(seed, 40, STREAM)
    rules, scopes = tuple(tr["rules"]), tuple(tr["scopes"])
    train_lengths = tuple(int(L) for L in tr["lengths"])
    per_lengths = tuple(int(L) for L in ev_cfg["periodic_lengths"])
    final_lengths = tuple(int(L) for L in ev_cfg["lengths"])

    splits = {
        "train": {"region": "train", "items": "train", "env_set": "train"},
        "test_env": {"region": "train", "items": "train", "env_set": "test"},
        "test_region": {"region": "test", "items": "train", "env_set": "train"},
        "test_items": {"region": "train", "items": "test", "env_set": "train"},
    }

    history = {k: [] for k in ("step", "total", "answer", "cmd", "cue", "ctx", "acc", "ctx_agree", "cmd_agree", "grad_norm", "sec")}
    evals = []
    streak = 0
    stop_reason = None
    anneal_from = None
    anneal_steps = int(tr.get("anneal_steps", 0))
    anneal_scale = float(tr.get("anneal_lr_scale", 0.1))
    max_steps = int(tr["max_steps"])
    step_idx = 0
    t_start = time.time()

    while True:
        if step_idx % int(ev_cfg["every"]) == 0:
            t_ev = time.perf_counter()
            ev_rec = {"step": step_idx, "splits": {}}
            for sp_name in ("train", "test_env"):
                rows = eval_split(
                    model, pfc, rules, scopes, per_lengths, splits[sp_name], rp, cp, ctrl,
                    spread(int(ev_cfg["n"]), range(n_delays(rp))), int(ev_cfg["batch_max"]),
                    make_rng(seed, 41, step_idx, 0 if sp_name == "train" else 1, STREAM),
                    seed * 100000 + step_idx * 10 + (0 if sp_name == "train" else 1),
                )
                ev_rec["splits"][sp_name] = summarize_rows(rows, train_lengths)
            evals.append(ev_rec)
            tr_s, te_s = ev_rec["splits"]["train"], ev_rec["splits"]["test_env"]
            log(f"[eval step {step_idx:4d}] train={tr_s['overall']:.3f} (min={tr_s['min_cell']:.3f}, ctx={tr_s['ctx_agree']:.3f}, E1sh={tr_s['e1_shared']})  "
                f"test_env={te_s['overall']:.3f} (min={te_s['min_cell']:.3f}, ctx={te_s['ctx_agree']:.3f}, E1sh={te_s['e1_shared']})  "
                f"({time.perf_counter() - t_ev:.1f}s)")
            if anneal_from is None and step_idx >= int(tr.get("force_steps", 0)):
                if tr_s["min_cell"] >= float(tr["stop_criterion"]):
                    streak += 1
                else:
                    streak = 0
                if streak >= int(tr["stop_patience"]):
                    stop_reason = "passed"
                    if anneal_steps > 0:
                        anneal_from = step_idx
                        log(f"stop criterion passed at step {step_idx}; annealing {anneal_steps} steps at lr*{anneal_scale}")
                    else:
                        break

        if anneal_from is None and step_idx >= max_steps:
            stop_reason = "max_steps"
            if anneal_steps > 0:
                anneal_from = step_idx
                log(f"reached max_steps={max_steps}; annealing {anneal_steps} steps at lr*{anneal_scale}")
            else:
                break
        if anneal_from is not None and step_idx >= anneal_from + anneal_steps:
            stop_reason = f"{stop_reason}+anneal"
            break

        # Learning rate & teacher forcing
        base_lr = float(tr["lr"])
        if anneal_from is not None:
            cur_lr = base_lr * anneal_scale
        elif int(tr.get("lr_warmup", 0)) > 0:
            cur_lr = base_lr * min(1.0, (step_idx + 1) / int(tr["lr_warmup"]))
        else:
            cur_lr = base_lr
        for g in opt.param_groups:
            g["lr"] = cur_lr

        f_steps = int(tr.get("force_steps", 0))
        p_force = float(tr.get("force_start", 1.0)) * max(0.0, 1.0 - step_idx / f_steps) if f_steps > 0 else 0.0

        t0 = time.perf_counter()
        mb = draw_active_batch(model, tr, rp, cp, rng)
        force = rng.random(mb.B) < p_force if p_force > 0 else None
        opt.zero_grad(set_to_none=True)
        ro = rollout(model, gradient_pfc(pfc, tr["hpc_grad"]), mb, labels=True, cp=ctrl,
                     hard=tr["hpc_grad"] == "none", force=force)
        loss = losses(ro, mb, float(tr["lambda_aux"]), cfg.activity_cost, lambda_ctx=float(tr["lambda_ctx"]))
        sc = score(ro, mb)
        loss["total"].backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(trained_params(model, pfc), float(tr["grad_clip"])))
        opt.step()
        dt_s = time.perf_counter() - t0

        history["step"].append(step_idx)
        for k in ("total", "answer", "cmd", "cue", "ctx"):
            history[k].append(float(loss[k].detach()))
        history["acc"].append(sc["episode_acc"])
        history["ctx_agree"].append(sc["ctx_agree"])
        history["cmd_agree"].append(sc["cmd_agree"])
        history["grad_norm"].append(gnorm)
        history["sec"].append(dt_s)
        step_idx += 1

        if step_idx % int(run_cfg["log_every"]) == 0:
            w = slice(-int(run_cfg["log_every"]), None)
            log(f"step {step_idx:4d} (pf={p_force:.2f}, lr={cur_lr:.1e})  tot={np.mean(history['total'][w]):.3f}  "
                f"ans={np.mean(history['answer'][w]):.3f}  cmd={np.mean(history['cmd'][w]):.3f}  "
                f"cue={np.mean(history['cue'][w]):.3f}  ctx={np.mean(history['ctx'][w]):.3f}  "
                f"acc={np.mean(history['acc'][w]):.3f}  ctx_ag={np.mean(history['ctx_agree'][w]):.3f}  "
                f"|g|={np.mean(history['grad_norm'][w]):.2f}  {np.mean(history['sec'][w]):.2f}s/st")

        if step_idx % int(run_cfg["checkpoint_every"]) == 0:
            save_checkpoint(ck_dir / "latest.pt", step_idx, model, pfc, opt, rng, None, history, evals,
                            extra={"stop_reason": stop_reason, "anneal_from": anneal_from})

    save_checkpoint(ck_dir / "final.pt", step_idx, model, pfc, opt, None, None, extra={"stop_reason": stop_reason})
    (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
    (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))
    log(f"Training finished at step {step_idx} ({stop_reason}) in {(time.time() - t_start) / 60:.1f} min")

    # Final evaluation across all splits + causal controls on test_env
    final_out = {"splits": {}, "causal_test_env": {}}
    fn = int(ev_cfg["final_n"])
    for si, (sp_name, sp_spec) in enumerate(splits.items()):
        rows = eval_split(
            model, pfc, rules, scopes, final_lengths, sp_spec, rp, cp, ctrl,
            [fn] * n_delays(rp), int(ev_cfg["batch_max"]),
            make_rng(seed, 42, si, STREAM), seed * 10000 + 900 + si,
        )
        sm = summarize_rows(rows, train_lengths)
        final_out["splits"][sp_name] = sm
        log(f"[FINAL {sp_name:11s}] overall={sm['overall']:.3f}  min_trL={sm['min_cell']:.3f}  "
            f"ctx={sm['ctx_agree']:.3f}  E1={sm['e1']:.3f}  E2={sm['e2']:.3f}  "
            f"E1_sh={sm['e1_shared']}  B2_diff={sm['b2_diff_scope']}")
        for ck, cv in sm["cells"].items():
            log(f"    {ck:18s}: {cv:.3f}")

    # Causal controls on unseen test_env (L=4, 6)
    for mode in ("normal", "fixed_e2", "flip"):
        ev_pfc = pfc if mode == "normal" else OverrideCtxPFC(pfc, mode=mode)
        rows = eval_split(
            model, ev_pfc, rules, scopes, (4, 6), splits["test_env"], rp, cp, ctrl,
            [fn] * n_delays(rp), int(ev_cfg["batch_max"]),
            make_rng(seed, 43, 0, STREAM), seed * 10000 + 950,
        )
        sm = summarize_rows(rows, (4, 6))
        final_out["causal_test_env"][mode] = sm
        log(f"[CAUSAL test_env {mode:8s}] overall={sm['overall']:.3f}  E1={sm['e1']:.3f}  E2={sm['e2']:.3f}  "
            f"E1_sh={sm['e1_shared']}  B2_diff={sm['b2_diff_scope']}")

    # Bonus retention check: 100 steps with lambda_ctx=0.0 (pure answer gradient through gamma_eff!)
    ret_steps = int(tr.get("retention_zero_ctx_steps", 0))
    if ret_steps > 0:
        log(f"\n[RETENTION] Running {ret_steps} steps with lambda_ctx=0.0 (pure answer grad for W_ctx)...")
        pfc_ret = copy.deepcopy(pfc)
        opt_ret = torch.optim.Adam(trained_params(model, pfc_ret), lr=float(tr["lr"]) * anneal_scale)
        rng_ret = make_rng(seed, 44, STREAM)
        for _ in range(ret_steps):
            mb = draw_active_batch(model, tr, rp, cp, rng_ret)
            opt_ret.zero_grad(set_to_none=True)
            ro = rollout(model, gradient_pfc(pfc_ret, tr["hpc_grad"]), mb, labels=True, cp=ctrl)
            loss = losses(ro, mb, float(tr["lambda_aux"]), cfg.activity_cost, lambda_ctx=0.0)
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(trained_params(model, pfc_ret), float(tr["grad_clip"]))
            opt_ret.step()
        rows_ret = eval_split(
            model, pfc_ret, rules, scopes, (4, 6), splits["test_env"], rp, cp, ctrl,
            [fn] * n_delays(rp), int(ev_cfg["batch_max"]),
            make_rng(seed, 43, 0, STREAM), seed * 10000 + 950,
        )
        sm_ret = summarize_rows(rows_ret, (4, 6))
        final_out["retention_zero_ctx_test_env"] = sm_ret
        log(f"[RETENTION zero_ctx test_env] overall={sm_ret['overall']:.3f}  ctx={sm_ret['ctx_agree']:.3f}  "
            f"E1={sm_ret['e1']:.3f}  E2={sm_ret['e2']:.3f}  E1_sh={sm_ret['e1_shared']}")

    summary = {"seed": seed, "step": step_idx, "stop_reason": stop_reason,
               "minutes": round((time.time() - t_start) / 60, 2), "final": final_out}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=jsonable))
    log(f"Saved summary to {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
