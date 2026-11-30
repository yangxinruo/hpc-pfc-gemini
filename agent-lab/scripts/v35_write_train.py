"""Stage II-2b light feasibility training: GRUPFC 2-class write gate on L=4 RMW-Replace-Replay.

Trains a GRUPFC (pfc_write=True, noise_sigma=0.05, TOKEN_DIM_WRITE=15) warm-started from v3-M3 on fresh
resample_items L=4 RMW-Replace-Replay episodes with two-stage teacher forcing (hold force=1.0 while learning the
2-item (X, Y) cue buffer and write timing, then linear decay to 0.0) and length-invariant balanced write-gate CE.

Evaluates:
  - L4_train, L4_test_region, L4_test_items, L6_extrap, L8_extrap
  - strict & lenient replay acc, edit_slot_acc, edit_slot_old_rate, other_slots_acc
  - write recall, false_write_rate, writes/ep, RLS overwrite novelty nu_max, final_n_keys_max
  - mandatory NoWritePFC causal ablation (forcing w=0 at eval) on every split

Run from agent-lab/:
    HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs \
      .venv/bin/python -m scripts.v35_write_train --config configs/v35/write_rmw_light.json --seed 0
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import PRESETS, load_json, model_config_from_dict
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import save_checkpoint
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_rollout import gradient_pfc, losses, rollout, score
from hpcpfc_lab.tasks.route_train import _strip_docs, setup_exit1, trained_params
from hpcpfc_lab.tasks.route_write import (
    TOKEN_DIM_WRITE,
    NoWritePFC,
    init_write_pfc_from_checkpoint,
    make_write_batch,
    run_write_and_score,
)
from hpcpfc_lab.tasks.seq import make_rng

STREAM = 37


def eval_write_split(model, pfc, L: int, delay: int, region: str, items: str, n: int, batch_max: int,
                     rp: RouteParams, ctrl: ControllerParams, rng: np.random.Generator,
                     noise_seed: int, with_ablation: bool = False) -> dict:
    E_np = model.cortex.E.detach().cpu().numpy()
    acc_keys = ("episode_correct", "lenient_correct", "edit_slot_correct", "edit_slot_said_old")
    chunks_ev, chunks_nw = [], []
    other_vals, nw_other_vals = [], []
    writes_ep = []
    nu_maxs = []
    nk_maxs = []
    w_ag, w_rec, fwr = [], [], []
    w_tot_nw = 0

    left = int(n)
    ci = 0
    while left > 0:
        cur = min(left, int(batch_max))
        b = make_write_batch(L, delay, cur, rng, model.cfg.n_items, rp, region=region, items=items, E=E_np)
        mb = merge_routes([b], E_np, token_dim=TOKEN_DIM_WRITE)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(int(noise_seed) + ci * 2)
            tel, sc = run_write_and_score(model, pfc, b)
            torch.manual_seed(int(noise_seed) + ci * 2)
            ro = rollout(model, pfc, mb, labels=True, cp=ctrl)
            sc_l = score(ro, mb)
        chunks_ev.append({k: sc[k] for k in acc_keys})
        other_vals.append((sc["other_slots_acc"], cur))
        writes_ep.append(sc["n_writes"])
        if tel["write_nu_max"] is not None:
            nu_maxs.append(tel["write_nu_max"])
        if tel["final_n_keys_max"] is not None:
            nk_maxs.append(tel["final_n_keys_max"])
        if sc_l.get("w_agree") is not None:
            w_ag.append(sc_l["w_agree"])
        if sc_l.get("w_recall") is not None:
            w_rec.append(sc_l["w_recall"])
        if sc_l.get("false_write_rate") is not None:
            fwr.append(sc_l["false_write_rate"])

        if with_ablation:
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                torch.manual_seed(int(noise_seed) + ci * 2 + 1)
                tel_nw, sc_nw = run_write_and_score(model, NoWritePFC(pfc), b)
            chunks_nw.append({k: sc_nw[k] for k in acc_keys})
            nw_other_vals.append((sc_nw["other_slots_acc"], cur))
            w_tot_nw += tel_nw["write_count_total"]

        left -= cur
        ci += 1

    def pool(chunks, others):
        cat = {k: np.concatenate([c[k] for c in chunks]) for k in acc_keys}
        return {
            "acc": float(cat["episode_correct"].mean()),
            "lenient_acc": float(cat["lenient_correct"].mean()),
            "edit_acc": float(cat["edit_slot_correct"].mean()),
            "edit_old": float(cat["edit_slot_said_old"].mean()),
            "other_acc": float(sum(v * c for v, c in others) / sum(c for _, c in others)),
        }

    out = {
        "n": int(n), "L": int(L), "region": region, "items": items,
        **pool(chunks_ev, other_vals),
        "w_agree": float(np.mean(w_ag)) if w_ag else None,
        "w_recall": float(np.mean(w_rec)) if w_rec else None,
        "false_write_rate": float(np.mean(fwr)) if fwr else None,
        "writes_per_ep": float(np.concatenate(writes_ep).mean()),
        "write_nu_max": float(max(nu_maxs)) if nu_maxs else None,
        "final_n_keys_max": int(max(nk_maxs)) if nk_maxs else None,
        "expected_n_keys": int(L + 2),
    }
    if with_ablation:
        out["ablation_no_write"] = {**pool(chunks_nw, nw_other_vals), "writes_total": int(w_tot_nw)}
    return out


def main():
    p = argparse.ArgumentParser(description="Stage II-2b light feasibility training: GRUPFC write gate on L=4 RMW-Replay")
    p.add_argument("--config", default="configs/v35/write_rmw_light.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--anneal-steps", type=int, default=None)
    p.add_argument("--force-hold", type=int, default=None)
    p.add_argument("--force-decay", type=int, default=None)
    p.add_argument("--final-n", type=int, default=None)
    p.add_argument("--tag", default="v35_write_rmw_light")
    args = p.parse_args()

    raw = load_json(args.config)
    if args.max_steps is not None:
        raw["train"]["max_steps"] = int(args.max_steps)
    if args.anneal_steps is not None:
        raw["train"]["anneal_steps"] = int(args.anneal_steps)
    if args.force_hold is not None:
        raw["train"]["force_hold_steps"] = int(args.force_hold)
    if args.force_decay is not None:
        raw["train"]["force_decay_steps"] = int(args.force_decay)
    if args.final_n is not None:
        raw["eval"]["final_n"] = int(args.final_n)

    preset = raw.get("preset", "v3.5")
    cfg = model_config_from_dict({**PRESETS[preset], **_strip_docs(raw.get("model", {}))}, "write_train")
    rp = RouteParams.from_dict(raw.get("route", {}))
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
    pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_WRITE, 0)

    init_cfg = _strip_docs(raw.get("init", {}))
    init_info = None
    if init_cfg.get("runs") and str(seed) in init_cfg["runs"]:
        ck_path = runs_root() / "lab" / init_cfg["runs"][str(seed)] / "checkpoints" / init_cfg.get("checkpoint", "final.pt")
        init_info = init_write_pfc_from_checkpoint(ck_path, model, pfc, new_col_std=float(init_cfg.get("new_col_std", 0.0)))

    write_run_meta(run_dir, raw, seed=seed, extra={"counts": model_counts(model, pfc), "exit1": e1_info, "init": init_info})
    log(f"=== Stage II-2b Write-Gate Light Training (seed={seed}, run={run_dir}) ===")
    if init_info:
        log(f"init from {init_info['path']} (step {init_info['step']}), widened={init_info['widened']}, new={init_info['new']}")

    opt = torch.optim.Adam(trained_params(model, pfc), lr=float(tr["lr"]))
    rng = make_rng(seed, 40, STREAM)
    E_np = model.cortex.E.detach().cpu().numpy()

    L_tr = int(tr["L"])
    delay_tr = int(tr["delay"])
    f_hold = int(tr.get("force_hold_steps", 0))
    f_decay = int(tr.get("force_decay_steps", 0))
    max_steps = int(tr["max_steps"])
    anneal_steps = int(tr.get("anneal_steps", 0))
    anneal_scale = float(tr.get("anneal_lr_scale", 0.1))

    history = {k: [] for k in ("step", "total", "answer", "cmd", "cue", "w", "acc", "w_recall", "fwr", "grad_norm", "sec")}
    evals = []
    streak = 0
    best_acc = -1.0
    stop_reason = None
    anneal_from = None
    step_idx = 0
    t_start = time.time()

    while True:
        if step_idx % int(ev_cfg["every"]) == 0:
            t_ev = time.perf_counter()
            ev_tr = eval_write_split(
                model, pfc, L_tr, delay_tr, "train", "train", int(ev_cfg["n"]), int(ev_cfg["batch_max"]),
                rp, ctrl, make_rng(seed, 41, step_idx, 0, STREAM), seed * 100000 + step_idx * 10,
                with_ablation=True,
            )
            ev_rg = eval_write_split(
                model, pfc, L_tr, delay_tr, "test", "train", int(ev_cfg["n"]), int(ev_cfg["batch_max"]),
                rp, ctrl, make_rng(seed, 41, step_idx, 1, STREAM), seed * 100000 + step_idx * 10 + 5,
                with_ablation=False,
            )
            evals.append({"step": step_idx, "L4_train": ev_tr, "L4_test_region": ev_rg})
            if ev_tr["acc"] > best_acc:
                best_acc = ev_tr["acc"]
                save_checkpoint(ck_dir / "best.pt", step_idx, model, pfc, opt, None, None,
                                extra={"best_acc": best_acc})
            nw = ev_tr["ablation_no_write"]
            log(f"[eval step {step_idx:4d}] L4_tr={ev_tr['acc']:.3f} (edit={ev_tr['edit_acc']:.3f}, w_rec={ev_tr['w_recall']:.3f}, "
                f"fwr={ev_tr['false_write_rate']:.4f}, w/ep={ev_tr['writes_per_ep']:.2f}, nw_edit={nw['edit_acc']:.3f}/old={nw['edit_old']:.3f})  "
                f"L4_rg={ev_rg['acc']:.3f} (edit={ev_rg['edit_acc']:.3f})  ({time.perf_counter() - t_ev:.1f}s)")
            if anneal_from is None and step_idx >= f_hold + f_decay:
                if ev_tr["acc"] >= float(tr["stop_criterion"]):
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

        # Learning rate & two-stage teacher forcing
        base_lr = float(tr["lr"])
        if anneal_from is not None:
            cur_lr = base_lr * anneal_scale
        elif int(tr.get("lr_warmup", 0)) > 0:
            cur_lr = base_lr * min(1.0, (step_idx + 1) / int(tr["lr_warmup"]))
        else:
            cur_lr = base_lr
        for g in opt.param_groups:
            g["lr"] = cur_lr

        if step_idx < f_hold:
            p_force = 1.0
        elif f_decay > 0 and step_idx < f_hold + f_decay:
            p_force = 1.0 - (step_idx - f_hold) / float(f_decay)
        else:
            p_force = 0.0

        t0 = time.perf_counter()
        b = make_write_batch(L_tr, delay_tr, int(tr["batch"]), rng, cfg.n_items, rp,
                             region=tr["region"], items=tr["items"], E=E_np)
        mb = merge_routes([b], E_np, token_dim=TOKEN_DIM_WRITE)
        force = rng.random(mb.B) < p_force if p_force > 0 else None
        opt.zero_grad(set_to_none=True)
        ro = rollout(model, gradient_pfc(pfc, tr["hpc_grad"]), mb, labels=True, cp=ctrl,
                     hard=tr["hpc_grad"] == "none", force=force)
        loss = losses(ro, mb, float(tr["lambda_aux"]), cfg.activity_cost, lambda_w=float(tr["lambda_w"]))
        sc = score(ro, mb)
        loss["total"].backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(trained_params(model, pfc), float(tr["grad_clip"])))
        opt.step()
        dt_s = time.perf_counter() - t0

        history["step"].append(step_idx)
        for k in ("total", "answer", "cmd", "cue", "w"):
            history[k].append(float(loss[k].detach()))
        history["acc"].append(sc["episode_acc"])
        history["w_recall"].append(sc["w_recall"])
        history["fwr"].append(sc["false_write_rate"])
        history["grad_norm"].append(gnorm)
        history["sec"].append(dt_s)
        step_idx += 1

        if step_idx % int(run_cfg["log_every"]) == 0:
            w = slice(-int(run_cfg["log_every"]), None)
            log(f"step {step_idx:4d} (pf={p_force:.2f}, lr={cur_lr:.1e})  tot={np.mean(history['total'][w]):.3f}  "
                f"ans={np.mean(history['answer'][w]):.3f}  cmd={np.mean(history['cmd'][w]):.3f}  "
                f"cue={np.mean(history['cue'][w]):.3f}  w={np.mean(history['w'][w]):.3f}  "
                f"acc={np.mean(history['acc'][w]):.3f}  w_rec={np.mean(history['w_recall'][w]):.3f}  "
                f"fwr={np.mean(history['fwr'][w]):.4f}  |g|={np.mean(history['grad_norm'][w]):.2f}  "
                f"{np.mean(history['sec'][w]):.2f}s/st")

        if step_idx % int(run_cfg["checkpoint_every"]) == 0:
            save_checkpoint(ck_dir / "latest.pt", step_idx, model, pfc, opt, rng, None, history, evals,
                            extra={"stop_reason": stop_reason, "anneal_from": anneal_from})

    save_checkpoint(ck_dir / "final.pt", step_idx, model, pfc, opt, None, None, extra={"stop_reason": stop_reason})
    (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
    (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))
    log(f"Training finished at step {step_idx} ({stop_reason}) in {(time.time() - t_start) / 60:.1f} min")

    # Final evaluation across L=4 splits + L=6, 8 length extrapolation, all with NoWritePFC ablation
    final_specs = [
        ("L4_train", 4, "train", "train"),
        ("L4_test_region", 4, "test", "train"),
        ("L4_test_items", 4, "train", "test"),
        ("L6_extrap", 6, "train", "train"),
        ("L8_extrap", 8, "train", "train"),
    ]
    final_out = {}
    fn = int(ev_cfg["final_n"])
    for si, (tag, L, reg, it) in enumerate(final_specs):
        res = eval_write_split(
            model, pfc, L, delay_tr, reg, it, fn, int(ev_cfg["batch_max"]),
            rp, ctrl, make_rng(seed, 42, si, STREAM), seed * 10000 + 900 + si * 20,
            with_ablation=True,
        )
        final_out[tag] = res
        nw = res["ablation_no_write"]
        log(f"[FINAL {tag:14s}] acc={res['acc']:.3f} (len={res['lenient_acc']:.3f})  "
            f"edit={res['edit_acc']:.3f} (old={res['edit_old']:.3f})  other={res['other_acc']:.3f}  "
            f"w_rec={res['w_recall']:.3f}  fwr={res['false_write_rate']:.4f}  w/ep={res['writes_per_ep']:.2f}  "
            f"nu_max={res['write_nu_max']}  n_keys={res['final_n_keys_max']}/{res['expected_n_keys']}")
        log(f"    -> NoWritePFC     : acc={nw['acc']:.3f}  edit={nw['edit_acc']:.3f} (old={nw['edit_old']:.3f})  "
            f"other={nw['other_acc']:.3f}  writes={nw['writes_total']}")

    summary = {"seed": seed, "step": step_idx, "stop_reason": stop_reason,
               "minutes": round((time.time() - t_start) / 60, 2), "final": final_out}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=jsonable))
    log(f"Saved summary to {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
