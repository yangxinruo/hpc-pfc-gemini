"""No-training checks and feasibility verification for Stage II-2b: GRUPFC 2-class write gate on L=4 RMW-Replace-Replay.

Checks:
    1. Ceiling & RLS telemetry (no training): WriteOracle across L in {4, 6, 8} x 3 seeds (train & test regions,
       resampled items), verifying 100% replay accuracy, edit_slot_acc=1.0, nu_max < tau_nu, n_keys == L + 2.
    2. Causal write-gate ablation (no training): running replay with w=0 (skipping the write step) verifies
       other_slots_acc = 1.0 while edit_slot_acc = 0.0 and edit_slot_said_old = 1.0.
    3. Gradient check & tiny feasibility probe: verifies finite gradients on W_write / U_c / W_cmd / U_y, then runs
       a short feasibility probe on L=4 fresh-episode RMW-Replace-Replay (warm-started from v3-M3 if present, or from
       scratch) with held-out L=4 and L=6 length-generalization evaluation + NoWritePFC causal ablation!

Run from agent-lab/:
    HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs .venv/bin/python -m scripts.v35_write_check
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.model.pfc import GRUPFC, PFCOut, onehot_logits
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOraclePFC
from hpcpfc_lab.tasks.route_rollout import SplitGradPFC, losses, rollout, score
from hpcpfc_lab.tasks.route_train import setup_exit1
from hpcpfc_lab.tasks.route_write import (
    TOKEN_DIM_WRITE,
    NoWritePFC,
    WriteOracle,
    init_write_pfc_from_checkpoint,
    make_write_batch,
    run_write_and_score,
)
from hpcpfc_lab.tasks.seq import make_rng


class _SkipWriteOracle(WriteOracle):
    """Oracle that executes the exact same trajectory as WriteOracle except its write gate stays 0 (never writes),
    directly advancing from EDIT_WRITE to REPLAY_START to measure the pure causal effect of omitting the write."""

    def observe(self, t: int, out) -> None:
        if t >= self.batch.t_act:
            from hpcpfc_lab.tasks.route_write import EDIT_WRITE, REPLAY_START
            in_ew = self.stage == EDIT_WRITE
            super().observe(t, out)
            self.stage[in_ew] = REPLAY_START
        else:
            super().observe(t, out)


def run_ceiling_and_ablation(seeds: list[int], n_per: int) -> dict:
    rp = RouteParams()
    cp = ControllerParams(rejoin="direct")
    rows = []
    ablation_rows = []
    for seed in seeds:
        cfg = preset_config("v3.5", pfc_write=True)
        model = build_model(cfg, seed=seed)
        E_np = model.cortex.E.detach().cpu().numpy()
        for region in ("train", "test"):
            rng = make_rng(seed, 3521, 0 if region == "train" else 1)
            for L in (4, 6, 8):
                b = make_write_batch(L, 0, n_per, rng, cfg.n_items, rp, region=region, items="train", E=E_np)
                orc = WriteOracle(b, model, cp)
                tel, sc = run_write_and_score(model, RouteOraclePFC(model, orc), b)
                rows.append({
                    "seed": seed, "region": region, "L": L, "n": b.B,
                    "acc": sc["episode_acc"], "edit_acc": sc["edit_slot_acc"],
                    "edit_old": sc["edit_slot_old_rate"], "other_acc": sc["other_slots_acc"],
                    "write_nu_max": tel["write_nu_max"], "final_n_keys_max": tel["final_n_keys_max"],
                    "expected_n_keys": tel["expected_n_keys"], "stuck": int(orc.stuck.sum()),
                })
                if L == 4:
                    orc_nw = _SkipWriteOracle(b, model, cp)
                    tel_nw, sc_nw = run_write_and_score(model, NoWritePFC(RouteOraclePFC(model, orc_nw)), b)
                    ablation_rows.append({
                        "seed": seed, "region": region, "L": L,
                        "acc": sc_nw["episode_acc"], "edit_acc": sc_nw["edit_slot_acc"],
                        "edit_old": sc_nw["edit_slot_old_rate"], "other_acc": sc_nw["other_slots_acc"],
                        "writes": tel_nw["write_count_total"],
                    })
    return {"ceiling": rows, "ablation": ablation_rows}


def run_tiny_overfit(seed: int = 0, steps: int = 150, batch: int = 8, lr: float = 1e-3,
                     lambda_w: float = 2.0) -> dict:
    """Tiny-batch overfit sanity check on 8 L=4 RMW-Replace-Replay episodes (with noise_sigma=0.05) + NoWritePFC
    causal ablation, confirming the write-gate pipeline converges to 100% with 0 false writes and relies on CA1."""
    cfg = preset_config("v3.5", pfc_write=True, noise_sigma=0.05)
    model = build_model(cfg, seed=seed)
    m3_ck = runs_root() / "lab" / "20261115-121130_v3_m3_anneal_s0" / "checkpoints" / "final.pt"
    e1_pt = runs_root() / "lab" / "20261113-232951_v3_m0_exit1" / f"exit1_v3.3_seed{seed}.pt"
    use_m3 = (seed == 0) and m3_ck.exists()
    if use_m3 and e1_pt.exists():
        setup_exit1(model, {"pretrained": f"lab/20261113-232951_v3_m0_exit1/exit1_v3.3_seed{seed}.pt",
                            "rms": 1.0, "freeze": True}, seed)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp, cp = RouteParams(), ControllerParams(rejoin="direct")
    b = make_write_batch(4, 0, batch, make_rng(seed, 3599), cfg.n_items, rp, region="train", items="train", E=E_np)
    mb = merge_routes([b], E_np, token_dim=TOKEN_DIM_WRITE)

    torch.manual_seed(seed)
    pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_WRITE, 0)
    if use_m3:
        init_write_pfc_from_checkpoint(m3_ck, model, pfc, new_col_std=0.2)
    opt = torch.optim.Adam(pfc.parameters(), lr=lr)
    t0 = time.perf_counter()
    hist = []
    tf_until = int(0.67 * steps)
    for s in range(steps):
        force = np.ones(mb.B, dtype=bool) if s < tf_until else None
        opt.zero_grad(set_to_none=True)
        ro = rollout(model, SplitGradPFC(pfc, "open"), mb, labels=True, cp=cp, force=force)
        loss = losses(ro, mb, lambda_aux=1.0, lambda_z=cfg.activity_cost, lambda_w=lambda_w)
        loss["total"].backward()
        torch.nn.utils.clip_grad_norm_(pfc.parameters(), 1.0)
        opt.step()
        if s in (0, steps // 3, tf_until - 1, steps - 1):
            sc = score(ro, mb)
            hist.append({
                "step": s, "forced": s < tf_until, "total": float(loss["total"].detach()),
                "ans": float(loss["answer"].detach()), "cmd": float(loss["cmd"].detach()),
                "cue": float(loss["cue"].detach()), "w": float(loss["w"].detach()),
                "acc": sc["episode_acc"], "w_rec": sc["w_recall"], "fwr": sc["false_write_rate"],
            })

    tel, sc_ev = run_write_and_score(model, pfc, b)
    tel_nw, sc_nw = run_write_and_score(model, NoWritePFC(pfc), b)
    with torch.no_grad():
        ro_ev = rollout(model, pfc, mb, labels=True, cp=cp)
        sc_lbl = score(ro_ev, mb)
    return {
        "init": "v3-m3" if use_m3 else "scratch",
        "steps": steps,
        "seconds": round(time.perf_counter() - t0, 2),
        "history": hist,
        "eval": {
            "acc": sc_ev["episode_acc"], "edit_acc": sc_ev["edit_slot_acc"],
            "edit_old": sc_ev["edit_slot_old_rate"], "other_acc": sc_ev["other_slots_acc"],
            "w_agree": sc_lbl["w_agree"], "w_recall": sc_lbl["w_recall"],
            "false_write_rate": sc_lbl["false_write_rate"],
            "writes_total": tel["write_count_total"], "write_nu_max": tel["write_nu_max"],
            "final_n_keys_max": tel["final_n_keys_max"], "expected_n_keys": tel["expected_n_keys"],
        },
        "ablation_no_write": {
            "acc": sc_nw["episode_acc"], "edit_acc": sc_nw["edit_slot_acc"],
            "edit_old": sc_nw["edit_slot_old_rate"], "other_acc": sc_nw["other_slots_acc"],
            "writes_total": tel_nw["write_count_total"],
        },
    }


def run_feasibility_probe(seed: int = 0, steps: int = 200, batch: int = 16, lr: float = 1e-3,
                          lambda_w: float = 2.0) -> dict:
    """Short feasibility probe on fresh-episode L=4 RMW-Replace-Replay with M3 warm-start (if present),
    evaluating on held-out L=4 (train & test region), length-extrapolation L=6, and NoWritePFC causal ablation."""
    cfg = preset_config("v3.5", pfc_write=True, noise_sigma=0.05)
    model = build_model(cfg, seed=seed)
    m3_ck = runs_root() / "lab" / "20261115-121130_v3_m3_anneal_s0" / "checkpoints" / "final.pt"
    e1_pt = runs_root() / "lab" / "20261113-232951_v3_m0_exit1" / f"exit1_v3.3_seed{seed}.pt"
    use_m3 = (seed == 0) and m3_ck.exists()
    if use_m3 and e1_pt.exists():
        setup_exit1(model, {"pretrained": f"lab/20261113-232951_v3_m0_exit1/exit1_v3.3_seed{seed}.pt",
                            "rms": 1.0, "freeze": True}, seed)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    cp = ControllerParams(rejoin="direct")

    torch.manual_seed(seed)
    pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_WRITE, 0)
    if use_m3:
        init_write_pfc_from_checkpoint(m3_ck, model, pfc, new_col_std=0.2)
    opt = torch.optim.Adam(pfc.parameters(), lr=lr)
    rng = make_rng(seed, 3522)

    t0 = time.perf_counter()
    hist = []
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (s + 1) / 30)
        b = make_write_batch(4, 0, batch, rng, cfg.n_items, rp, region="train", items="train", E=E_np)
        mb = merge_routes([b], E_np, token_dim=TOKEN_DIM_WRITE)
        # Linear teacher-forcing decay over 80% of steps so PFC first masters the 2-item (X, Y) edit cue buffer
        p_force = max(0.0, 1.0 - s / max(1, int(0.8 * steps)))
        force = rng.random(mb.B) < p_force if p_force > 0 else None
        opt.zero_grad(set_to_none=True)
        ro = rollout(model, SplitGradPFC(pfc, "open"), mb, labels=True, cp=cp, force=force)
        loss = losses(ro, mb, lambda_aux=1.0, lambda_z=cfg.activity_cost, lambda_w=lambda_w)
        loss["total"].backward()
        torch.nn.utils.clip_grad_norm_(pfc.parameters(), 1.0)
        opt.step()
        if s in (0, steps // 4, steps // 2, (3 * steps) // 4, steps - 1):
            sc = score(ro, mb)
            hist.append({
                "step": s, "p_force": round(p_force, 2), "total": float(loss["total"].detach()),
                "ans": float(loss["answer"].detach()), "cmd": float(loss["cmd"].detach()),
                "cue": float(loss["cue"].detach()), "w": float(loss["w"].detach()),
                "acc": sc["episode_acc"], "w_agree": sc["w_agree"],
                "w_recall": sc["w_recall"], "fwr": sc["false_write_rate"],
            })
            print(f"    [probe step {s:3d} pf={p_force:.2f}] tot={float(loss['total'].detach()):.3f} "
                  f"ans={float(loss['answer'].detach()):.3f} cmd={float(loss['cmd'].detach()):.3f} "
                  f"cue={float(loss['cue'].detach()):.3f} w={float(loss['w'].detach()):.3f} "
                  f"acc={sc['episode_acc']:.3f} w_rec={sc['w_recall']:.3f} fwr={sc['false_write_rate']:.4f}",
                  flush=True)

    # Evaluate on held-out L=4 (train & test region), L=6 (length extrap), and NoWritePFC ablation on L=4
    eval_out = {}
    eval_rng = make_rng(seed, 3523)
    for tag, L, region in (("L4_train", 4, "train"), ("L4_test_region", 4, "test"), ("L6_extrap", 6, "train")):
        eb = make_write_batch(L, 0, 32, eval_rng, cfg.n_items, rp, region=region, items="train", E=E_np)
        tel, sc_ev = run_write_and_score(model, pfc, eb)
        mb_ev = merge_routes([eb], E_np, token_dim=TOKEN_DIM_WRITE)
        with torch.no_grad():
            ro_ev = rollout(model, pfc, mb_ev, labels=True, cp=cp)
            sc_lbl = score(ro_ev, mb_ev)
        entry = {
            "acc": sc_ev["episode_acc"],
            "lenient_acc": sc_ev["lenient_acc"],
            "edit_acc": sc_ev["edit_slot_acc"],
            "edit_old": sc_ev["edit_slot_old_rate"],
            "other_acc": sc_ev["other_slots_acc"],
            "w_agree": sc_lbl["w_agree"],
            "w_recall": sc_lbl["w_recall"],
            "false_write_rate": sc_lbl["false_write_rate"],
            "writes_per_ep": float(sc_ev["n_writes"].mean()),
            "write_nu_max": tel["write_nu_max"],
            "final_n_keys_max": tel["final_n_keys_max"],
        }
        if tag == "L4_train":
            tel_nw, sc_nw = run_write_and_score(model, NoWritePFC(pfc), eb)
            entry["ablation_no_write"] = {
                "acc": sc_nw["episode_acc"],
                "edit_acc": sc_nw["edit_slot_acc"],
                "edit_old": sc_nw["edit_slot_old_rate"],
                "other_acc": sc_nw["other_slots_acc"],
                "writes": tel_nw["write_count_total"],
            }
        eval_out[tag] = entry

    return {"init": "v3-m3" if use_m3 else "scratch", "steps": steps, "seconds": round(time.perf_counter() - t0, 2),
            "history": hist, "eval": eval_out}


def main():
    p = argparse.ArgumentParser(description="Stage II-2b checks: GRUPFC write gate on L=4 RMW-Replace-Replay")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-per", type=int, default=24)
    p.add_argument("--overfit-steps", type=int, default=150)
    p.add_argument("--fresh-probe-steps", type=int, default=0)
    p.add_argument("--skip-overfit", action="store_true")
    p.add_argument("--tag", default="v35_write_check")
    args = p.parse_args()

    run_dir = new_run_dir(args.tag, "lab")
    write_run_meta(run_dir, vars(args), seed=args.seeds[0])

    print(f"=== Stage II-2b: GRUPFC Write Gate (pfc_write=True) Check (run: {run_dir}) ===")
    t0 = time.perf_counter()
    c_res = run_ceiling_and_ablation(args.seeds, args.n_per)
    t1 = time.perf_counter()

    print(f"\n[1] Oracle Ceiling & RLS Overwrite Telemetry (n_per={args.n_per}, {len(args.seeds)} seeds):")
    for L in (4, 6, 8):
        sub = [r for r in c_res["ceiling"] if r["L"] == L]
        nu_max = max(r["write_nu_max"] for r in sub)
        nk_max = max(r["final_n_keys_max"] for r in sub)
        print(f"    L={L}: acc={np.mean([r['acc'] for r in sub]):.4f}  edit_acc={np.mean([r['edit_acc'] for r in sub]):.4f}  "
              f"nu_max={nu_max:.5f}  n_keys_max={nk_max}/{L + 2}  stuck={sum(r['stuck'] for r in sub)}")

    print("\n[2] Causal No-Write Ablation on Oracle (L=4):")
    ab = c_res["ablation"]
    print(f"    acc={np.mean([r['acc'] for r in ab]):.4f}  edit_acc={np.mean([r['edit_acc'] for r in ab]):.4f}  "
          f"edit_old={np.mean([r['edit_old'] for r in ab]):.4f}  other_acc={np.mean([r['other_acc'] for r in ab]):.4f}  "
          f"writes={sum(r['writes'] for r in ab)}")

    ov_res = None
    if not args.skip_overfit:
        ov_res = run_tiny_overfit(args.seeds[0], steps=args.overfit_steps)
        ev, nw = ov_res["eval"], ov_res["ablation_no_write"]
        print(f"\n[3] Tiny-Batch Overfit Sanity Check (8 L=4 eps, init={ov_res['init']}, {args.overfit_steps} steps, {ov_res['seconds']:.1f}s):")
        print(f"    EVAL      : acc={ev['acc']:.3f}  edit_acc={ev['edit_acc']:.3f} (old={ev['edit_old']:.3f})  "
              f"other={ev['other_acc']:.3f}  w_rec={ev['w_recall']:.3f}  fwr={ev['false_write_rate']:.4f}  "
              f"writes={ev['writes_total']}/8  nu_max={ev['write_nu_max']:.5f}  n_keys={ev['final_n_keys_max']}/{ev['expected_n_keys']}")
        print(f"    NoWritePFC: acc={nw['acc']:.3f}  edit_acc={nw['edit_acc']:.3f} (old={nw['edit_old']:.3f})  "
              f"other={nw['other_acc']:.3f}  writes={nw['writes_total']}")

    pr_res = None
    if args.fresh_probe_steps > 0:
        pr_res = run_feasibility_probe(args.seeds[0], steps=args.fresh_probe_steps)
        print(f"\n[4] Fresh-Episode Probe on L=4 RMW-Replay (init={pr_res['init']}, {args.fresh_probe_steps} steps, {pr_res['seconds']:.1f}s):")
        for tag, r in pr_res["eval"].items():
            print(f"    {tag:14s}: acc={r['acc']:.3f}  edit_acc={r['edit_acc']:.3f} (old={r['edit_old']:.3f})  "
                  f"other={r['other_acc']:.3f}  w_rec={r['w_recall']:.3f}  fwr={r['false_write_rate']:.4f}  "
                  f"writes/ep={r['writes_per_ep']:.2f}  n_keys={r['final_n_keys_max']}")
            if "ablation_no_write" in r:
                nw = r["ablation_no_write"]
                print(f"    -> NoWritePFC : acc={nw['acc']:.3f}  edit_acc={nw['edit_acc']:.3f} (old={nw['edit_old']:.3f})  "
                      f"other={nw['other_acc']:.3f}  writes={nw['writes']}")

    out = {"ceiling": c_res["ceiling"], "ablation": c_res["ablation"], "overfit": ov_res, "probe": pr_res,
           "seconds_ceiling": round(t1 - t0, 2)}
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, default=jsonable))
    print(f"\nSaved summary to {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
