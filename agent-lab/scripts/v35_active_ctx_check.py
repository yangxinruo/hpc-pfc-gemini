"""No-training checks and tiny overfit sanity check for Stage II-2a extension: PFC -> CA1 active context selection.

Checks:
    1. Ceiling (no training): ActiveContextOracle across A2, B0(any/this), B2(any/this), L in {2, 4, 8},
       on both train envs (0..15) and unseen test envs (16..31), plus 'paths' control.
    2. Causal controls (no training): freezing ctx=E2 or flipping E1 <-> E2 on the same episodes, broken down
       by queried env (E1 vs E2) and site class (shared, own_only, other_only, empty).
    3. Gradient check (no training): finite-difference / sign alignment of pure answer loss -> gamma_eff -> ctx_logits
       on B0 shared sites (tests whether differentiable gain mixing carries a direct learning signal for ctx).
    4. Tiny overfit sanity check (lightweight, ~30 s): overfit a fresh GRUPFC on a small fixed batch of 12 mixed
       active-context episodes (A2, B0, B2; any & this) both with ctx imitation (lambda_ctx=1) and without ctx
       imitation (lambda_ctx=0, answer-only gradient for W_ctx!), then verify causal drop when flipping ctx.

Run from agent-lab/:
    HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs .venv/bin/python -m scripts.v35_active_ctx_check
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.pfc import GRUPFC, onehot_logits
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_active_context import (
    TOKEN_DIM_ACTIVE_CTX,
    ActiveContextOracle,
    OverrideCtxPFC,
    init_active_ctx_from_checkpoint,
    make_active_context_batch,
)
from hpcpfc_lab.tasks.route_context import CONTEXT_RULES, SCOPES, SITE_CLASSES, ContextParams
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOraclePFC
from hpcpfc_lab.tasks.route_rollout import SplitGradPFC, losses, rollout, score
from hpcpfc_lab.tasks.route_train import setup_exit1
from hpcpfc_lab.tasks.seq import make_rng


def run_ceiling_and_causal(seeds: list[int], n_per: int) -> dict:
    rp = RouteParams()
    ctx_prm = ContextParams(overlap="random")
    cp = ControllerParams(rejoin="direct")
    rows = []
    causal_rows = []

    for seed in seeds:
        for arm, cfg in (
            ("v3.5_gain", preset_config("v3.5", context_source="pfc", blank_strict=True)),
            ("paths_ctrl", preset_config("v3.4", context="paths", context_source="pfc", blank_strict=True)),
        ):
            model = build_model(cfg, seed=seed)
            E_np = model.cortex.E.detach().cpu().numpy()
            for env_set in ("train", "test"):
                rng = make_rng(seed, 3501, 0 if env_set == "train" else 1)
                for L in (2, 4, 8):
                    for rule in CONTEXT_RULES:
                        scopes = ("any",) if rule == "A2" else SCOPES
                        delay = 2 if rule == "B0" else 0
                        for sc in scopes:
                            b = make_active_context_batch(
                                rule, L, delay, n_per, rng, cfg.n_items, rp, ctx_prm,
                                env_set=env_set, scope=sc, E=E_np,
                            )
                            orc = ActiveContextOracle(b, model, cp)
                            _, res = run_and_score(model, RouteOraclePFC(model, orc), b)
                            rows.append({
                                "seed": seed, "arm": arm, "env_set": env_set, "L": L,
                                "rule": rule, "scope": sc, "n": b.B,
                                "acc": float(res["episode_acc"]),
                                "stuck": int(orc.stuck.sum()),
                            })
                            if arm == "v3.5_gain" and L == 4:
                                for mode in ("fixed_e2", "flip"):
                                    orc_c = ActiveContextOracle(b, model, cp)
                                    pfc_c = OverrideCtxPFC(RouteOraclePFC(model, orc_c), mode=mode)
                                    _, rc = run_and_score(model, pfc_c, b)
                                    ok = rc["episode_correct"]
                                    e1 = ~b.query_is_e2
                                    sh = b.site_class == SITE_CLASSES.index("shared")
                                    causal_rows.append({
                                        "seed": seed, "env_set": env_set, "rule": rule, "scope": sc,
                                        "mode": mode,
                                        "acc_all": float(ok.mean()),
                                        "acc_e1": float(ok[e1].mean()) if e1.any() else None,
                                        "acc_e2": float(ok[~e1].mean()) if (~e1).any() else None,
                                        "acc_e1_shared": float(ok[e1 & sh].mean()) if (e1 & sh).any() else None,
                                    })
    return {"ceiling": rows, "causal": causal_rows}


def run_ctx_grad_diagnostic(seed: int = 0) -> dict:
    """Measure whether pure answer CE loss (through gamma_eff) pushes ctx_logits toward the true env on B0 shared."""
    cfg = preset_config("v3.5", context_source="pfc", blank_strict=True, noise_sigma=0.0)
    model = build_model(cfg, seed=seed)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    b = make_active_context_batch(
        "B0", 4, 1, 32, make_rng(seed, 3502), cfg.n_items, rp,
        ContextParams(overlap="reverse"), env_set="test", scope="any", E=E_np,
    )
    # Run study + delay to t_query using oracle; at t_query, inject differentiable ctx_logits = [0, 0]
    dt, dev = cfg.torch_dtype, model.cortex.E.device
    from hpcpfc_lab.model.pfc import IdlePFC, PFCOut
    from hpcpfc_lab.model.step import step

    st = model.init_state(b.start, env=torch.as_tensor(b.env[0], dtype=torch.long, device=dev))
    idle = IdlePFC(b.B, cfg.n_vocab, dt)
    for t in range(b.t_query):
        st, _ = step(model, idle, st, b.step_input(t, dt, dev))

    # Test gradient at neutral logits [0, 0] (argmax picks E1; E2 episodes have wrong initial choice!)
    ctx_logits = torch.zeros(b.B, 2, dtype=dt, device=dev, requires_grad=True)

    class ProbePFC:
        def __call__(self, s, inp):
            cmd = onehot_logits(torch.full((b.B,), 4, device=dev), 6, dtype=dt)
            cue = torch.zeros(b.B, cfg.n_vocab, dtype=dt, device=dev)
            return PFCOut(cmd, cue, None, None, ctx_logits=ctx_logits)

    st_q, _ = step(model, ProbePFC(), st, b.step_input(b.t_query, dt, dev))
    # Answer logits directly from x_rec via tied embedding E_ep
    E_ep = b.E_tensor(dt, dev)
    y = 10.0 * torch.einsum("bn,bvn->bv", st_q.x_rec, E_ep)
    target = torch.as_tensor(b.answers[:, 0], dtype=torch.long, device=dev)
    loss = torch.nn.functional.cross_entropy(y, target)
    loss.backward()
    g = ctx_logits.grad.detach().cpu().numpy()  # (B, 2); gradient descent moves along -g
    true_ctx = b.query_is_e2.astype(np.int64)
    step_dir = np.argmax(-g, axis=1)
    shared = b.site_class == SITE_CLASSES.index("shared")
    return {
        "n_shared": int(shared.sum()),
        "grad_norm_mean": float(np.linalg.norm(g[shared], axis=1).mean()),
        "descent_picks_true_ctx": float((step_dir[shared] == true_ctx[shared]).mean()),
        "descent_picks_true_on_e1": float((step_dir[shared & (true_ctx == 0)] == 0).mean()),
        "descent_picks_true_on_e2": float((step_dir[shared & (true_ctx == 1)] == 1).mean()),
    }


def run_tiny_overfit(seed: int = 0, steps: int = 120) -> dict:
    """Overfit a small fixed batch of 10 mixed active-context episodes (A2, B0, B2; any & this) with teacher forcing
    warmup, verifying the full multi-rule gradient and rollout pipeline converges cleanly."""
    cfg = preset_config("v3.5", context_source="pfc", blank_strict=True, noise_sigma=0.05)
    model = build_model(cfg, seed=seed)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    ctx_prm = ContextParams(overlap="random")
    cp = ControllerParams(rejoin="direct")
    rng = make_rng(seed, 3503)
    groups = [
        make_active_context_batch("A2", 2, 0, 2, rng, cfg.n_items, rp, ctx_prm, scope="any", E=E_np),
        make_active_context_batch("B0", 2, 1, 2, rng, cfg.n_items, rp, ctx_prm, scope="any", E=E_np),
        make_active_context_batch("B0", 2, 1, 2, rng, cfg.n_items, rp, ctx_prm, scope="this", E=E_np),
        make_active_context_batch("B2", 2, 0, 2, rng, cfg.n_items, rp, ctx_prm, scope="any", E=E_np),
        make_active_context_batch("B2", 2, 0, 2, rng, cfg.n_items, rp, ctx_prm, scope="this", E=E_np),
    ]
    mb = merge_routes(groups, E_np, token_dim=TOKEN_DIM_ACTIVE_CTX)

    torch.manual_seed(seed)
    pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_ACTIVE_CTX, 0)
    opt = torch.optim.Adam(pfc.parameters(), lr=3e-3)
    t0 = time.perf_counter()
    hist = []
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        use_force = np.ones(mb.B, dtype=bool) if s < steps // 2 else None
        ro = rollout(model, SplitGradPFC(pfc, "open"), mb, labels=True, cp=cp, force=use_force)
        loss = losses(ro, mb, lambda_aux=1.0, lambda_z=cfg.activity_cost, lambda_ctx=1.0)
        loss["total"].backward()
        torch.nn.utils.clip_grad_norm_(pfc.parameters(), 1.0)
        opt.step()
        if s in (0, steps // 2, steps - 1):
            sc = score(ro, mb)
            hist.append({
                "step": s, "total": float(loss["total"].detach()),
                "ans": float(loss["answer"].detach()), "ctx_loss": float(loss["ctx"].detach()),
                "acc": sc["episode_acc"], "ctx_agree": sc["ctx_agree"], "cmd_agree": sc["cmd_agree"],
            })
    with torch.no_grad():
        ro_eval = rollout(model, pfc, mb, labels=True, cp=cp)
        sc_eval = score(ro_eval, mb)
    return {
        "seconds": round(time.perf_counter() - t0, 2),
        "history": hist,
        "final_acc": sc_eval["episode_acc"],
        "final_ctx_agree": sc_eval["ctx_agree"],
        "final_cmd_agree": sc_eval["cmd_agree"],
    }


def run_fresh_b0_probe(seed: int = 0, steps: int = 120, batch: int = 16) -> dict:
    """Mini fresh-episode verification on B0(any+this) + A2 with unseen test_env (16..31) eval and causal flip control.

    Warm-starts from v3-M3 seed 0 if present in $HPC_PFC_RUNS/lab (so item readout R_r -> GRU -> U_y is already
    learned), testing whether GRUPFC learns active E1/E2 selection under lambda_ctx=1.0 vs lambda_ctx=0.0
    (pure answer gradient through differentiable gain mixing gamma_eff = c_0*g1 + c_1*g2).
    """
    cfg = preset_config("v3.5", context_source="pfc", blank_strict=True, noise_sigma=0.05)
    model = build_model(cfg, seed=seed)
    m3_ck = runs_root() / "lab" / "20261115-121130_v3_m3_anneal_s0" / "checkpoints" / "final.pt"
    e1_pt = runs_root() / "lab" / "20261113-232951_v3_m0_exit1" / f"exit1_v3.3_seed{seed}.pt"
    use_m3 = (seed == 0) and m3_ck.exists()
    if use_m3 and e1_pt.exists():
        setup_exit1(model, {"pretrained": f"lab/20261113-232951_v3_m0_exit1/exit1_v3.3_seed{seed}.pt",
                            "rms": 1.0, "freeze": True}, seed)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    ctx_prm = ContextParams(overlap="random")
    cp = ControllerParams(rejoin="direct")

    # Held-out evaluation batch on UNSEEN test environments (16..31): B0(any), B0(this), and A2(any)
    eval_rng = make_rng(seed, 3505)
    eval_groups = [
        make_active_context_batch("B0", 3, 1, 32, eval_rng, cfg.n_items, rp, ctx_prm,
                                  env_set="test", scope="any", E=E_np),
        make_active_context_batch("B0", 3, 1, 32, eval_rng, cfg.n_items, rp, ctx_prm,
                                  env_set="test", scope="this", E=E_np),
        make_active_context_batch("A2", 3, 0, 32, eval_rng, cfg.n_items, rp, ctx_prm,
                                  env_set="test", scope="any", E=E_np),
    ]
    eval_mb = merge_routes(eval_groups, E_np, token_dim=TOKEN_DIM_ACTIVE_CTX)
    eval_e1 = np.concatenate([~g.query_is_e2 for g in eval_groups])
    eval_shared = np.concatenate([g.site_class == SITE_CLASSES.index("shared") for g in eval_groups])
    eval_is_a2 = np.concatenate([np.full(g.B, g.rule == "A2", dtype=bool) for g in eval_groups])

    results = {"init": "v3-m3" if use_m3 else "scratch"}
    for label, lam_ctx in (("with_ctx_imit", 1.0), ("ans_only_ctx", 0.0)):
        torch.manual_seed(seed)
        pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_ACTIVE_CTX, 0)
        if use_m3:
            init_active_ctx_from_checkpoint(m3_ck, model, pfc)
        opt = torch.optim.Adam(pfc.parameters(), lr=1e-3 if use_m3 else 3e-3)
        rng = make_rng(seed, 3504)
        t0 = time.perf_counter()
        for s in range(steps):
            n_each = max(2, batch // 3)
            g_b0_a = make_active_context_batch("B0", 3, 1, n_each, rng, cfg.n_items, rp, ctx_prm,
                                               env_set="train", scope="any", E=E_np)
            g_b0_t = make_active_context_batch("B0", 3, 1, n_each, rng, cfg.n_items, rp, ctx_prm,
                                               env_set="train", scope="this", E=E_np)
            g_a2 = make_active_context_batch("A2", 3, 0, batch - 2 * n_each, rng, cfg.n_items, rp, ctx_prm,
                                             env_set="train", scope="any", E=E_np)
            mb = merge_routes([g_b0_a, g_b0_t, g_a2], E_np, token_dim=TOKEN_DIM_ACTIVE_CTX)
            opt.zero_grad(set_to_none=True)
            ro = rollout(model, SplitGradPFC(pfc, "open"), mb, labels=True, cp=cp)
            loss = losses(ro, mb, lambda_aux=1.0, lambda_z=cfg.activity_cost, lambda_ctx=lam_ctx)
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(pfc.parameters(), 1.0)
            opt.step()

        with torch.no_grad():
            ro_ev = rollout(model, pfc, eval_mb, labels=True, cp=cp)
            sc_ev = score(ro_ev, eval_mb)
            ro_e2 = rollout(model, OverrideCtxPFC(pfc, mode="fixed_e2"), eval_mb, labels=True, cp=cp)
            sc_e2 = score(ro_e2, eval_mb)
            ro_fl = rollout(model, OverrideCtxPFC(pfc, mode="flip"), eval_mb, labels=True, cp=cp)
            sc_fl = score(ro_fl, eval_mb)
        ok = sc_ev["episode_correct"]
        ok_fl = sc_fl["episode_correct"]
        results[label] = {
            "seconds": round(time.perf_counter() - t0, 2),
            "test_env_acc": float(ok.mean()),
            "test_env_b0_acc": float(ok[~eval_is_a2].mean()),
            "test_env_a2_acc": float(ok[eval_is_a2].mean()),
            "test_env_ctx_agree": sc_ev["ctx_agree"],
            "test_env_e1_shared_acc": float(ok[eval_e1 & eval_shared].mean()) if (eval_e1 & eval_shared).any() else None,
            "fixed_e2_acc": sc_e2["episode_acc"],
            "flip_acc": sc_fl["episode_acc"],
            "flip_e1_shared_acc": float(ok_fl[eval_e1 & eval_shared].mean()) if (eval_e1 & eval_shared).any() else None,
        }
    return results


def main():
    p = argparse.ArgumentParser(description="Stage II-2a extension checks: PFC -> CA1 active context selection")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-per", type=int, default=16)
    p.add_argument("--overfit-steps", type=int, default=100)
    p.add_argument("--b0-steps", type=int, default=160)
    p.add_argument("--skip-overfit", action="store_true")
    p.add_argument("--tag", default="v35_active_ctx_check")
    args = p.parse_args()

    run_dir = new_run_dir(args.tag, "lab")
    write_run_meta(run_dir, vars(args), seed=args.seeds[0])

    print(f"=== Stage II-2a Extension: Active PFC -> CA1 Context Check (run: {run_dir}) ===")
    t0 = time.perf_counter()
    c_res = run_ceiling_and_causal(args.seeds, args.n_per)
    t1 = time.perf_counter()

    for arm in ("v3.5_gain", "paths_ctrl"):
        sub = [r for r in c_res["ceiling"] if r["arm"] == arm]
        by_scope = {}
        for r in sub:
            by_scope.setdefault((r["env_set"], r["rule"], r["scope"]), []).append(r["acc"])
        print(f"\n[1] Oracle Ceiling ({arm}, n_per={args.n_per}, {len(args.seeds)} seeds):")
        for (es, rule, sc), accs in sorted(by_scope.items()):
            print(f"    {es:5s} {rule}({sc:4s}): mean={np.mean(accs):.4f} min={np.min(accs):.4f}")

    print("\n[2] Causal Controls on v3.5_gain (L=4):")
    for mode in ("fixed_e2", "flip"):
        sub = [r for r in c_res["causal"] if r["mode"] == mode]
        e1_all = [r["acc_e1"] for r in sub if r["acc_e1"] is not None]
        e2_all = [r["acc_e2"] for r in sub if r["acc_e2"] is not None]
        e1_sh = [r["acc_e1_shared"] for r in sub if r["acc_e1_shared"] is not None]
        print(f"    mode={mode:8s}: all={np.mean([r['acc_all'] for r in sub]):.3f}  "
              f"E1={np.mean(e1_all):.3f}  E2={np.mean(e2_all):.3f}  E1_shared={np.mean(e1_sh):.3f}")

    g_res = run_ctx_grad_diagnostic(args.seeds[0])
    print(f"\n[3] Direct Answer -> gamma_eff -> ctx_logits Gradient Check (B0 reverse-overlap shared):")
    print(f"    n_shared={g_res['n_shared']}  |grad|={g_res['grad_norm_mean']:.4f}  "
          f"picks_true={g_res['descent_picks_true_ctx']:.3f} "
          f"(E1={g_res['descent_picks_true_on_e1']:.3f}, E2={g_res['descent_picks_true_on_e2']:.3f})")

    ov_res, b0_res = None, None
    if not args.skip_overfit:
        ov_res = run_tiny_overfit(args.seeds[0], steps=args.overfit_steps)
        print(f"\n[4a] Tiny Mixed Batch Overfit (10 eps A2/B0/B2, {args.overfit_steps} steps, TF warmup):")
        print(f"    acc={ov_res['final_acc']:.3f}  ctx_agree={ov_res['final_ctx_agree']:.3f}  "
              f"cmd_agree={ov_res['final_cmd_agree']:.3f}  ({ov_res['seconds']:.1f}s)")
        b0_res = run_fresh_b0_probe(args.seeds[0], steps=args.b0_steps)
        print(f"\n[4b] Fresh-Episode B0(any+this)+A2 Mini-Verification (init={b0_res['init']}, unseen test_env 16..31, {args.b0_steps} steps):")
        for label in ("with_ctx_imit", "ans_only_ctx"):
            r = b0_res[label]
            print(f"    {label:14s}: test_env={r['test_env_acc']:.3f} (B0={r['test_env_b0_acc']:.3f}, A2={r['test_env_a2_acc']:.3f})  "
                  f"ctx_agree={r['test_env_ctx_agree']:.3f}  E1_sh={r['test_env_e1_shared_acc']:.3f}  "
                  f"fixed_e2={r['fixed_e2_acc']:.3f}  flip={r['flip_acc']:.3f} (E1_sh={r['flip_e1_shared_acc']:.3f})  ({r['seconds']:.1f}s)")

    out = {"ceiling": c_res["ceiling"], "causal": c_res["causal"], "grad_diag": g_res,
           "overfit": ov_res, "fresh_b0_probe": b0_res, "seconds_ceiling": round(t1 - t0, 2)}
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, default=jsonable))
    print(f"\nSaved summary to {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
