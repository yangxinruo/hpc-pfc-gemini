"""Read-only diagnostic summary for v3.5 dual-environment 9-task training runs.

Summarizes:
  1. Periodic eval trajectories (A1, A5, A3 L=8 strict & lenient, plus late-window slope)
  2. Final eval strict/lenient accuracy across splits (train, test_env, test_env_region, shared_items=2)
  3. Optional on-track rollout error taxonomy (--rollout-diag) on A1, A5, A3 L=8, breaking down:
       - missed_jump (blk_in < 0.05 vs >= 0.05)
       - extra_jump_center (after_early vs non_early)
       - early_jump -> next-step JUMP rate
       - wrong_jump_cue, stay_err, dir_err
       - automatic Goal-2 (cmd_{t-1} efference copy) trigger check.

Run from agent-lab/:
    HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs \
        .venv/bin/python -m scripts.v35_dual_diagnose <run_dir> [<run_dir2> ...] --rollout-diag
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route_context import make_context_batch
from hpcpfc_lab.tasks.route_context_space import to_dual_token
from hpcpfc_lab.tasks.route_dual_train import load_dual_train_config, make_dual_pfc, pooled_dual
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_rollout import loss_masks, rollout, score
from hpcpfc_lab.tasks.route_train import setup_exit1
from hpcpfc_lab.tasks.seq import make_rng


def summarize_evals(run_dir: Path) -> None:
    ev_path = run_dir / "evals.json"
    if not ev_path.exists():
        print("  [no evals.json]")
        return
    evals = json.loads(ev_path.read_text())
    print(f"  Periodic eval trajectory ({len(evals)} evals):")
    print("    step | tr A1_L8 (len) | tr A5_L8 (len) | tr A3_L8 | te A1_L8 (len) | te A5_L8 (len) | te A3_L8")
    a1_hist, a5_hist = [], []
    for ev in evals:
        step = int(ev["step"])
        st = pooled_dual(ev["rows"])
        ln = pooled_dual(ev["rows"], "lenient", "n")
        g = lambda d, sp, r, L: d.get((sp, r, "any", "ctx", L), float("nan"))
        a1_tr, a1_trl = g(st, "train", "A1", 8), g(ln, "train", "A1", 8)
        a5_tr, a5_trl = g(st, "train", "A5", 8), g(ln, "train", "A5", 8)
        a3_tr = g(st, "train", "A3", 8)
        a1_te, a1_tel = g(st, "test_env", "A1", 8), g(ln, "test_env", "A1", 8)
        a5_te, a5_tel = g(st, "test_env", "A5", 8), g(ln, "test_env", "A5", 8)
        a3_te = g(st, "test_env", "A3", 8)
        a1_hist.append((step, a1_tr, a1_te))
        a5_hist.append((step, a5_tr, a5_te))
        print(
            f"  {step:6d} |  {a1_tr:5.3f} ({a1_trl:5.3f}) |  {a5_tr:5.3f} ({a5_trl:5.3f}) |   {a3_tr:5.3f}  |"
            f"  {a1_te:5.3f} ({a1_tel:5.3f}) |  {a5_te:5.3f} ({a5_tel:5.3f}) |   {a3_te:5.3f}"
        )
    if len(a1_hist) >= 2:
        last_step = a1_hist[-1][0]
        ref_idx = max(0, max(i for i, (s, _, _) in enumerate(a1_hist) if s <= max(0, last_step - 2000)))
        s0 = a1_hist[ref_idx][0]
        da1 = a1_hist[-1][1] - a1_hist[ref_idx][1]
        da5 = a5_hist[-1][1] - a5_hist[ref_idx][1]
        print(f"  Late-window delta (step {s0} -> {last_step}): train A1_L8 {da1:+.3f}, train A5_L8 {da5:+.3f}")


def summarize_final(run_dir: Path) -> dict:
    fe_path = run_dir / "final_eval.json"
    if not fe_path.exists():
        print("  [no final_eval.json]")
        return {}
    fe = json.loads(fe_path.read_text())
    st = pooled_dual(fe["rows"])
    ln = pooled_dual(fe["rows"], "lenient", "n")
    print(f"  Final eval (step {fe.get('step')}, stop={fe.get('stop')}, learned={fe.get('learned', {}).get('pass')}):")
    for sp in ("train", "test_env", "test_env_region"):
        for r in ("A1", "A5", "A3", "A2", "B0", "B2"):
            vals = [st.get((sp, r, "any", "ctx", L)) for L in (2, 4, 8, 12)]
            if all(v is None for v in vals):
                continue
            fmt = " / ".join(f"{v:.3f}" if v is not None else "  -  " for v in vals)
            extra = ""
            if r in ("A1", "A5"):
                lvals = [ln.get((sp, r, "any", "ctx", L)) for L in (2, 4, 8, 12)]
                extra = "  | lenient: " + " / ".join(f"{v:.3f}" if v is not None else "  -  " for v in lvals)
            print(f"    {sp:15s} {r:3s} (L2/4/8/12): {fmt}{extra}")
        for r in ("B1", "B3", "B4"):
            for pair in ("same_env", "cross_env"):
                vals = [st.get((sp, r, "any", pair, L)) for L in (2, 4, 8, 12)]
                if all(v is None for v in vals):
                    continue
                fmt = " / ".join(f"{v:.3f}" if v is not None else "  -  " for v in vals)
                print(f"    {sp:15s} {r}_{pair:9s}: {fmt}")
    if fe.get("probe_shared_rows"):
        pst = pooled_dual(fe["probe_shared_rows"])
        pln = pooled_dual(fe["probe_shared_rows"], "lenient", "n")
        print("  Zero-shot shared_items=2 probe (test_env, L2/4/8):")
        for r in ("A1", "A5", "A3", "A2", "B0", "B2"):
            vals = [pst.get(("test_env", r, "any", "ctx", L)) for L in (2, 4, 8)]
            if all(v is None for v in vals):
                continue
            fmt = " / ".join(f"{v:.3f}" if v is not None else "  -  " for v in vals)
            extra = ""
            if r in ("A1", "A5"):
                lvals = [pln.get(("test_env", r, "any", "ctx", L)) for L in (2, 4, 8)]
                extra = "  | lenient: " + " / ".join(f"{v:.3f}" if v is not None else "  -  " for v in lvals)
            print(f"    test_env {r:3s}: {fmt}{extra}")
    return {
        "train_A1_L8": st.get(("train", "A1", "any", "ctx", 8)),
        "train_A1_L8_len": ln.get(("train", "A1", "any", "ctx", 8)),
        "train_A5_L8": st.get(("train", "A5", "any", "ctx", 8)),
        "train_A5_L8_len": ln.get(("train", "A5", "any", "ctx", 8)),
        "test_env_A1_L8": st.get(("test_env", "A1", "any", "ctx", 8)),
        "test_env_A5_L8": st.get(("test_env", "A5", "any", "ctx", 8)),
        "train_A3_L8": st.get(("train", "A3", "any", "ctx", 8)),
    }


def rollout_diag(run_dir: Path, n_episodes: int, env_set: str, checkpoint: str, diag_seed: int) -> dict:
    meta = json.loads((run_dir / "run_meta.json").read_text())
    seed = int(meta["seed"])
    c = load_dual_train_config(meta["config"])
    model = build_model(c.model, seed)
    pfc = make_dual_pfc(model, c.route, seed)
    ck_path = run_dir / "checkpoints" / checkpoint
    if not ck_path.exists():
        print(f"  [checkpoint not found: {ck_path}]")
        return {}
    load_params(ck_path, model, pfc)
    setup_exit1(model, c.exit1, seed, load=False)
    E = model.cortex.E.detach().cpu().numpy()

    rng = make_rng(seed, diag_seed)
    summary = {}
    print(f"  On-track rollout diagnostics ({checkpoint}, env_set={env_set}, L=8, B={n_episodes}):")
    for rule in ("A1", "A5", "A3"):
        b = make_context_batch(
            rule, 8, 5, n_episodes, rng, c.model.n_items, c.route, c.context,
            region="train", items="train", env_set=env_set, scope="any", E=E,
        )
        b.token = to_dual_token(b.token)
        mb = merge_routes([b], E, token_dim=18)
        with torch.no_grad():
            torch.manual_seed(123 + seed)
            ro = rollout(model, pfc, mb, labels=True, cp=c.controller)
        sc = score(ro, mb)
        orc = ro.oracles.oracles[0]
        m = loss_masks(ro, mb)
        blk_in = np.vstack([np.ones((1, b.B)), ro.blank[:-1]])
        on = m["cmd"] & (orc.off_trace == 0) & ~orc.early_trace
        own_cmd = ro.cmd_logits.argmax(dim=-1).cpu().numpy()
        own_cue = ro.cue_logits.argmax(dim=-1).cpu().numpy()

        cmd_agree = float((own_cmd == ro.lab_cmd)[on].mean()) if on.any() else float("nan")
        mq = m["cue"] & (orc.off_trace == 0) & ~orc.early_trace
        cue_agree = float((own_cue == ro.lab_cue)[mq].mean()) if mq.any() else float("nan")

        lj = on & (ro.lab_cmd == JUMP)
        lj_hi = lj & (blk_in >= 0.05)
        lj_lo = lj & (blk_in < 0.05)
        hit_hi = float((own_cmd == JUMP)[lj_hi].mean()) if lj_hi.any() else float("nan")
        hit_lo = float((own_cmd == JUMP)[lj_lo].mean()) if lj_lo.any() else float("nan")

        err = on & (own_cmd != ro.lab_cmd)
        missed_j = err & (ro.lab_cmd == JUMP)
        extra_j = err & (own_cmd == JUMP) & (ro.lab_cmd != JUMP)
        extra_ctr = extra_j & (blk_in < 0.05)
        stay_err = err & ((own_cmd == STAY) | (ro.lab_cmd == STAY)) & ~extra_j & ~missed_j
        dir_err = err & ~missed_j & ~extra_j & ~stay_err

        # Count early jumps and immediate post-early double jumps
        n_early, n_early_dbl = 0, 0
        for idx in range(b.B):
            t0, T = b.t_act, b.T
            early_q = np.flatnonzero(orc.early_trace[t0:T, idx])
            for q in early_q:
                n_early += 1
                if t0 + q + 1 < T and ro.cmd[t0 + q + 1, idx] == JUMP:
                    n_early_dbl += 1

        # Count failed episodes whose first non-early mismatch is extra_jump_center
        fail_idx = np.flatnonzero(~sc["episode_correct"])
        n_fail_extra_ctr = 0
        for idx in fail_idx:
            t0, T = b.t_act, b.T
            cmds, lcmds = ro.cmd[t0:T, idx], ro.lab_cmd[t0:T, idx]
            cues, lcues = ro.cue[t0:T, idx], ro.lab_cue[t0:T, idx]
            early = orc.early_trace[t0:T, idx]
            diff = np.flatnonzero(~early & ((cmds != lcmds) | ((cmds == JUMP) & (cues != lcues))))
            if len(diff):
                q = int(diff[0])
                t = t0 + q
                if cmds[q] == JUMP and lcmds[q] != JUMP and blk_in[t, idx] < 0.05:
                    n_fail_extra_ctr += 1

        ctr_rate = float(extra_ctr.sum()) / max(int(on.sum()), 1)
        summary[rule] = {
            "strict": float(sc["episode_acc"]),
            "lenient": float(sc["lenient_acc"]),
            "cmd_agree": cmd_agree,
            "cue_agree": cue_agree,
            "extra_ctr_rate": ctr_rate,
            "fail_extra_ctr_frac": n_fail_extra_ctr / max(len(fail_idx), 1),
        }
        print(
            f"    {rule}: strict={sc['episode_acc']:.3f} lenient={sc['lenient_acc']:.3f} | "
            f"on-track cmd={cmd_agree:.3f} cue={cue_agree:.3f} | "
            f"JUMP hit (blk>=0.05:{hit_hi:.3f}[{int(lj_hi.sum())}], blk<0.05:{hit_lo:.3f}[{int(lj_lo.sum())}])"
        )
        print(
            f"        errors={int(err.sum())}/{int(on.sum())}: missed_j={int(missed_j.sum())} "
            f"(blk<0.05:{int((missed_j & (blk_in < 0.05)).sum())}), extra_j={int(extra_j.sum())} "
            f"(ctr<0.05:{int(extra_ctr.sum())}, {100 * ctr_rate:.2f}%), "
            f"stay={int(stay_err.sum())}, dir={int(dir_err.sum())} | "
            f"early->JUMP={n_early_dbl}/{n_early} | fail_first_ctr={n_fail_extra_ctr}/{len(fail_idx)}"
        )
    return summary


def print_goal2_check(final_stats: dict, diag_stats: dict) -> None:
    reasons = []
    a1 = final_stats.get("train_A1_L8")
    a5 = final_stats.get("train_A5_L8")
    a1_len = final_stats.get("train_A1_L8_len")
    a5_len = final_stats.get("train_A5_L8_len")
    if a1 is not None and a1 < 0.85:
        reasons.append(f"train A1 L=8 strict={a1:.3f} < 0.85")
    if a5 is not None and a5 < 0.85:
        reasons.append(f"train A5 L=8 strict={a5:.3f} < 0.85")
    if a1 is not None and a1_len is not None and (a1_len - a1) >= 0.10:
        reasons.append(f"A1 L=8 lenient-strict gap={a1_len - a1:.3f} >= 0.10")
    if a5 is not None and a5_len is not None and (a5_len - a5) >= 0.10:
        reasons.append(f"A5 L=8 lenient-strict gap={a5_len - a5:.3f} >= 0.10")
    for r in ("A1", "A5"):
        ds = diag_stats.get(r)
        if ds:
            if ds["cmd_agree"] < 0.97 and ds["cue_agree"] >= 0.98:
                reasons.append(f"{r} on-track cmd_agree={ds['cmd_agree']:.3f} < 0.97 with cue_agree={ds['cue_agree']:.3f}")
            if ds["extra_ctr_rate"] >= 0.015 or ds["fail_extra_ctr_frac"] >= 0.30:
                reasons.append(
                    f"{r} extra_jump_center rate={100 * ds['extra_ctr_rate']:.2f}% / "
                    f"fail_frac={100 * ds['fail_extra_ctr_frac']:.1f}%"
                )
    if reasons:
        print("  Goal-2 (cmd_{t-1} efference copy) trigger: YES -> " + "; ".join(reasons))
    else:
        print("  Goal-2 (cmd_{t-1} efference copy) trigger: NO (all L=8 strict/gap/on-track criteria satisfied)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="one or more v35_dual_train run directories")
    ap.add_argument("--rollout-diag", action="store_true", help="run on-track L=8 rollout error breakdown")
    ap.add_argument("--n", type=int, default=48, help="episodes per rule for --rollout-diag")
    ap.add_argument("--env-set", default="train", choices=("train", "test"), help="env_set for --rollout-diag")
    ap.add_argument("--checkpoint", default="final.pt", help="checkpoint filename under checkpoints/")
    ap.add_argument("--diag-seed", type=int, default=8888, help="RNG key for --rollout-diag")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    for run_str in args.runs:
        run_dir = Path(run_str).expanduser()
        print(f"=== {run_dir.name} ===")
        summarize_evals(run_dir)
        fstats = summarize_final(run_dir)
        dstats = {}
        if args.rollout_diag:
            dstats = rollout_diag(run_dir, args.n, args.env_set, args.checkpoint, args.diag_seed)
        if fstats or dstats:
            print_goal2_check(fstats, dstats)
        print()


if __name__ == "__main__":
    main()
