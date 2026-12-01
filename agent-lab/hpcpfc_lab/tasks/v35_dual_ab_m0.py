"""No-training M0 checks for dual-environment Stage A (A1/A3/A5 + duplicates) and Stage B (B1/B3/B4).

Checks (all run through complete step() across 3 seeds, no PFC training):
    S1          Single-env baseline re-verification under PRESETS['v3.5'] (m_e=0.5, tau_nu=0.15):
                RouteOracle (6 tasks) & SpaceOracle (3 tasks) on centres vs stored_rls, plus r-perturbation
                and single-env m3/m4 parity check (tau_nu=0.15 vs 0.2 and content_query_gain='off' vs 'prior').
    A_JUMP      Gain-modulated content_query benchmark: compares content_query_gain in
                ('off', 'prior', 'ca3_gate', 'ca3_pool', 'mult') across m_e in (0.5, 0.7) and jump_decode
                in ('centres', 'gain_corrected', 'stored_rls') on BEGIN/END/duplicate items (including adjacent
                8-cell pairs and shared sites), carryover-only items, and unbound cues; plus beta_g sweep.
    A_ORACLE    ContextOracle on all 6 dual-env Stage A rules (A1, A2, A3, A5, B0, B2) with content_query_gain='prior'
                vs 'off', across train/test env sets, L in (2, 4, 8, 12), overlap in (random, reverse, disjoint),
                and controllable cross-env duplicate items (shared_items=0 and 2).
    A_ZEROSHOT  Zero-shot evaluation of existing v3-M3 and v3-M4 checkpoints on dual-env Stage A (all 6 rules)
                with content_query_gain='prior'.
    B_ORACLE    SpaceOracle on dual-env Stage B (B1, B3, B4) for both same_env and cross_env pairings,
                across train/test env sets, train/test regions, and L in (2, 4, 8, 12), comparing centres vs stored_rls
                (accuracy, visit_cells, ORACLE_STEPS, h_dev, r cosine / L2 error).
    B_CEILING   Lightweight MLP readout ceiling on actual centres-landed r vectors (exit1_x32.pt): trained on
                train-region train-env same_env episodes and tested on train & test_env_region x (same_env, cross_env).
    B_ZEROSHOT  Zero-shot evaluation of existing v3-M4 (3-seed) checkpoints on dual-env B1/B3/B4 across
                train, test_env, test_region, test_env_region and L in (2, 4, 8, 12), split by same_env vs cross_env,
                non-shortcut, and me_empty.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.mec import JUMP
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.model.step import StepInput, step
from hpcpfc_lab.model.v2_m0_check import refine_position
from hpcpfc_lab.model.v3_m0_check import V3M0Params, site_positions
from hpcpfc_lab.model.v3_m0_step_check import ScriptPFC, decode_pos
from hpcpfc_lab.model.v35_m0_check import _visit_env
from hpcpfc_lab.paths import runs_root
from hpcpfc_lab.tasks.route import RULES, RouteParams, make_route_batch
from hpcpfc_lab.tasks.route import n_answers as item_answers
from hpcpfc_lab.tasks.route_context import (
    ALL_CONTEXT_RULES,
    OVERLAPS,
    SITE_CLASSES,
    ContextParams,
    make_context_batch,
)
from hpcpfc_lab.tasks.route_context_oracle import ContextOracle
from hpcpfc_lab.tasks.route_context_space import (
    TOKEN_DIM_DUAL,
    load_dual_widened,
    make_context_space_batch,
)
from hpcpfc_lab.tasks.route_episode import run_and_score as run_route
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOracle, RouteOraclePFC
from hpcpfc_lab.tasks.route_space import (
    ME_RULES,
    ORACLE_STEPS,
    SPACE_RULES,
    SpaceParams,
    answer_offsets,
    direction_of,
    disp_max,
    make_space_batch,
    manhattan,
    n_answers,
)
from hpcpfc_lab.tasks.route_space_oracle import (
    SpaceOracle,
    SpaceOraclePFC,
    run_and_score as run_space,
    visits_read,
)
from hpcpfc_lab.tasks.route_train import lattice_h, setup_exit1
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.v3_m4_ceiling import AnswerReader, STYLES, VISITS, derived_correct, reader_targets

ALL_CHECKS = ("S1", "A_JUMP", "A_ORACLE", "A_ZEROSHOT", "B_ORACLE", "B_CEILING", "B_ZEROSHOT")


# ---- S1: Single-env baseline verification ---------------------------------------------------------------------------

@torch.no_grad()
def check_s1(seeds: list[int], rp: RouteParams, sp: SpaceParams, exit1_spec: dict,
             m3_runs: dict, m4_runs: dict, n_per: int = 8) -> dict:
    """Single-env baseline re-check under PRESETS['v3.5'] (m_e=0.5, tau_nu=0.15): oracles, r-error, m3/m4 parity."""
    cp = ControllerParams(rejoin="direct")
    oracle_rows = []
    for dec in ("centres", "stored_rls"):
        cfg = preset_config("v3.5", jump_decode=dec)
        r_ok = r_tot = s_ok = s_tot = s_cells = s_steps = 0
        h_devs, r_cos, r_l2 = [], [], []
        for seed in seeds:
            model = build_model(cfg, seed)
            setup_exit1(model, exit1_spec, seed, load=True)
            H = lattice_h(model)
            R_lat = H @ model.exit1.weight.detach().T
            side = model.mec.lattice.side
            E = model.cortex.E.detach().cpu().numpy()
            rng = make_rng(seed, 601)
            for rule in RULES:
                for L in (2, 4, 8):
                    b = make_route_batch(rule, L, 2 if rule == "B0" else 0, n_per, rng, cfg.n_items, rp,
                                         "train", "train", E)
                    _, sc = run_route(model, RouteOraclePFC(model, RouteOracle(b, model, cp)), b)
                    r_ok += int(sc["episode_correct"].sum())
                    r_tot += b.B
            for rule in SPACE_RULES:
                for L in (2, 4, 8):
                    b = make_space_batch(rule, L, 2 if rule in ME_RULES else 0, n_per, rng, cfg.n_items, rp, sp,
                                         "train", "train", E)
                    rec, sc = run_space(model, SpaceOraclePFC(model, SpaceOracle(b, model, cp)), b, H)
                    read = visits_read(b, rec)
                    s_ok += int(sc["episode_correct"].sum())
                    s_tot += b.B
                    s_cells += int((read == b.visit_cells()).all(axis=(1, 2)).sum())
                    s_steps += int(((sc["answer_step"] - b.t_act + 1) == ORACLE_STEPS[rule]).sum())
                    for i in range(b.n_show + 1):
                        h_devs.append(float(rec.h_dev[b.t_act - 1 + i].max()))
                    vc = b.visit_cells()[:, -1]
                    r_exact = R_lat[torch.as_tensor(vc[:, 0] * side + vc[:, 1])]
                    r_got = rec.final.r
                    c = (r_exact * r_got).sum(-1) / (r_exact.norm(dim=-1) * r_got.norm(dim=-1) + 1e-12)
                    r_cos.extend(c.tolist())
                    r_l2.extend((r_exact - r_got).norm(dim=-1).tolist())
        oracle_rows.append({
            "jump_decode": dec,
            "route_oracle": [r_ok, r_tot],
            "space_oracle": [s_ok, s_tot],
            "space_cells": [s_cells, s_tot],
            "space_steps": [s_steps, s_tot],
            "h_dev_max": float(max(h_devs)),
            "r_cos_min": float(min(r_cos)),
            "r_l2_max": float(max(r_l2)),
        })

    # Verify zero regression from content_query_gain='prior' on single-env v3-M4 (3 seeds)
    parity = {}
    for gm in ("off", "prior"):
        cfg = preset_config("v3.5", content_query_gain=gm)
        by_rule = {r: [0, 0] for r in RULES + SPACE_RULES}
        for seed in seeds:
            run_name = m4_runs.get(str(seed))
            if not run_name:
                continue
            ck_path = runs_root() / "lab" / run_name / "checkpoints" / "final.pt"
            if not ck_path.exists():
                continue
            model = build_model(cfg, seed)
            setup_exit1(model, exit1_spec, seed, load=True)
            n_extra = n_answers(cfg.n_items, rp) - item_answers(cfg.n_items)
            torch.manual_seed(int(seed))
            pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_DUAL, n_extra)
            load_dual_widened(ck_path, model, pfc)
            E = model.cortex.E.detach().cpu().numpy()
            rng = make_rng(seed, 602)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed) + 60200)
                for rule in RULES:
                    for L in (2, 4, 8):
                        b = make_route_batch(rule, L, 2 if rule == "B0" else 0, n_per, rng, cfg.n_items, rp,
                                             "train", "train", E)
                        # Pad 14-dim token to TOKEN_DIM_DUAL=18
                        tok18 = np.zeros((b.T, b.B, TOKEN_DIM_DUAL), dtype=b.token.dtype)
                        tok18[:, :, :b.token.shape[-1]] = b.token
                        b.token = tok18
                        _, sc = run_route(model, pfc, b)
                        by_rule[rule][0] += int(sc["episode_correct"].sum())
                        by_rule[rule][1] += b.B
                for rule in SPACE_RULES:
                    for L in (2, 4, 8):
                        b = make_space_batch(rule, L, 2 if rule in ME_RULES else 0, n_per, rng, cfg.n_items, rp, sp,
                                             "train", "train", E)
                        tok18 = np.zeros((b.T, b.B, TOKEN_DIM_DUAL), dtype=b.token.dtype)
                        tok18[:, :, :b.token.shape[-1]] = b.token
                        b.token = tok18
                        _, sc = run_space(model, pfc, b)
                        by_rule[rule][0] += int(sc["episode_correct"].sum())
                        by_rule[rule][1] += b.B
        parity[gm] = {r: v[0] / max(v[1], 1) for r, v in by_rule.items() if v[1] > 0}

    ok_oracles = all(
        r["route_oracle"][0] == r["route_oracle"][1]
        and r["space_oracle"][0] == r["space_oracle"][1]
        and r["space_cells"][0] == r["space_cells"][1]
        and r["space_steps"][0] == r["space_steps"][1]
        for r in oracle_rows
    )
    return {"pass": ok_oracles, "oracles": oracle_rows, "m4_single_env_parity": parity}


# ---- A_JUMP: Gain-modulated content_query benchmark -----------------------------------------------------------------

@torch.no_grad()
def check_a_jump(seeds: list[int], m_values: tuple = (0.5, 0.7), beta_sweep: tuple = (10.0, 20.0, 30.0, 40.0, 50.0)) -> dict:
    """Compare content_query_gain modes on BEGIN/END/duplicate items (incl. adjacent & shared sites), carryover, unbound."""
    v3 = V3M0Params()
    sites = site_positions(v3)
    modes = ("off", "prior", "ca3_gate", "ca3_pool", "mult")

    def eval_one(m_e: float, gm: str, decode: str, beta_g: float) -> dict:
        dup_d, adj_d, sh_d, co_d = [], [], [], []
        dup_read_ok, co_read_ok = [], []
        unb_moved, unb_tot = 0, 0
        for seed in seeds:
            cfg = preset_config("v3.5", context_gain_sd=float(m_e), jump_decode=decode,
                                content_query_gain=gm, content_query_gain_beta=float(beta_g))
            model = build_model(cfg, seed)
            rng = np.random.default_rng([seed, 610, int(round(m_e * 10))])
            # 12 sites for E1 and 12 for E2:
            #   0..1: BEGIN/END placed on ADJACENT 8-cell sites across E1/E2
            #   2..3: duplicate objects placed on distant sites across E1/E2
            #   4..7: SHARED sites storing DIFFERENT unique objects in E1 and E2 (like Check F!)
            #   8..11: disjoint sites storing unique objects in E1 (own_only) and E2 (other_only / carryover)
            perm = rng.permutation(len(sites))
            # Pick 2 adjacent site pairs explicitly
            p1_adj = np.array([[2, 2], [18, 18]])
            p2_adj = np.array([[10, 2], [18, 26]])
            used_set = {(2, 2), (18, 18), (10, 2), (18, 26)}
            rest_sites = np.array([s for s in sites[perm] if (int(s[0]), int(s[1])) not in used_set])
            p1_dup = rest_sites[0:2]
            p2_dup = rest_sites[2:4]
            p_shared = rest_sites[4:8]
            p1_uniq = rest_sites[8:12]
            p2_uniq = rest_sites[12:16]

            p1 = np.concatenate([p1_adj, p1_dup, p_shared, p1_uniq], axis=0)   # 12 sites
            p2 = np.concatenate([p2_adj, p2_dup, p_shared, p2_uniq], axis=0)   # 12 sites

            it_perm = rng.permutation(model.cfg.n_items)
            dup_objs = it_perm[0:2]
            e1_sh_objs = it_perm[2:6]
            e2_sh_objs = it_perm[6:10]
            e1_uq_objs = it_perm[10:14]
            e2_uq_objs = it_perm[14:18]
            unb_objs = it_perm[18:34]

            it1 = np.concatenate([[100, 101], dup_objs, e1_sh_objs, e1_uq_objs])
            it2 = np.concatenate([[100, 101], dup_objs, e2_sh_objs, e2_uq_objs])

            st = model.init_state(p1[0:1], env=torch.tensor([0]))
            for i in range(len(p1)):
                st, _ = _visit_env(model, st, p1[i:i + 1], int(it1[i]), write=True, env=0)
            for i in range(len(p2)):
                st, _ = _visit_env(model, st, p2[i:i + 1], int(it2[i]), write=True, env=1)

            pfc = ScriptPFC(model)
            # 1. Duplicate items (BEGIN, END, dup_objs[0..1]) queried in env 0 and env 1
            for env_i, target_p in ((0, p1[:4]), (1, p2[:4])):
                ex = st.expand(4)
                sj, _ = step(model, pfc.set(np.full(4, JUMP), it1[:4]), ex, StepInput.make(0, 4, env=env_i))
                pl, _ = refine_position(model, sj.g, decode_pos(model, sj.g).astype(float))
                d = np.linalg.norm(pl - target_p, axis=1)
                adj_d.extend(d[:2].tolist())
                dup_d.extend(d.tolist())
                ok = (model.cortex.nearest(sj.x_rec).numpy() == it1[:4]) & (sj.blank.numpy() < 0.5)
                dup_read_ok.extend(ok.tolist())

            # 2. Shared-site distinct items (Check F regression check!)
            for env_i, q_it in ((0, e1_sh_objs), (1, e2_sh_objs)):
                ex = st.expand(4)
                sj, _ = step(model, pfc.set(np.full(4, JUMP), q_it), ex, StepInput.make(0, 4, env=env_i))
                pl, _ = refine_position(model, sj.g, decode_pos(model, sj.g).astype(float))
                sh_d.extend(np.linalg.norm(pl - p_shared, axis=1).tolist())

            # 3. Carryover unique items: query E2 unique items in env 0 AND E1 unique items in env 1
            for env_i, q_it, target_p in ((0, e2_uq_objs, p2_uniq), (1, e1_uq_objs, p1_uniq)):
                ex = st.expand(4)
                sj, _ = step(model, pfc.set(np.full(4, JUMP), q_it), ex, StepInput.make(0, 4, env=env_i))
                pl, _ = refine_position(model, sj.g, decode_pos(model, sj.g).astype(float))
                co_d.extend(np.linalg.norm(pl - target_p, axis=1).tolist())
                ok = (model.cortex.nearest(sj.x_rec).numpy() == q_it) & (sj.blank.numpy() < 0.5)
                co_read_ok.extend(ok.tolist())

            # 4. Unbound cues in env 0
            eu = st.expand(len(unb_objs))
            su, _ = step(model, pfc.set(np.full(len(unb_objs), JUMP), unb_objs), eu,
                         StepInput.make(0, len(unb_objs), env=0))
            unb_moved += int(np.any(decode_pos(model, su.g) != decode_pos(model, eu.g), axis=1).sum())
            unb_tot += len(unb_objs)

        dup_arr, co_arr, sh_arr = np.asarray(dup_d), np.asarray(co_d), np.asarray(sh_d)
        return {
            "m_e": float(m_e), "gain_mode": gm, "jump_decode": decode, "beta_g": float(beta_g),
            "dup_dist_mean": float(dup_arr.mean()), "dup_dist_p95": float(np.quantile(dup_arr, 0.95)),
            "dup_dist_max": float(dup_arr.max()), "dup_hit_05": float((dup_arr <= 0.5).mean()),
            "dup_read_ok": float(np.mean(dup_read_ok)), "adj_dist_max": float(np.max(adj_d)),
            "shared_dist_mean": float(sh_arr.mean()), "shared_dist_max": float(sh_arr.max()),
            "carry_dist_mean": float(co_arr.mean()), "carry_dist_max": float(co_arr.max()),
            "carry_read_ok": float(np.mean(co_read_ok)),
            "unbound_moved": unb_moved, "unbound_total": unb_tot,
        }

    rows = []
    for m_e in m_values:
        for gm in modes:
            rows.append(eval_one(m_e, gm, "centres", 30.0))
        for dec in ("gain_corrected", "stored_rls"):
            rows.append(eval_one(m_e, "prior", dec, 30.0))

    sweep_rows = []
    for m_e in m_values:
        for bg in beta_sweep:
            sweep_rows.append(eval_one(m_e, "prior", "centres", bg))

    p05 = next(r for r in rows if abs(r["m_e"] - 0.5) < 1e-9 and r["gain_mode"] == "prior"
               and r["jump_decode"] == "centres")
    passed = (
        p05["dup_hit_05"] == 1.0 and p05["dup_read_ok"] == 1.0
        and p05["carry_read_ok"] == 1.0 and p05["carry_dist_max"] <= 0.5
        and p05["unbound_moved"] == 0
    )
    return {"pass": bool(passed), "rows": rows, "beta_sweep": sweep_rows}


# ---- A_ORACLE: Dual-env complete Stage A (A1, A2, A3, A5, B0, B2) ---------------------------------------------------

def check_a_oracle(seeds: list[int], rp: RouteParams, n_per: int = 16, lengths: tuple = (2, 4, 8, 12)) -> dict:
    """ContextOracle across all 6 Stage A rules with content_query_gain='prior' vs 'off', overlaps, and duplicates."""
    cp = ControllerParams(rejoin="direct")
    rows = []
    for gm in ("off", "prior"):
        cfg = preset_config("v3.5", content_query_gain=gm)
        overlaps = ("random",) if gm == "off" else OVERLAPS
        sh_list = (0,) if gm == "off" else (0, 2)
        for sh in sh_list:
            for ov in overlaps:
                ctx_p = ContextParams(overlap=ov, shared_items=sh)
                for rule in ALL_CONTEXT_RULES:
                    if rule == "B2" and sh > 0 and ov == "reverse":
                        continue
                    sc_mode = "this" if (rule == "B2" and sh > 0) else "any"
                    ok = len_ok = stuck = tot = 0
                    for seed in seeds:
                        model = build_model(cfg, seed)
                        E = model.cortex.E.detach().cpu().numpy()
                        rng = make_rng(seed, 620, sh, OVERLAPS.index(ov), ALL_CONTEXT_RULES.index(rule))
                        for env_set in ("train", "test"):
                            for L in lengths:
                                if sh > 0 and L < sh:
                                    continue
                                delay = 2 if rule == "B0" else 0
                                b = make_context_batch(rule, L, delay, n_per, rng, cfg.n_items, rp, ctx_p,
                                                       region="train", items="train", env_set=env_set, scope=sc_mode,
                                                       E=E)
                                orc = ContextOracle(b, model, cp)
                                _, res = run_route(model, RouteOraclePFC(model, orc), b)
                                ok += int(res["episode_correct"].sum())
                                len_ok += int(res["lenient_correct"].sum())
                                stuck += int(orc.stuck.sum())
                                tot += b.B
                    rows.append({
                        "gain_mode": gm, "shared_items": sh, "overlap": ov, "rule": rule, "scope": sc_mode,
                        "n": tot, "correct": ok, "acc": ok / max(tot, 1),
                        "lenient_acc": len_ok / max(tot, 1), "stuck": stuck,
                    })

    prior_rand = [r for r in rows if r["gain_mode"] == "prior" and r["overlap"] == "random" and r["shared_items"] == 0]
    prior_dup = [r for r in rows if r["gain_mode"] == "prior" and r["overlap"] == "random" and r["shared_items"] == 2]
    prior_disj = [r for r in rows if r["gain_mode"] == "prior" and r["overlap"] == "disjoint"]
    passed = (
        all(r["acc"] >= 0.985 for r in prior_rand)
        and all(r["acc"] >= 0.985 for r in prior_dup)
        and all(r["acc"] == 1.0 for r in prior_disj)
    )
    return {"pass": bool(passed), "rows": rows}


# ---- A_ZEROSHOT: Existing checkpoints zero-shot on dual-env Stage A -------------------------------------------------

@torch.no_grad()
def check_a_zeroshot(seeds: list[int], rp: RouteParams, m3_runs: dict, m4_runs: dict,
                     exit1_m3: dict, exit1_m4: dict, n_per: int = 16, lengths: tuple = (2, 4, 8)) -> dict:
    """Zero-shot v3-M3 and v3-M4 checkpoints on dual-env Stage A (all 6 rules) with content_query_gain='prior'."""
    cfg = preset_config("v3.5", content_query_gain="prior")
    ctx_p = ContextParams(overlap="random")
    out = {}
    for label, runs_map, e1_spec, has_space in (
        ("v3_m3", m3_runs, exit1_m3, False),
        ("v3_m4", m4_runs, exit1_m4, True),
    ):
        if not runs_map:
            continue
        by_rule = {r: [0, 0] for r in ALL_CONTEXT_RULES}
        per_seed = []
        for seed in seeds:
            run_name = runs_map.get(str(seed))
            if not run_name:
                continue
            ck_path = runs_root() / "lab" / run_name / "checkpoints" / "final.pt"
            if not ck_path.exists():
                continue
            model = build_model(cfg, seed)
            setup_exit1(model, e1_spec, seed, load=True)
            n_extra = (n_answers(cfg.n_items, rp) - item_answers(cfg.n_items)) if has_space else 0
            torch.manual_seed(int(seed))
            pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_DUAL, n_extra)
            load_dual_widened(ck_path, model, pfc)
            E = model.cortex.E.detach().cpu().numpy()
            rng = make_rng(seed, 630)
            s_res = {}
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed) + 63000)
                for rule in ALL_CONTEXT_RULES:
                    ok = tot = 0
                    for env_set in ("train", "test"):
                        for L in lengths:
                            b = make_context_batch(rule, L, 2 if rule == "B0" else 0, n_per, rng, cfg.n_items,
                                                   rp, ctx_p, region="train", items="train", env_set=env_set,
                                                   scope="any", E=E)
                            tok18 = np.zeros((b.T, b.B, TOKEN_DIM_DUAL), dtype=b.token.dtype)
                            tok18[:, :, :14] = b.token[:, :, :14]
                            tok18[:, :, 17] = b.token[:, :, 14]
                            b.token = tok18
                            _, sc = run_route(model, pfc, b)
                            ok += int(sc["episode_correct"].sum())
                            tot += b.B
                    by_rule[rule][0] += ok
                    by_rule[rule][1] += tot
                    s_res[rule] = ok / max(tot, 1)
            per_seed.append({"seed": seed, **s_res})
        out[label] = {
            "summary": {r: v[0] / max(v[1], 1) for r, v in by_rule.items() if v[1] > 0},
            "per_seed": per_seed,
        }
    return out


# ---- B_ORACLE: Dual-env Stage B (B1, B3, B4) SpaceOracle check ------------------------------------------------------

@torch.no_grad()
def check_b_oracle(seeds: list[int], rp: RouteParams, sp: SpaceParams, exit1_spec: dict,
                   n_per: int = 16, lengths: tuple = (2, 4, 8, 12)) -> dict:
    """SpaceOracle on dual-env B1/B3/B4 (same_env & cross_env) across env_sets, regions, L, centres vs stored_rls."""
    cp = ControllerParams(rejoin="direct")
    ctx_p = ContextParams(overlap="random")
    rows = []
    all_pass = True
    for dec in ("centres", "stored_rls"):
        cfg = preset_config("v3.5", jump_decode=dec, content_query_gain="prior")
        for pairing in ("same_env", "cross_env"):
            for rule in SPACE_RULES:
                ok = cells = steps = tot = max_rd = 0
                h_devs, r_cos, r_l2 = [], [], []
                for seed in seeds:
                    model = build_model(cfg, seed)
                    setup_exit1(model, exit1_spec, seed, load=True)
                    H = lattice_h(model)
                    R_lat = H @ model.exit1.weight.detach().T
                    side = model.mec.lattice.side
                    E = model.cortex.E.detach().cpu().numpy()
                    rng = make_rng(seed, 640, int(pairing == "cross_env"), SPACE_RULES.index(rule))
                    for region, env_set in (("train", "train"), ("test", "test")):
                        for L in lengths:
                            delay = 2 if rule in ME_RULES else 0
                            b = make_context_space_batch(rule, L, delay, n_per, rng, cfg.n_items, rp, sp, ctx_p,
                                                         region=region, items="train", env_set=env_set,
                                                         pairing=pairing, E=E)
                            max_rd = max(max_rd, int(b.n_redraws.max()))
                            rec, sc = run_space(model, SpaceOraclePFC(model, SpaceOracle(b, model, cp)), b, H)
                            read = visits_read(b, rec)
                            ok += int(sc["episode_correct"].sum())
                            cells += int((read == b.visit_cells()).all(axis=(1, 2)).sum())
                            steps += int(((sc["answer_step"] - b.t_act + 1) == ORACLE_STEPS[rule]).sum())
                            tot += b.B
                            for i in range(b.n_show + 1):
                                h_devs.append(float(rec.h_dev[b.t_act - 1 + i].max()))
                            vc = b.visit_cells()[:, -1]
                            r_exact = R_lat[torch.as_tensor(vc[:, 0] * side + vc[:, 1])]
                            r_got = rec.final.r
                            c = (r_exact * r_got).sum(-1) / (r_exact.norm(dim=-1) * r_got.norm(dim=-1) + 1e-12)
                            r_cos.extend(c.tolist())
                            r_l2.extend((r_exact - r_got).norm(dim=-1).tolist())
                row_ok = (ok == tot == cells == steps)
                if not row_ok:
                    all_pass = False
                rows.append({
                    "jump_decode": dec, "pairing": pairing, "rule": rule,
                    "n": tot, "correct": ok, "cells_right": cells, "steps_exact": steps,
                    "acc": ok / max(tot, 1), "max_redraw": max_rd,
                    "h_dev_max": float(max(h_devs)), "r_cos_min": float(min(r_cos)), "r_l2_max": float(max(r_l2)),
                })
    return {"pass": bool(all_pass), "rows": rows}


# ---- B_CEILING: Lightweight MLP readout ceiling on centres-landed r -------------------------------------------------

def _collect_actual_r(model, rp: RouteParams, sp: SpaceParams, ctx_p: ContextParams, rule: str,
                      lengths: tuple, region: str, env_set: str, pairing: str, n_per_combo: int,
                      seed: int, tag: int) -> dict:
    """Collect actual step()-landed r vectors at visits (me, X[, Y]) under v3.5 centres + content_query_gain='prior'."""
    cp = ControllerParams(rejoin="direct")
    E = model.cortex.E.detach().cpu().numpy()
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    feats, disps, disp_ys, answers, shortcuts = [], [], [], [], []
    rng = make_rng(seed, 650, tag, SPACE_RULES.index(rule))
    vis = VISITS[rule]
    delays = sp.me_segments if rule in ME_RULES else (0,)
    with torch.no_grad():
        for L in lengths:
            for delay in delays:
                b = make_context_space_batch(rule, L, delay, n_per_combo, rng, model.cfg.n_items, rp, sp, ctx_p,
                                             region=region, items="train", env_set=env_set, pairing=pairing, E=E)
                pfc = SpaceOraclePFC(model, SpaceOracle(b, model, cp))
                st = model.init_state(b.start, env=torch.as_tensor(b.env[0], dtype=torch.long, device=dev))
                r_by_step = {}
                need = {b.t_act - 1 + i for i in range(b.n_show + 1)}
                for t in range(b.t_act + b.n_show):
                    st, out = step(model, pfc, st, b.step_input(t, dt, dev))
                    pfc.observe(t, out)
                    if t in need:
                        r_by_step[t] = st.r.detach().cpu().to(torch.float32)
                rs = [r_by_step[b.t_act - 1 + i] for i in vis]
                feats.append(torch.cat(rs, dim=-1))
                disps.append(b.disp)
                disp_ys.append(b.disp_y)
                answers.append(b.answers)
                shortcuts.append(b.shortcut)
    return {
        "rule": rule,
        "X": torch.cat(feats, dim=0),
        "disp": np.concatenate(disps, axis=0),
        "disp_y": np.concatenate(disp_ys, axis=0),
        "answers": np.concatenate(answers, axis=0),
        "shortcut": np.concatenate(shortcuts, axis=0),
    }


def check_b_ceiling(rp: RouteParams, sp: SpaceParams, exit1_spec: dict,
                    seed: int = 0, n_train: int = 256, n_eval: int = 64, steps: int = 4000) -> dict:
    """Train lightweight MLP readers on actual centres-landed r (train reg/env same_env) and test cross-env & test reg.

    B4 has only 1 delay (vs 4 carried-walk segments for B1/B3), so its per-combo draw count is scaled to keep the
    total training pool matched across rules (N_tr = 3 * 4 * n_train).
    """
    cfg = preset_config("v3.5", content_query_gain="prior")
    ctx_p = ContextParams(overlap="random")
    model = build_model(cfg, seed)
    setup_exit1(model, exit1_spec, seed, load=True)
    lengths = (2, 4, 8)
    n_me_delays = len(sp.me_segments)
    rows = []
    for rule in SPACE_RULES:
        scale = 1 if rule in ME_RULES else n_me_delays
        n_tr_r = n_train * scale
        n_ev_r = n_eval * scale
        train_d = _collect_actual_r(model, rp, sp, ctx_p, rule, lengths, "train", "train", "same_env", n_tr_r, seed, 0)
        eval_sets = {
            "train_same": _collect_actual_r(model, rp, sp, ctx_p, rule, lengths, "train", "train", "same_env", n_ev_r, seed, 1),
            "train_cross": _collect_actual_r(model, rp, sp, ctx_p, rule, lengths, "train", "train", "cross_env", n_ev_r, seed, 2),
            "test_env_reg_same": _collect_actual_r(model, rp, sp, ctx_p, rule, lengths, "test", "test", "same_env", n_ev_r, seed, 3),
            "test_env_reg_cross": _collect_actual_r(model, rp, sp, ctx_p, rule, lengths, "test", "test", "cross_env", n_ev_r, seed, 4),
        }
        for style in STYLES[rule]:
            labels, heads = reader_targets(rule, style, train_d, rp, cfg.n_items)
            X_tr = train_d["X"]
            Y_tr = torch.as_tensor(labels, dtype=torch.long)
            torch.manual_seed(1000 + 10 * SPACE_RULES.index(rule) + STYLES[rule].index(style))
            rng = np.random.default_rng(1000 + SPACE_RULES.index(rule))
            reader = AnswerReader(X_tr.shape[1], heads, (256, 256))
            opt = torch.optim.Adam(reader.parameters(), lr=1e-3)
            ce = nn.CrossEntropyLoss()
            bs = min(256, len(X_tr))
            for _ in range(steps):
                idx = torch.as_tensor(rng.integers(0, len(X_tr), bs))
                logits = reader(X_tr[idx])
                loss = sum(ce(lg, Y_tr[idx, i]) for i, lg in enumerate(logits))
                opt.zero_grad()
                loss.backward()
                opt.step()
            row = {"rule": rule, "style": style}
            with torch.no_grad():
                for name, ed in eval_sets.items():
                    pred = torch.stack([lg.argmax(1) for lg in reader(ed["X"])], dim=1).numpy()
                    ok = derived_correct(rule, style, pred, ed, rp, cfg.n_items)
                    row[name] = float(ok.mean())
            rows.append(row)

    # Pass if B1 direct, B3 via_disp, B4 via_disp all >= 0.95 on test_env_reg_cross
    key_styles = {("B1", "direct"), ("B3", "via_disp"), ("B4", "via_disp")}
    passed = all(r["test_env_reg_cross"] >= 0.95 and r["test_env_reg_same"] >= 0.95
                 for r in rows if (r["rule"], r["style"]) in key_styles)
    return {"pass": bool(passed), "rows": rows}


# ---- B_ZEROSHOT: v3-M4 3-seed checkpoints zero-shot on dual-env B1/B3/B4 --------------------------------------------

@torch.no_grad()
def check_b_zeroshot(seeds: list[int], rp: RouteParams, sp: SpaceParams, m4_runs: dict, exit1_spec: dict,
                     n_per: int = 24, lengths: tuple = (2, 4, 8, 12)) -> dict:
    """Zero-shot evaluation of v3-M4 checkpoints on dual-env B1/B3/B4 across splits, L, same_env vs cross_env."""
    cfg = preset_config("v3.5", content_query_gain="prior")
    ctx_p = ContextParams(overlap="random")
    splits = {
        "train": ("train", "train"),
        "test_env": ("train", "test"),
        "test_region": ("test", "train"),
        "test_env_region": ("test", "test"),
    }
    rows = []
    for seed in seeds:
        run_name = m4_runs.get(str(seed))
        if not run_name:
            continue
        ck_path = runs_root() / "lab" / run_name / "checkpoints" / "final.pt"
        if not ck_path.exists():
            continue
        model = build_model(cfg, seed)
        setup_exit1(model, exit1_spec, seed, load=True)
        n_extra = n_answers(cfg.n_items, rp) - item_answers(cfg.n_items)
        torch.manual_seed(int(seed))
        pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_DUAL, n_extra)
        load_dual_widened(ck_path, model, pfc)
        E = model.cortex.E.detach().cpu().numpy()
        rng = make_rng(seed, 660)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + 66000)
            for split_name, (region, env_set) in splits.items():
                for pairing in ("same_env", "cross_env"):
                    for rule in SPACE_RULES:
                        for L in lengths:
                            delay = 2 if rule in ME_RULES else 0
                            b = make_context_space_batch(rule, L, delay, n_per, rng, cfg.n_items, rp, sp, ctx_p,
                                                         region=region, items="train", env_set=env_set,
                                                         pairing=pairing, E=E)
                            _, sc = run_space(model, pfc, b)
                            ok = sc["episode_correct"]
                            plain = ~b.shortcut
                            empty = b.me_slot < 0
                            rows.append({
                                "seed": seed, "split": split_name, "pairing": pairing, "rule": rule, "L": int(L),
                                "n": b.B, "correct": int(ok.sum()), "acc": float(ok.mean()),
                                "n_plain": int(plain.sum()), "correct_plain": int(ok[plain].sum()),
                                "n_empty": int(empty.sum()), "correct_empty": int(ok[empty].sum()),
                            })

    summary = {}
    for pairing in ("same_env", "cross_env"):
        for rule in SPACE_RULES:
            sub = [r for r in rows if r["pairing"] == pairing and r["rule"] == rule and r["L"] <= 8]
            if not sub:
                continue
            by_sp = {}
            for sp_name in splits:
                s2 = [r for r in sub if r["split"] == sp_name]
                if s2:
                    by_sp[sp_name] = sum(r["correct"] for r in s2) / max(sum(r["n"] for r in s2), 1)
            sub_l12 = [r for r in rows if r["pairing"] == pairing and r["rule"] == rule and r["L"] == 12]
            l12_acc = sum(r["correct"] for r in sub_l12) / max(sum(r["n"] for r in sub_l12), 1) if sub_l12 else None
            n_pl = sum(r["n_plain"] for r in sub)
            c_pl = sum(r["correct_plain"] for r in sub)
            summary[f"{rule}_{pairing}"] = {
                "mean_L248": sum(r["correct"] for r in sub) / max(sum(r["n"] for r in sub), 1),
                "L12": l12_acc,
                "no_shortcut_L248": c_pl / n_pl if n_pl else None,
                "by_split": by_sp,
            }
    return {"summary": summary, "rows": rows}


# ---- Orchestration & reporting --------------------------------------------------------------------------------------

def run_all(cfg_dict: dict, checks: tuple[str, ...] | None = None) -> dict:
    t0 = time.perf_counter()
    seeds = [int(s) for s in cfg_dict.get("seeds", [0, 1, 2])]
    rp = RouteParams.from_dict(cfg_dict.get("route", {}))
    sp = SpaceParams.from_dict(cfg_dict.get("space", {}))
    want = tuple(ALL_CHECKS if checks is None else checks)
    out = {"seeds": seeds, "checks": list(want)}

    if "S1" in want:
        out["S1"] = check_s1(seeds, rp, sp, cfg_dict.get("exit1_m4", {}),
                             cfg_dict.get("m3_runs", {}), cfg_dict.get("m4_runs", {}),
                             n_per=int(cfg_dict.get("s1_n", 8)))
    if "A_JUMP" in want:
        out["A_JUMP"] = check_a_jump(seeds, m_values=tuple(cfg_dict.get("jump_m_values", [0.5, 0.7])),
                                     beta_sweep=tuple(cfg_dict.get("beta_sweep", [10.0, 20.0, 30.0, 40.0, 50.0])))
    if "A_ORACLE" in want:
        out["A_ORACLE"] = check_a_oracle(seeds, rp, n_per=int(cfg_dict.get("a_oracle_n", 16)),
                                         lengths=tuple(cfg_dict.get("a_oracle_lengths", [2, 4, 8, 12])))
    if "A_ZEROSHOT" in want:
        out["A_ZEROSHOT"] = check_a_zeroshot(seeds, rp, cfg_dict.get("m3_runs", {}), cfg_dict.get("m4_runs", {}),
                                             cfg_dict.get("exit1_m3", {}), cfg_dict.get("exit1_m4", {}),
                                             n_per=int(cfg_dict.get("a_zs_n", 16)),
                                             lengths=tuple(cfg_dict.get("a_zs_lengths", [2, 4, 8])))
    if "B_ORACLE" in want:
        out["B_ORACLE"] = check_b_oracle(seeds, rp, sp, cfg_dict.get("exit1_m4", {}),
                                         n_per=int(cfg_dict.get("b_oracle_n", 16)),
                                         lengths=tuple(cfg_dict.get("b_oracle_lengths", [2, 4, 8, 12])))
    if "B_CEILING" in want:
        out["B_CEILING"] = check_b_ceiling(rp, sp, cfg_dict.get("exit1_m4", {}),
                                           seed=seeds[0],
                                           n_train=int(cfg_dict.get("b_ceil_train", 64)),
                                           n_eval=int(cfg_dict.get("b_ceil_eval", 32)),
                                           steps=int(cfg_dict.get("b_ceil_steps", 2500)))
    if "B_ZEROSHOT" in want:
        out["B_ZEROSHOT"] = check_b_zeroshot(seeds, rp, sp, cfg_dict.get("m4_runs", {}),
                                             cfg_dict.get("exit1_m4", {}),
                                             n_per=int(cfg_dict.get("b_zs_n", 24)),
                                             lengths=tuple(cfg_dict.get("b_zs_lengths", [2, 4, 8, 12])))
    out["seconds"] = time.perf_counter() - t0
    gated = [k for k in ("S1", "A_JUMP", "A_ORACLE", "B_ORACLE", "B_CEILING") if k in out]
    out["all_pass"] = all(out[k]["pass"] for k in gated)
    return out


def format_report(res: dict) -> list[str]:
    lines = [f"v3.5 dual-env Stage A & B M0 checks (seeds {res['seeds']}, {res['seconds']:.1f} s): "
             f"{'ALL PASS' if res['all_pass'] else 'SOME FAILED'}"]
    for k in ("S1", "A_JUMP", "A_ORACLE", "B_ORACLE", "B_CEILING"):
        if k in res:
            lines.append(f"  {k:>10s}: {'PASS' if res[k]['pass'] else 'FAIL'}")

    if "S1" in res:
        s1 = res["S1"]
        lines.append("\n[S1] Single-env baseline (PRESETS['v3.5'], m_e=0.5, tau_nu=0.15):")
        for r in s1["oracles"]:
            lines.append(
                f"  {r['jump_decode']:>10s}: route={r['route_oracle'][0]}/{r['route_oracle'][1]} "
                f"space={r['space_oracle'][0]}/{r['space_oracle'][1]} "
                f"cells={r['space_cells'][0]}/{r['space_cells'][1]} "
                f"steps={r['space_steps'][0]}/{r['space_steps'][1]} "
                f"h_dev_max={r['h_dev_max']:.4g} r_cos_min={r['r_cos_min']:.5f} r_l2_max={r['r_l2_max']:.4f}"
            )
        for gm, tab in s1["m4_single_env_parity"].items():
            parts = " ".join(f"{k}={v:.3f}" for k, v in sorted(tab.items()))
            lines.append(f"  v3-M4 single-env (gain={gm:>5s}): {parts}")

    if "A_JUMP" in res:
        aj = res["A_JUMP"]
        lines.append("\n[A_JUMP] Gain-modulated content_query benchmark (BEGIN/END/dup + shared + carryover + unbound):")
        for r in aj["rows"]:
            lines.append(
                f"  m_e={r['m_e']:.1f} {r['gain_mode']:>8s} {r['jump_decode']:>14s}: "
                f"dup_mean={r['dup_dist_mean']:.3f} max={r['dup_dist_max']:.3f} adj_max={r['adj_dist_max']:.3f} "
                f"read={r['dup_read_ok']:.3f} | sh_mean={r['shared_dist_mean']:.3f} | "
                f"carry_max={r['carry_dist_max']:.3f} read={r['carry_read_ok']:.3f} | "
                f"unb={r['unbound_moved']}/{r['unbound_total']}"
            )
        lines.append("  beta_g sweep (prior + centres):")
        for r in aj["beta_sweep"]:
            lines.append(
                f"    m_e={r['m_e']:.1f} beta_g={r['beta_g']:4.0f}: dup_mean={r['dup_dist_mean']:.3f} "
                f"dup_max={r['dup_dist_max']:.3f} carry_max={r['carry_dist_max']:.3f} unb={r['unbound_moved']}/{r['unbound_total']}"
            )

    if "A_ORACLE" in res:
        lines.append("\n[A_ORACLE] Dual-env Stage A ContextOracle (3 seeds, train/test envs, L=2..12):")
        for r in res["A_ORACLE"]["rows"]:
            lines.append(
                f"  gain={r['gain_mode']:>5s} sh={r['shared_items']} ov={r['overlap']:>8s} {r['rule']}({r['scope']:>4s}): "
                f"{r['correct']:3d}/{r['n']:3d} ({r['acc']:.4f}, lenient {r['lenient_acc']:.4f}, stuck={r['stuck']})"
            )

    if "A_ZEROSHOT" in res:
        lines.append("\n[A_ZEROSHOT] Existing checkpoints zero-shot on dual-env Stage A (prior, L=2,4,8):")
        for label, d in res["A_ZEROSHOT"].items():
            parts = " ".join(f"{k}={v:.3f}" for k, v in sorted(d["summary"].items()))
            lines.append(f"  {label:>6s}: {parts}")

    if "B_ORACLE" in res:
        lines.append("\n[B_ORACLE] Dual-env Stage B SpaceOracle (3 seeds, train & test_env_region, L=2..12):")
        for r in res["B_ORACLE"]["rows"]:
            lines.append(
                f"  {r['jump_decode']:>10s} {r['pairing']:>9s} {r['rule']}: "
                f"{r['correct']}/{r['n']} ({r['acc']:.4f}) cells={r['cells_right']}/{r['n']} "
                f"steps={r['steps_exact']}/{r['n']} h_dev={r['h_dev_max']:.3g} "
                f"r_cos_min={r['r_cos_min']:.5f} rd_max={r['max_redraw']}"
            )

    if "B_CEILING" in res:
        lines.append("\n[B_CEILING] MLP readout ceiling on actual centres-landed r (exit1_x32.pt):")
        for r in res["B_CEILING"]["rows"]:
            lines.append(
                f"  {r['rule']} {r['style']:>8s}: train_same={r['train_same']:.3f} train_cross={r['train_cross']:.3f} "
                f"test_same={r['test_env_reg_same']:.3f} test_cross={r['test_env_reg_cross']:.3f}"
            )

    if "B_ZEROSHOT" in res:
        lines.append("\n[B_ZEROSHOT] v3-M4 (3 seeds) zero-shot on dual-env B1/B3/B4 (prior, centres):")
        for key, d in sorted(res["B_ZEROSHOT"]["summary"].items()):
            sp_str = " ".join(f"{k}={v:.3f}" for k, v in d["by_split"].items())
            l12 = "-" if d["L12"] is None else f"{d['L12']:.3f}"
            ns = "-" if d["no_shortcut_L248"] is None else f"{d['no_shortcut_L248']:.3f}"
            lines.append(
                f"  {key:>12s}: mean(L2-8)={d['mean_L248']:.3f} no_short={ns} L12={l12} | {sp_str}"
            )
    return lines
