"""v2.1-M0 no-training checks (model spec v3.5 section 8.2, T-A through T-F) plus zero-shot m3 baseline.

Checks:
    T-A  Generator: site-class distributions across the 3 overlap modes, B0 class balance, B2 diff_scope share,
         redraw counts, and L = 12 generation.
    T-B  Scripted controller (ContextOracle, Plan A) on PRESETS["v3.5"] across A2/B0/B2, both scopes, 4 site classes,
         and both environment sets (train 0..15, test 16..31).
    T-C  Same episodes evaluated on v3.5 vs v3.4 vs context="paths" vs v3.5 context="off".
    T-D  Standing-on-site readout margins (s, blank a_0, blank_strict a_0^strict) by the 4 site classes.
    T-E  m_e sweep from 0.3 to 1.0: scripted controller accuracy by rule, scope, and site class.
    T-F  Pre-write key novelty nu on study-2 step 0 (same site, switched env) and on all shared sites visited in
         study 2 (verifying 100% >= rls_novelty_tau, i.e., new-key creation).
    M3   Optional zero-shot evaluation of existing v3-M3 checkpoints (widened with 1 zero scope column) on two-env
         "any" A2/B0/B2.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.pfc import GRUPFC, IdlePFC
from hpcpfc_lab.model.step import StepInput, step
from hpcpfc_lab.paths import runs_root
from hpcpfc_lab.tasks.route import TOKEN_DIM, RouteParams, score
from hpcpfc_lab.tasks.route_context import (
    CONTEXT_RULES,
    OVERLAPS,
    SCOPES,
    SITE_CLASSES,
    TOKEN_DIM_CONTEXT,
    ContextParams,
    classify_site,
    make_context_batch,
    region_site_counts,
    site_maps,
)
from hpcpfc_lab.tasks.route_context_oracle import ContextOracle
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOraclePFC
from hpcpfc_lab.tasks.route_train import setup_exit1
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.train import trainable


def _quantiles(arr: list[float] | np.ndarray) -> dict:
    a = np.asarray(arr, dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "min": float(a.min()),
        "p05": float(np.percentile(a, 5)),
        "med": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def _eval_oracle_batch(model, batch, cp: ControllerParams = ControllerParams()) -> dict:
    """Run ContextOracle on one ContextBatch and break down accuracy by site class."""
    orc = ContextOracle(batch, model, cp)
    pfc = RouteOraclePFC(model, orc)
    _, sc = run_and_score(model, pfc, batch)
    ok = sc["episode_correct"]
    by_cls = {}
    for ci, name in enumerate(SITE_CLASSES):
        m = batch.site_class == ci
        if m.any():
            by_cls[name] = {"n": int(m.sum()), "correct": int(ok[m].sum()), "acc": float(ok[m].mean())}
    out = {
        "n": int(batch.B),
        "correct": int(ok.sum()),
        "acc": float(ok.mean()),
        "stuck": int(orc.stuck.sum()),
        "by_class": by_cls,
    }
    if batch.rule == "B2":
        dm = batch.diff_scope
        if dm.any():
            out["diff_scope"] = {"n": int(dm.sum()), "correct": int(ok[dm].sum()), "acc": float(ok[dm].mean())}
        out["mean_skipped_carryover"] = float(orc.n_skipped_carryover.mean())
    return out


# ---- T-A: generator -------------------------------------------------------------------------------------------------

def check_ta(seeds: list[int], rp: RouteParams, n_per: int = 32, lengths: tuple = (2, 4, 8, 12)) -> dict:
    """T-A: generator site-class counts, B0 class balance, B2 diff_scope share, redraw counts, and L = 12."""
    n_items = 100
    rows = []
    max_redraw_seen = 0
    for overlap in OVERLAPS:
        cp = ContextParams(overlap=overlap)
        for L in lengths:
            rng = make_rng(seeds[0], 210, OVERLAPS.index(overlap), L)
            counts_acc = {c: [] for c in SITE_CLASSES}
            b0_cls = {c: 0 for c in SITE_CLASSES}
            b2_diff = {"any": [], "this": []}
            redraws = []
            for rule in CONTEXT_RULES:
                scopes = ("any",) if rule == "A2" else SCOPES
                delay = 2 if rule == "B0" else 0
                for sc in scopes:
                    batch = make_context_batch(rule, L, delay, n_per, rng, n_items, rp, cp,
                                               region="train", items="train", env_set="train", scope=sc,
                                               E=np.ones((n_items + 3, 128)) / np.sqrt(128))
                    redraws.extend(batch.n_redraws.tolist())
                    max_redraw_seen = max(max_redraw_seen, int(batch.n_redraws.max()))
                    if rule == "B0" and sc == "any":
                        for b in range(batch.B):
                            rc = region_site_counts(batch.route1[b], batch.route2[b], bool(batch.query_is_e2[b]),
                                                    batch.cols, rp.n_sites)
                            for c in SITE_CLASSES:
                                counts_acc[c].append(rc[c])
                        for ci, c in enumerate(SITE_CLASSES):
                            b0_cls[c] += int((batch.site_class == ci).sum())
                    if rule == "B2":
                        b2_diff[sc].append(float(batch.diff_scope.mean()))
            rows.append({
                "overlap": overlap,
                "L": int(L),
                "region_mean_counts": {c: float(np.mean(counts_acc[c])) for c in SITE_CLASSES},
                "b0_stop_class_counts": b0_cls,
                "b2_diff_scope_frac": {sc: float(np.mean(v)) for sc, v in b2_diff.items()},
                "redraw_max": int(max(redraws)),
                "redraw_mean": float(np.mean(redraws)),
            })
    return {"pass": max_redraw_seen <= 100, "max_redraw_seen": max_redraw_seen, "rows": rows}


# ---- T-B: scripted controller on v3.5 -------------------------------------------------------------------------------

def check_tb(seeds: list[int], rp: RouteParams, n_per: int = 24, lengths: tuple = (2, 4, 8)) -> dict:
    """T-B: ContextOracle on PRESETS['v3.5'] across all rules, scopes, site classes, and env sets (train/test)."""
    cfg = preset_config("v3.5")
    ctx_prm = ContextParams(overlap="random")
    cp = ControllerParams(rejoin="direct")
    rows = []
    all_pass = True
    total_n, total_ok = 0, 0
    for seed in seeds:
        model = build_model(cfg, seed)
        E_np = model.cortex.E.detach().cpu().numpy()
        rng = make_rng(seed, 211)
        for env_set in ("train", "test"):
            for L in lengths:
                for rule in CONTEXT_RULES:
                    scopes = ("any",) if rule == "A2" else SCOPES
                    delay = 2 if rule == "B0" else 0
                    for sc in scopes:
                        batch = make_context_batch(rule, L, delay, n_per, rng, cfg.n_items, rp, ctx_prm,
                                                   region="train", items="train", env_set=env_set, scope=sc, E=E_np)
                        res = _eval_oracle_batch(model, batch, cp)
                        total_n += res["n"]
                        total_ok += res["correct"]
                        if res["correct"] != res["n"]:
                            all_pass = False
                        rows.append({"seed": seed, "env_set": env_set, "L": L, "rule": rule, "scope": sc, **res})
    return {"pass": all_pass, "total_n": total_n, "total_correct": total_ok,
            "overall_acc": total_ok / max(total_n, 1), "rows": rows}


# ---- T-C: arm comparison (v3.5 vs v3.4 vs paths vs v3.5 ctx_off) ----------------------------------------------------

def check_tc(seeds: list[int], rp: RouteParams, n_per: int = 32, L: int = 6) -> dict:
    """T-C: same episodes run on v3.5, v3.4, context='paths', and v3.5 context='off'."""
    arms = {
        "v3.5": preset_config("v3.5"),
        "v3.4": preset_config("v3.4"),
        "paths": preset_config("v3.4", context="paths"),
        "v3.5_ctx_off": preset_config("v3.5", context="off", item_cleanup="off"),
    }
    ctx_prm = ContextParams(overlap="random")
    cp = ControllerParams(rejoin="direct")
    agg = {arm: {} for arm in arms}

    for seed in seeds:
        models = {name: build_model(cfg, seed) for name, cfg in arms.items()}
        E_np = models["v3.5"].cortex.E.detach().cpu().numpy()
        rng = make_rng(seed, 212)
        batches = []
        for rule in CONTEXT_RULES:
            scopes = ("any",) if rule == "A2" else SCOPES
            delay = 2 if rule == "B0" else 0
            for sc in scopes:
                b = make_context_batch(rule, L, delay, n_per, rng, 100, rp, ctx_prm,
                                       region="train", items="train", env_set="train", scope=sc, E=E_np)
                batches.append((rule, sc, b))

        for arm_name, model in models.items():
            for rule, sc, batch in batches:
                res = _eval_oracle_batch(model, batch, cp)
                key = f"{rule}_{sc}"
                rec = agg[arm_name].setdefault(key, {"n": 0, "correct": 0, "by_class": {}})
                rec["n"] += res["n"]
                rec["correct"] += res["correct"]
                for cls, d in res["by_class"].items():
                    c_rec = rec["by_class"].setdefault(cls, {"n": 0, "correct": 0})
                    c_rec["n"] += d["n"]
                    c_rec["correct"] += d["correct"]

    summary = {}
    for arm_name, table in agg.items():
        summary[arm_name] = {}
        for key, rec in table.items():
            summary[arm_name][key] = {
                "n": rec["n"],
                "acc": rec["correct"] / max(rec["n"], 1),
                "by_class": {cls: {"n": d["n"], "acc": d["correct"] / max(d["n"], 1)}
                             for cls, d in rec["by_class"].items()},
            }

    # Verify core predictions of spec 5.6:
    # 1) v3.5 == 1.0 everywhere; 2) paths == 1.0 on A2 and B0_this, and 0.0 on B0_any other_only;
    # 3) v3.4 fails on shared sites / B0_this other_only.
    v35_ok = all(v["acc"] == 1.0 for v in summary["v3.5"].values())
    paths_b0_any_other = summary["paths"]["B0_any"]["by_class"].get("other_only", {}).get("acc", 1.0)
    paths_ok = (summary["paths"]["A2_any"]["acc"] == 1.0
                and summary["paths"]["B0_this"]["acc"] == 1.0
                and paths_b0_any_other == 0.0)
    v34_shared_a2 = summary["v3.4"]["A2_any"]["by_class"].get("shared", {}).get("acc", 1.0)
    v34_b0_this_other = summary["v3.4"]["B0_this"]["by_class"].get("other_only", {}).get("acc", 1.0)
    v34_ok = v34_shared_a2 < 0.7 and v34_b0_this_other < 0.1
    return {"pass": bool(v35_ok and paths_ok and v34_ok), "summary": summary}


# ---- T-D: standing-on-site readout margins --------------------------------------------------------------------------

@torch.no_grad()
def check_td(seeds: list[int], rp: RouteParams, n_ep: int = 24, L: int = 6) -> dict:
    """T-D: s, blank (a_0), and blank_strict (a_0^strict) standing on all 32 region sites under e_q, by site class."""
    cfg = preset_config("v3.5")
    ctx_prm = ContextParams(overlap="random")
    vals = {c: {"s": [], "blank": [], "blank_strict": []} for c in SITE_CLASSES}

    for seed in seeds:
        model = build_model(cfg, seed)
        E_np = model.cortex.E.detach().cpu().numpy()
        rng = make_rng(seed, 213)
        batch = make_context_batch("B0", L, 1, n_ep, rng, cfg.n_items, rp, ctx_prm,
                                   region="train", items="train", env_set="train", scope="any", E=E_np)
        dt, dev = cfg.torch_dtype, model.cortex.E.device
        pfc = IdlePFC(batch.B, cfg.n_vocab, dt)
        st = model.init_state(batch.start, env=torch.as_tensor(batch.env[0], dtype=torch.long, device=dev))
        for t in range(batch.n_study):
            st, _ = step(model, pfc, st, batch.step_input(t, dt, dev))

        # Probe every site in the region under env_q
        lo, hi = batch.cols
        env_q_t = torch.as_tensor(batch.env_q, dtype=torch.long, device=dev)
        zeros_x = torch.zeros(batch.B, cfg.n_s, dtype=dt, device=dev)
        site_coords = [(ix, iy) for ix in range(lo, hi) for iy in range(rp.n_sites)]
        maps = [site_maps(batch.route1[b], batch.tokens1[b], batch.route2[b], batch.tokens2[b],
                          bool(batch.query_is_e2[b])) for b in range(batch.B)]
        for ix, iy in site_coords:
            cell = rp.cells(np.array([[ix, iy]])).repeat(batch.B, axis=0)
            g = model.mec.encode(cell)
            h = model.ca3.address(g)
            a = model.ca1_activity(h, env_q_t)
            rd = st.mem.read(a, zeros_x)
            bs = model._blank_strict(rd.s).cpu().numpy()
            s_np = rd.s.cpu().numpy()
            bl_np = rd.blank.cpu().numpy()
            for b in range(batch.B):
                cls = classify_site((ix, iy), maps[b][0], maps[b][1])
                vals[cls]["s"].append(float(s_np[b]))
                vals[cls]["blank"].append(float(bl_np[b]))
                vals[cls]["blank_strict"].append(float(bs[b]))

    stats = {c: {k: _quantiles(v) for k, v in d.items()} for c, d in vals.items()}
    own_s_min = min(stats["shared"]["s"]["min"], stats["own_only"]["s"]["min"])
    other_s_max = stats["other_only"]["s"]["max"]
    other_s_min = stats["other_only"]["s"]["min"]
    empty_s_max = stats["empty"]["s"]["max"]
    own_bs_max = max(stats["shared"]["blank_strict"]["max"], stats["own_only"]["blank_strict"]["max"])
    other_bs_min = stats["other_only"]["blank_strict"]["min"]
    other_bl_max = stats["other_only"]["blank"]["max"]
    empty_bl_min = stats["empty"]["blank"]["min"]
    sep_s = own_s_min > other_s_max and other_s_min > empty_s_max
    sep_strict = own_bs_max < 0.5 < other_bs_min
    sep_blank = other_bl_max < 0.5 < empty_bl_min
    return {
        "pass": bool(sep_s and sep_strict and sep_blank),
        "margins": {
            "own_s_min": own_s_min, "other_s_max": other_s_max, "other_s_min": other_s_min,
            "own_blank_strict_max": own_bs_max, "other_blank_strict_min": other_bs_min,
            "other_blank_max": other_bl_max, "empty_blank_min": empty_bl_min,
        },
        "stats": stats,
    }


# ---- T-E: m_e sweep -------------------------------------------------------------------------------------------------

def check_te(seeds: list[int], rp: RouteParams, m_values: tuple = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0),
             n_per: int = 24, L: int = 6) -> dict:
    """T-E: sweep context_gain_sd from 0.3 to 1.0 and report ContextOracle accuracy by rule, scope, and site class."""
    ctx_prm = ContextParams(overlap="random")
    cp = ControllerParams(rejoin="direct")
    rows = []
    for m_e in m_values:
        cfg = preset_config("v3.5", context_gain_sd=float(m_e))
        agg = {}
        for seed in seeds:
            model = build_model(cfg, seed)
            E_np = model.cortex.E.detach().cpu().numpy()
            rng = make_rng(seed, 214)
            for rule in CONTEXT_RULES:
                scopes = ("any",) if rule == "A2" else SCOPES
                delay = 2 if rule == "B0" else 0
                for sc in scopes:
                    batch = make_context_batch(rule, L, delay, n_per, rng, cfg.n_items, rp, ctx_prm,
                                               region="train", items="train", env_set="train", scope=sc, E=E_np)
                    res = _eval_oracle_batch(model, batch, cp)
                    key = f"{rule}_{sc}"
                    rec = agg.setdefault(key, {"n": 0, "correct": 0, "by_class": {}})
                    rec["n"] += res["n"]
                    rec["correct"] += res["correct"]
                    for cls, d in res["by_class"].items():
                        c_rec = rec["by_class"].setdefault(cls, {"n": 0, "correct": 0})
                        c_rec["n"] += d["n"]
                        c_rec["correct"] += d["correct"]
        row = {"m_e": float(m_e), "overall_acc": sum(v["correct"] for v in agg.values()) / sum(v["n"] for v in agg.values())}
        for key, rec in agg.items():
            row[key] = rec["correct"] / max(rec["n"], 1)
            row[f"{key}_by_class"] = {cls: d["correct"] / max(d["n"], 1) for cls, d in rec["by_class"].items()}
        rows.append(row)
    m05 = next((r for r in rows if abs(r["m_e"] - 0.5) < 1e-9), None)
    return {"pass": bool(m05 is not None and m05["overall_acc"] == 1.0), "rows": rows}


# ---- T-F: study-2 novelty check -------------------------------------------------------------------------------------

@torch.no_grad()
def check_tf(seeds: list[int], rp: RouteParams, n_ep: int = 32, L: int = 8) -> dict:
    """T-F: pre-write key novelty nu on study-2 step 0 (R1[-1] switched to E2) and all shared sites in study 2."""
    cfg = preset_config("v3.5")
    ctx_prm = ContextParams(overlap="random")
    step0_nu = []
    shared_nu = []
    n_created_step0, n_total_step0 = 0, 0
    n_created_shared, n_total_shared = 0, 0

    for seed in seeds:
        model = build_model(cfg, seed)
        E_np = model.cortex.E.detach().cpu().numpy()
        rng = make_rng(seed, 215)
        batch = make_context_batch("B0", L, 1, n_ep, rng, cfg.n_items, rp, ctx_prm,
                                   region="train", items="train", env_set="train", scope="any", E=E_np)
        dt, dev = cfg.torch_dtype, model.cortex.E.device
        pfc = IdlePFC(batch.B, cfg.n_vocab, dt)
        st = model.init_state(batch.start, env=torch.as_tensor(batch.env[0], dtype=torch.long, device=dev))
        r1_sets = [{(int(p[0]), int(p[1])) for p in batch.route1[b]} for b in range(batch.B)]
        n_s1 = batch.n_study1
        gap = rp.site_gap
        arrival_steps = {n_s1: 0}
        for l in range(1, L + 2):
            arrival_steps[n_s1 + gap * l] = l

        for t in range(batch.n_study):
            st, out = step(model, pfc, st, batch.step_input(t, dt, dev))
            if t in arrival_steps:
                slot = arrival_steps[t]
                nu_np = out.nu.cpu().numpy()
                nc_np = st.new_cell.cpu().numpy()
                for b in range(batch.B):
                    pos = (int(batch.route2[b, slot, 0]), int(batch.route2[b, slot, 1]))
                    if slot == 0:
                        step0_nu.append(float(nu_np[b]))
                        n_total_step0 += 1
                        n_created_step0 += int(nc_np[b] >= 0)
                    elif pos in r1_sets[b]:
                        shared_nu.append(float(nu_np[b]))
                        n_total_shared += 1
                        n_created_shared += int(nc_np[b] >= 0)

    s0_q = _quantiles(step0_nu)
    sh_q = _quantiles(shared_nu)
    all_above = (n_created_step0 == n_total_step0) and (n_created_shared == n_total_shared)
    return {
        "pass": bool(all_above and s0_q["min"] >= cfg.rls_novelty_tau
                     and (sh_q["n"] == 0 or sh_q["min"] >= cfg.rls_novelty_tau)),
        "tau_nu": float(cfg.rls_novelty_tau),
        "step0_created": [n_created_step0, n_total_step0],
        "shared_created": [n_created_shared, n_total_shared],
        "step0_nu": s0_q,
        "shared_nu": sh_q,
    }


# ---- Zero-shot m3 checkpoint diagnostic on two-env "any" ------------------------------------------------------------

def load_m3_widened(path: Path, model, pfc: GRUPFC) -> dict:
    """Load a v3-M3 checkpoint (TOKEN_DIM=14, blank_strict=False) into a widened context GRUPFC (zero-init new cols)."""
    ck = torch.load(path, weights_only=False)
    old = ck["params"]
    params = dict(trainable(model, pfc))
    n_tok_new = pfc.token_dim - TOKEN_DIM
    n_extra_scalar = int(model.cfg.blank_strict)
    with torch.no_grad():
        for name, value in old.items():
            p = params[name]
            if name == "pfc.gru.weight_ih" and p.shape[1] == value.shape[1] + n_tok_new + n_extra_scalar:
                p.zero_()
                p[:, :TOKEN_DIM] = value[:, :TOKEN_DIM]
                rest = value.shape[1] - TOKEN_DIM
                p[:, TOKEN_DIM + n_tok_new:TOKEN_DIM + n_tok_new + rest] = value[:, TOKEN_DIM:]
            elif p.shape == value.shape:
                p.copy_(value)
            else:
                raise ValueError(f"{path}: {name} shape {tuple(value.shape)} vs {tuple(p.shape)}")
    return {"path": str(path), "step": int(ck["step"])}


@torch.no_grad()
def check_m3_zeroshot(seeds: list[int], rp: RouteParams, m3_runs: dict, exit1_spec: dict,
                      n_per: int = 32, lengths: tuple = (2, 4, 8)) -> dict:
    """Zero-training baseline: evaluate existing v3-M3 checkpoints on two-env 'any' A2/B0/B2."""
    cfg = preset_config("v3.5")
    ctx_prm = ContextParams(overlap="random")
    rows = []
    for seed in seeds:
        run_name = m3_runs.get(str(seed))
        if not run_name:
            continue
        ck_path = runs_root() / "lab" / run_name / "checkpoints" / "final.pt"
        if not ck_path.exists():
            continue
        model = build_model(cfg, seed)
        setup_exit1(model, exit1_spec, seed, load=True)
        torch.manual_seed(int(seed))
        pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_CONTEXT, 0)
        load_m3_widened(ck_path, model, pfc)
        E_np = model.cortex.E.detach().cpu().numpy()
        rng = make_rng(seed, 216)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + 21600)
            for env_set in ("train", "test"):
                for L in lengths:
                    for rule in CONTEXT_RULES:
                        delay = 2 if rule == "B0" else 0
                        batch = make_context_batch(rule, L, delay, n_per, rng, cfg.n_items, rp, ctx_prm,
                                                   region="train", items="train", env_set=env_set, scope="any", E=E_np)
                        _, sc = run_and_score(model, pfc, batch)
                        ok = sc["episode_correct"]
                        by_cls = {}
                        for ci, name in enumerate(SITE_CLASSES):
                            m = batch.site_class == ci
                            if m.any():
                                by_cls[name] = {"n": int(m.sum()), "acc": float(ok[m].mean())}
                        rows.append({
                            "seed": seed, "env_set": env_set, "L": L, "rule": rule,
                            "n": batch.B, "acc": float(ok.mean()), "by_class": by_cls,
                        })
    summary = {}
    for rule in CONTEXT_RULES:
        sub = [r for r in rows if r["rule"] == rule]
        if sub:
            summary[rule] = float(np.mean([r["acc"] for r in sub]))
    return {"summary": summary, "rows": rows}


def run_all(cfg_dict: dict) -> dict:
    """Run all configured v2.1-M0 checks and return the full structured results dict."""
    t0 = time.perf_counter()
    seeds = [int(s) for s in cfg_dict.get("seeds", [0, 1, 2])]
    rp = RouteParams.from_dict(cfg_dict.get("route", {}))
    out = {"seeds": seeds}

    out["T-A"] = check_ta(seeds, rp, n_per=int(cfg_dict.get("ta_n", 32)),
                          lengths=tuple(cfg_dict.get("ta_lengths", [2, 4, 8, 12])))
    out["T-B"] = check_tb(seeds, rp, n_per=int(cfg_dict.get("tb_n", 24)),
                          lengths=tuple(cfg_dict.get("tb_lengths", [2, 4, 8])))
    out["T-C"] = check_tc(seeds, rp, n_per=int(cfg_dict.get("tc_n", 32)), L=int(cfg_dict.get("tc_L", 6)))
    out["T-D"] = check_td(seeds, rp, n_ep=int(cfg_dict.get("td_n", 24)), L=int(cfg_dict.get("td_L", 6)))
    out["T-E"] = check_te(seeds, rp, m_values=tuple(cfg_dict.get("te_m_values", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])),
                          n_per=int(cfg_dict.get("te_n", 24)), L=int(cfg_dict.get("te_L", 6)))
    out["T-F"] = check_tf(seeds, rp, n_ep=int(cfg_dict.get("tf_n", 32)), L=int(cfg_dict.get("tf_L", 8)))
    if cfg_dict.get("m3_runs"):
        out["m3_zeroshot"] = check_m3_zeroshot(
            seeds, rp, cfg_dict["m3_runs"], cfg_dict.get("exit1", {}),
            n_per=int(cfg_dict.get("m3_n", 32)), lengths=tuple(cfg_dict.get("m3_lengths", [2, 4, 8])),
        )
    out["seconds"] = time.perf_counter() - t0
    out["all_pass"] = all(out[k]["pass"] for k in ("T-A", "T-B", "T-C", "T-D", "T-E", "T-F"))
    return out


def format_report(res: dict) -> list[str]:
    """Human-readable summary lines for v2.1-M0 checks."""
    lines = [f"v2.1-M0 checks (seeds {res['seeds']}, {res['seconds']:.1f} s): "
             f"{'ALL PASS' if res['all_pass'] else 'SOME FAILED'}"]
    for k in ("T-A", "T-B", "T-C", "T-D", "T-E", "T-F"):
        lines.append(f"  {k}: {'PASS' if res[k]['pass'] else 'FAIL'}")

    ta = res["T-A"]
    lines.append(f"\n[T-A] Generator (max redraws {ta['max_redraw_seen']}):")
    for r in ta["rows"]:
        mc = r["region_mean_counts"]
        lines.append(
            f"  {r['overlap']:>8s} L={r['L']:2d}  sites(sh/own/oth/emp)="
            f"{mc['shared']:.1f}/{mc['own_only']:.1f}/{mc['other_only']:.1f}/{mc['empty']:.1f}  "
            f"b2_diff(any/this)={r['b2_diff_scope_frac']['any']:.2f}/{r['b2_diff_scope_frac']['this']:.2f}  "
            f"redraw_max={r['redraw_max']}"
        )

    tb = res["T-B"]
    lines.append(f"\n[T-B] Scripted controller on v3.5: {tb['total_correct']}/{tb['total_n']} ({tb['overall_acc']:.4f})")
    by_rs = {}
    for r in tb["rows"]:
        k = (r["rule"], r["scope"], r["env_set"])
        rec = by_rs.setdefault(k, [0, 0])
        rec[0] += r["correct"]
        rec[1] += r["n"]
    for (rule, sc, es), (ok, n) in sorted(by_rs.items()):
        lines.append(f"  {rule} {sc:>4s} env={es:>5s}: {ok}/{n} ({ok / n:.4f})")

    tc = res["T-C"]
    lines.append("\n[T-C] Arm comparison (same episodes):")
    for arm, tab in tc["summary"].items():
        parts = [f"{k}={v['acc']:.3f}" for k, v in sorted(tab.items())]
        b0_any_oth = tab["B0_any"]["by_class"].get("other_only", {}).get("acc", float("nan"))
        b0_this_oth = tab["B0_this"]["by_class"].get("other_only", {}).get("acc", float("nan"))
        a2_sh = tab["A2_any"]["by_class"].get("shared", {}).get("acc", float("nan"))
        lines.append(f"  {arm:>12s}: " + "  ".join(parts)
                     + f"  | A2_sh={a2_sh:.3f} B0_any_oth={b0_any_oth:.3f} B0_this_oth={b0_this_oth:.3f}")

    td = res["T-D"]
    lines.append("\n[T-D] Site readout margins:")
    for cls in SITE_CLASSES:
        st = td["stats"][cls]
        lines.append(
            f"  {cls:>10s} (n={st['s']['n']:4d}): "
            f"s=[{st['s']['min']:.3f}, med {st['s']['med']:.3f}, {st['s']['max']:.3f}]  "
            f"a0=[{st['blank']['min']:.4f}, {st['blank']['max']:.4f}]  "
            f"a0_strict=[{st['blank_strict']['min']:.4f}, {st['blank_strict']['max']:.4f}]"
        )

    te = res["T-E"]
    lines.append("\n[T-E] m_e sweep:")
    for r in te["rows"]:
        lines.append(
            f"  m_e={r['m_e']:.1f}: overall={r['overall_acc']:.4f}  "
            f"A2={r['A2_any']:.3f}  B0_any={r['B0_any']:.3f}  B0_this={r['B0_this']:.3f}  "
            f"B2_any={r['B2_any']:.3f}  B2_this={r['B2_this']:.3f}"
        )

    tf = res["T-F"]
    lines.append(
        f"\n[T-F] Study-2 novelty (tau_nu={tf['tau_nu']}): "
        f"step0 created={tf['step0_created'][0]}/{tf['step0_created'][1]} "
        f"nu=[{tf['step0_nu']['min']:.3f}, med {tf['step0_nu']['med']:.3f}, {tf['step0_nu']['max']:.3f}]; "
        f"shared created={tf['shared_created'][0]}/{tf['shared_created'][1]} "
        f"nu=[{tf['shared_nu']['min']:.3f}, med {tf['shared_nu']['med']:.3f}, {tf['shared_nu']['max']:.3f}]"
    )

    if "m3_zeroshot" in res:
        m3 = res["m3_zeroshot"]
        lines.append("\n[M3 zero-shot] Existing v3-M3 checkpoints on two-env 'any' (v3.5 m_e=0.5):")
        for rule, acc in sorted(m3["summary"].items()):
            lines.append(f"  {rule}: {acc:.4f}")
        for seed in res["seeds"]:
            sub = [r for r in m3["rows"] if r["seed"] == seed]
            if not sub:
                continue
            parts = []
            for rule in CONTEXT_RULES:
                rs = [r["acc"] for r in sub if r["rule"] == rule]
                if rs:
                    parts.append(f"{rule}={np.mean(rs):.3f}")
            lines.append(f"  seed {seed}: " + "  ".join(parts))
    return lines
