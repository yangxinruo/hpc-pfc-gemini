"""v3-M3 checks without training (docs/PLAN.md "v3.x 探索线", milestone v3-M3), in the manner of v1.2's M2a
(tasks.m2_check): they separate bugs of the pipeline (mixed batches, labels, loss, scoring) from what training does.

    pipeline   the scripted controller in PFC's place through the new pipeline (tasks.route_mixed, route_rollout) on
               v3-M1's ceiling conditions, the same episodes (the same random keys as tasks.v3_m1_check): every
               (rule, L, delay, region, item set), shuffled and merged a few conditions per mixed batch. Reference:
               v3-M1's own runner (tasks.route_episode.run) on each condition alone, on a model with the preset's
               N_a (reference_n_a) and v3-M1's controller (rejoin "strict"; the pipeline uses the training config's).
               Criteria: the executed commands, cues and given answers are identical step by
               step, so are the scores; every condition is at the ceiling (1.0); the labels agree with what was
               executed; the null weight a_0 differs by rounding only (the training model has fewer CA1 cells)
    imitation  a "perfect imitation" PFC (the controllers' labels as logits scale * one-hot, with controllers of its
               own) on batches of the training distribution: the command, cue and answer terms sit at their floors,
               log(1 + (C - 1) exp(-scale)) for C classes; the event-based scoring gives every episode right
    gradients  a randomly initialized GRU PFC, one backward pass on a training batch, with the gradient paths of
               the training (tasks.route_rollout.SplitGradPFC unless train.imitation_through_hpc): every trained
               parameter gets a finite non-zero gradient, the frozen P_r none. Reported: the gradient norm of each
               loss term on each parameter; the answer term's on the command and cue heads is the path through HPC
               (kept in v3-M3)
    timing     a few optimizer steps on fresh training batches: seconds per step (for the estimate of the runs)

overfit() (scripts/v3_m3_overfit.py) trains on one small fixed batch with every rule until every episode is right.
gradient_paths() (scripts/v3_m3_grad_paths.py) measures, while such a batch is being overfitted, how large each loss
term's gradient through HPC is next to its gradient through PFC alone (why the imitation terms do not take that path).
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.mec import N_COMMANDS
from hpcpfc_lab.tasks.route import RULES, make_route_batch, n_answers
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import RouteOracle, RouteOraclePFC
from hpcpfc_lab.tasks.route_rollout import RouteMixedOraclePFC, SplitGradPFC, loss_masks, losses, rollout, score
from hpcpfc_lab.tasks.route_train import (RouteTrainConfig, draw_batch, make_optimizer, make_route_pfc, setup_exit1,
                                          train_step, trained_params)
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.train import trainable
from hpcpfc_lab.tasks.v3_m1_check import KEY as M1_KEY
from hpcpfc_lab.tasks.v3_m1_check import batch_for, conditions

CHECKS = ("pipeline", "imitation", "gradients", "timing")
KEY = {"pipeline": 60, "imitation": 61, "gradients": 62, "timing": 63, "overfit": 64}
TERMS = ("answer", "cmd", "cue", "activity")


@dataclass(frozen=True)
class V3M3CheckParams:
    """n_per_condition: episodes per condition of the pipeline check (v3-M1's ceiling used 64).
    groups_per_batch: conditions merged into one mixed batch. reference_n_a: CA1 cells of the reference model.
    readout_tol: largest |a_0| difference between the pipeline and the reference that counts as rounding.
    imitation_batches, imitation_scale: batches of the training distribution and the logit scale of the imitation
    check; floor_slack: the terms must be below floor * (1 + floor_slack).
    timing_steps: optimizer steps of the timing check.
    overfit_per_rule, overfit_L, overfit_steps: the fixed batch (episodes per rule, delay 0, B0 one segment) and the
    optimizer steps of the overfit; overfit_tail, overfit_pass: the mean strict accuracy over the last overfit_tail
    steps must be at least overfit_pass."""

    n_per_condition: int = 64
    groups_per_batch: int = 4
    reference_n_a: int = 512
    readout_tol: float = 1e-9
    imitation_batches: int = 4
    imitation_scale: float = 30.0
    floor_slack: float = 0.01
    timing_steps: int = 5
    overfit_per_rule: int = 4
    overfit_L: int = 3
    overfit_steps: int = 5000
    overfit_tail: int = 100
    overfit_pass: float = 0.98

    @classmethod
    def from_dict(cls, d: dict) -> V3M3CheckParams:
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})


def build_training_model(c: RouteTrainConfig, seed: int):
    """The model of a training run of `seed`: the config's model with exit 1 set up as the config says."""
    model = build_model(c.model, seed)
    info = setup_exit1(model, c.exit1, seed)
    return model, info


# ---- pipeline -------------------------------------------------------------------------------------------------------

def check_pipeline(model, c: RouteTrainConfig, prm: V3M3CheckParams, seed: int, rules=RULES) -> dict:
    rp, cp = c.route, c.controller
    ref_cp = dataclasses.replace(cp, rejoin="strict")        # v3-M1's controller, whatever the training labels use
    ref_model = build_model(c.model.replace(n_a=prm.reference_n_a), seed)
    E_fixed = model.cortex.E.detach().cpu().numpy()
    conds = [(ki, rule, *cond) for ki, rule in enumerate(RULES) if rule in rules for cond in conditions(rp, rule)]
    order = make_rng(seed, KEY["pipeline"]).permutation(len(conds))
    rows = []
    for lo in range(0, len(order), prm.groups_per_batch):
        chunk = [conds[i] for i in order[lo:lo + prm.groups_per_batch]]
        groups = [batch_for(model, rp, rule, L, delay, prm.n_per_condition,
                            make_rng(seed, M1_KEY["ceiling"], ki, L, delay, ri, ii), region, items)
                  for ki, rule, L, delay, ri, region, ii, items in chunk]
        mb = merge_routes(groups, E_fixed)
        with torch.no_grad():
            ro = rollout(model, RouteMixedOraclePFC(model, mb, 1.0, cp), mb, labels=True, cp=cp)
        sc = score(ro, mb)
        m = loss_masks(ro, mb)
        for (ki, rule, L, delay, ri, region, ii, items), g, sl in zip(chunk, mb.groups, mb.slices):
            ref, ref_sc = run_and_score(ref_model, RouteOraclePFC(ref_model, RouteOracle(g, ref_model, ref_cp)), g)
            same_run = (np.array_equal(ref.cmd, ro.cmd[:g.T, sl]) and np.array_equal(ref.cue, ro.cue[:g.T, sl])
                        and np.array_equal(ref.pred, ro.pred[:g.T, sl]))
            same_score = (np.array_equal(ref_sc["episode_correct"], sc["episode_correct"][sl])
                          and np.array_equal(ref_sc["lenient_correct"], sc["lenient_correct"][sl])
                          and np.array_equal(ref_sc["answer_step"], sc["answer_step"][sl])
                          and np.array_equal(ref_sc["n_given"], sc["n_given"][sl]))
            labelled = {k: v[:, sl] for k, v in m.items()}
            agree = bool((ro.cmd == ro.lab_cmd)[:, sl][labelled["cmd"]].all()
                         and (ro.cue == ro.lab_cue)[:, sl][labelled["cue"]].all()
                         and (ro.pred == ro.lab_answer)[:, sl][labelled["answer"]].all())
            rows.append({"rule": rule, "L": L, "delay": delay, "region": region, "items": items, "n": g.B,
                         "acc": float(sc["episode_correct"][sl].mean()), "acc_reference": ref_sc["episode_acc"],
                         "lenient_acc": float(sc["lenient_correct"][sl].mean()), "same_run": bool(same_run),
                         "same_score": bool(same_score), "labels_agree": agree,
                         "blank_diff": float(np.abs(ref.blank - ro.blank[:g.T, sl]).max()),
                         "n_answers": int(labelled["answer"].sum()), "T": g.T, "T_batch": mb.T})
    padded = float(np.mean([1 - r["T"] / r["T_batch"] for r in rows]))
    return {"rows": rows, "n_conditions": len(rows), "n_episodes": int(sum(r["n"] for r in rows)),
            "n_different_run": int(sum(not r["same_run"] for r in rows)),
            "n_different_score": int(sum(not r["same_score"] for r in rows)),
            "n_below_ceiling": int(sum(r["acc"] < 1.0 for r in rows)),
            "n_labels_disagree": int(sum(not r["labels_agree"] for r in rows)),
            "min_acc": float(min(r["acc"] for r in rows)), "max_blank_diff": float(max(r["blank_diff"] for r in rows)),
            "padding_frac": padded, "reference_n_a": prm.reference_n_a, "n_a": model.cfg.n_a}


# ---- perfect imitation ----------------------------------------------------------------------------------------------

def floors(n_items: int, scale: float) -> dict:
    """Cross-entropy of logits scale * one-hot against their own argmax: log(1 + (C - 1) exp(-scale))."""
    f = lambda C: float(np.log1p((C - 1) * np.exp(-scale)))
    return {"cmd": f(N_COMMANDS), "cue": f(n_items + 3), "answer": f(n_answers(n_items))}


def check_imitation(model, c: RouteTrainConfig, prm: V3M3CheckParams, seed: int) -> dict:
    rows = []
    for i in range(prm.imitation_batches):
        mb = draw_batch(model, c.route, c.train, make_rng(seed, KEY["imitation"], i))
        with torch.no_grad():
            pfc = RouteMixedOraclePFC(model, mb, prm.imitation_scale, c.controller)
            ro = rollout(model, pfc, mb, labels=True, cp=c.controller)
            ls = losses(ro, mb, c.train.lambda_aux, model.cfg.activity_cost)
        sc = score(ro, mb)
        m = loss_masks(ro, mb)
        rows.append({**{k: float(ls[k]) for k in ("answer", "cmd", "cue")}, "episode_acc": sc["episode_acc"],
                     "lenient_acc": sc["lenient_acc"], "cmd_agree": sc["cmd_agree"], "cue_agree": sc["cue_agree"],
                     "answer_agree": sc["answer_agree"], "n": mb.B, "n_groups": len(mb.groups), "T": mb.T,
                     "rules": sorted({g.rule for g in mb.groups}), "lengths": sorted({g.L for g in mb.groups}),
                     "labelled": {k: int(v.sum()) for k, v in m.items()}})
    fl = floors(model.cfg.n_items, prm.imitation_scale)
    worst = {k: max(r[k] for r in rows) for k in ("answer", "cmd", "cue")}
    return {"rows": rows, "floors": fl, "worst": worst,
            "at_floor": bool(all(worst[k] <= fl[k] * (1 + prm.floor_slack) for k in fl)),
            "min_episode_acc": min(r["episode_acc"] for r in rows),
            "min_agree": min(min(r["cmd_agree"], r["cue_agree"], r["answer_agree"]) for r in rows),
            "rules_seen": sorted({x for r in rows for x in r["rules"]}),
            "lengths_seen": sorted({x for r in rows for x in r["lengths"]})}


# ---- gradients ------------------------------------------------------------------------------------------------------

def check_gradients(model, c: RouteTrainConfig, prm: V3M3CheckParams, seed: int) -> dict:
    pfc = make_route_pfc(model, seed)
    mb = draw_batch(model, c.route, c.train, make_rng(seed, KEY["gradients"]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        ro = rollout(model, pfc if c.train.imitation_through_hpc else SplitGradPFC(pfc), mb, labels=True,
                     cp=c.controller)
    ls = losses(ro, mb, c.train.lambda_aux, model.cfg.activity_cost)
    named = [(n, p) for n, p in trainable(model, pfc) if p.requires_grad]
    frozen = [n for n, p in trainable(model, pfc) if not p.requires_grad]
    params = [p for _, p in named]
    coef = {"answer": 1.0, "cmd": c.train.lambda_aux, "cue": c.train.lambda_aux, "activity": model.cfg.activity_cost}
    norms = {n: {} for n, _ in named}
    for term in TERMS + ("total",):
        value = ls[term] if term == "total" else coef[term] * ls[term]
        grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
        for (n, _), g in zip(named, grads):
            norms[n][term] = None if g is None else float(g.norm())
    total = [v["total"] for v in norms.values()]
    sc = score(ro, mb)
    return {"norms": norms, "frozen": frozen, "n_params": len(named),
            "all_finite_nonzero": bool(all(v is not None and np.isfinite(v) and v > 0 for v in total)),
            "exit1_frozen": "hpc.exit1.weight" in frozen,
            "answer_to_cmd_head": norms["pfc.W_cmd.weight"]["answer"],
            "answer_to_cue_head": norms["pfc.U_c.weight"]["answer"],
            "losses": {k: float(v.detach()) for k, v in ls.items()}, "episode_acc": sc["episode_acc"],
            "cmd_agree": sc["cmd_agree"], "n": mb.B, "T": mb.T, "n_groups": len(mb.groups)}


# ---- timing ---------------------------------------------------------------------------------------------------------

def check_timing(model, c: RouteTrainConfig, prm: V3M3CheckParams, seed: int) -> dict:
    with torch.random.fork_rng(devices=[]):
        pfc = make_route_pfc(model, seed)
        opt = make_optimizer(model, pfc, c.train)
        rng = make_rng(seed, KEY["timing"])
        rows = []
        for _ in range(prm.timing_steps):
            mb = draw_batch(model, c.route, c.train, rng)
            t0 = time.perf_counter()
            r = train_step(model, pfc, opt, mb, c.train, c.controller)
            rows.append({"sec": time.perf_counter() - t0, "forward": r["t_forward"], "backward": r["t_backward"],
                         "T": mb.T, "n_groups": len(mb.groups)})
    mean = lambda k: float(np.mean([r[k] for r in rows[1:] or rows]))        # the first step warms up
    return {"rows": rows, "sec_per_step": mean("sec"), "forward": mean("forward"), "backward": mean("backward"),
            "T": mean("T"), "n_groups": mean("n_groups"), "threads": torch.get_num_threads()}


# ---- all checks, criteria -------------------------------------------------------------------------------------------

def run_v3_m3_checks(c: RouteTrainConfig, prm: V3M3CheckParams, seed: int, checks=CHECKS, log=print,
                     pipeline_rules=RULES) -> dict:
    """pipeline_rules: the rules of the pipeline check (all by default; fewer for a quick run)."""
    model, exit1 = build_training_model(c, seed)
    out = {"exit1": exit1}
    fns = {"pipeline": lambda *a: check_pipeline(*a, rules=pipeline_rules), "imitation": check_imitation,
           "gradients": check_gradients, "timing": check_timing}
    for name in checks:
        t0 = time.perf_counter()
        out[name] = fns[name](model, c, prm, seed)
        log(f"  seed {seed}: {name} done in {time.perf_counter() - t0:.0f} s")
    return out


def criteria(res: dict, prm: V3M3CheckParams) -> dict:
    """Pass / fail of each criterion of one seed's results (module docstring)."""
    v = {}
    if "pipeline" in res:
        p = res["pipeline"]
        v["pipeline: commands, cues and answers identical to v3-M1's runner"] = p["n_different_run"] == 0
        v["pipeline: scores identical"] = p["n_different_score"] == 0
        v["pipeline: every condition at the ceiling 1.0"] = p["n_below_ceiling"] == 0
        v["pipeline: labels agree with what was executed"] = p["n_labels_disagree"] == 0
        v[f"pipeline: a_0 differs by rounding only (<= {prm.readout_tol:g})"] = p["max_blank_diff"] <= prm.readout_tol
    if "imitation" in res:
        i = res["imitation"]
        v["imitation: command, cue and answer terms at their floors"] = i["at_floor"]
        v["imitation: every episode right, every label followed"] = (i["min_episode_acc"] == 1.0
                                                                    and i["min_agree"] == 1.0)
        v["imitation: every rule and training length drawn"] = len(i["rules_seen"]) == len(RULES)
    if "gradients" in res:
        g = res["gradients"]
        v["gradients: every trained parameter has a finite non-zero gradient"] = g["all_finite_nonzero"]
        v["gradients: exit 1's P_r is frozen"] = g["exit1_frozen"]
        v["gradients: the answer term reaches the command and cue heads through HPC (finite)"] = bool(
            g["answer_to_cmd_head"] is not None and np.isfinite(g["answer_to_cmd_head"])
            and g["answer_to_cue_head"] is not None and np.isfinite(g["answer_to_cue_head"]))
    return v


# ---- overfit --------------------------------------------------------------------------------------------------------

def overfit_batch(model, c: RouteTrainConfig, prm: V3M3CheckParams, seed: int):
    """The fixed batch of the overfit: overfit_per_rule episodes of every rule at L = overfit_L, delay 0 (B0: one
    carried segment), training region and objects."""
    rng = make_rng(seed, KEY["overfit"])
    E = model.cortex.E.detach().cpu().numpy()
    groups = [make_route_batch(rule, prm.overfit_L, 1 if rule == "B0" else 0, prm.overfit_per_rule, rng,
                               model.cfg.n_items, c.route, c.train.region, c.train.items, E, c.train.k_range)
              for rule in c.train.rules]
    return merge_routes(groups, E)


def overfit(model, c: RouteTrainConfig, prm: V3M3CheckParams, seed: int, log=print, log_every: int = 100,
            no_hpc_path: bool = False) -> dict:
    """Train a fresh GRU PFC on the fixed batch for overfit_steps steps (PFC's own choices, labels at every step,
    noise and activity cost on, as in training). Returns the history and the summary.
    no_hpc_path (a control): no term's gradient goes back through HPC, the answer term's neither."""
    pfc = make_route_pfc(model, seed)
    opt = make_optimizer(model, pfc, c.train)
    mb = overfit_batch(model, c, prm, seed)
    if no_hpc_path:
        mb = _hard_inputs(mb)
    keys = ("total", "answer", "cmd", "cue", "activity", "episode_acc", "lenient_acc", "cmd_agree", "cue_agree",
            "answer_agree", "grad_norm")
    hist = {k: [] for k in keys}
    for i in range(prm.overfit_steps):
        r = train_step(model, pfc, opt, mb, c.train, c.controller)
        for k in keys:
            hist[k].append(r[k])
        if (i + 1) % log_every == 0 or i == 0:
            log(f"  seed {seed} step {i + 1:5d}  total {r['total']:.4f}  answer {r['answer']:.4f}  cmd {r['cmd']:.4f}  "
                f"cue {r['cue']:.4f}  episode acc {r['episode_acc']:.3f}  agree cmd {r['cmd_agree']:.3f}")
    acc = np.array(hist["episode_acc"])
    right = np.flatnonzero(acc == 1.0)
    tail = float(acc[-prm.overfit_tail:].mean())
    return {"history": hist, "n": mb.B, "T": mb.T, "rules": [g.rule for g in mb.groups], "L": prm.overfit_L,
            "first_all_right": int(right[0]) + 1 if len(right) else None, "tail_acc": tail,
            "final": {k: hist[k][-1] for k in keys}, "pass": bool(tail >= prm.overfit_pass),
            "n_trained_params": int(sum(p.numel() for p in trained_params(model, pfc)))}


# ---- the gradient through HPC, term by term --------------------------------------------------------------------------

def _hard_inputs(mb):
    """mb with every executed command and cue a plain one-hot (StepInput.hard): nothing flows back through HPC."""
    hard_mb = dataclasses.replace(mb, _cache={})
    rows = torch.ones(mb.B, dtype=torch.bool)
    hard_mb.step_input = lambda t, dt=torch.float64, dev=None: dataclasses.replace(mb.step_input(t, dt, dev), hard=rows)
    return hard_mb


def gradient_paths(model, c: RouteTrainConfig, prm: V3M3CheckParams, seed: int, steps: int, every: int,
                   log=print) -> dict:
    """While a fresh GRU PFC is trained on the overfit's fixed batch with no gradient through HPC at all (so that the
    measurement does not depend on the path it measures), every `every` steps: each loss term's gradient on the
    trained parameters through PFC alone ("direct": executed commands and cues as constants) and the rest of its
    gradient on the full straight-through graph ("through HPC": full minus direct), on the same batch and noise.
    Returns rows {"step", "<term>_direct", "<term>_hpc"} for the answer, command and cue terms."""
    pfc = make_route_pfc(model, seed)
    opt = make_optimizer(model, pfc, c.train)
    mb = overfit_batch(model, c, prm, seed)
    hard_mb = _hard_inputs(mb)
    params = trained_params(model, pfc)
    tp_hard = dataclasses.replace(c.train, imitation_through_hpc=True)     # the plain PFC; hard_mb cuts every path

    def term_grads(batch) -> dict:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            ro = rollout(model, pfc, batch, labels=True, cp=c.controller)
        ls = losses(ro, mb, c.train.lambda_aux, model.cfg.activity_cost)
        out = {}
        for k in ("answer", "cmd", "cue"):
            g = torch.autograd.grad(ls[k], params, retain_graph=True, allow_unused=True)
            out[k] = torch.cat([torch.zeros_like(p).ravel() if x is None else x.ravel() for p, x in zip(params, g)])
        return out

    rows = []
    for i in range(steps + 1):
        if i % every == 0:
            full, direct = term_grads(mb), term_grads(hard_mb)
            row = {"step": i}
            for k in ("answer", "cmd", "cue"):
                row[f"{k}_direct"] = float(direct[k].norm())
                row[f"{k}_hpc"] = float((full[k] - direct[k]).norm())
            rows.append(row)
            log(f"  seed {seed} step {i:5d}  " + "  ".join(
                f"{k}: direct {row[k + '_direct']:.3g}, through HPC {row[k + '_hpc']:.3g}" for k in ("answer", "cmd",
                                                                                                    "cue")))
        if i < steps:
            train_step(model, pfc, opt, hard_mb, tp_hard, c.controller)
    return {"rows": rows, "n": mb.B, "T": mb.T}
