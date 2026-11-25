"""M2a checks without training, a small overfit, and timing (docs/PLAN.md M2; model spec 8, 9).

    ceiling    the oracle in PFC's place, run through the M2 pipeline: M1's conditions (same random-number keys, so
               the same episodes) shuffled into mixed batches of several (rule, L, D) groups, left-aligned and
               padded. Criteria: per condition, accuracy and oracle steps equal M1's (when M1's run is given); every
               wrong episode has a slot on a non-fixed scaffold point; episode accuracy >= pass_acc in every condition
               once those episodes are left out. (With them, M1's lowest condition per seed is 2 / 128 wrong = 0.984
               on seeds 0 and 1; M1's handoff quotes 0.992, the mean over seeds of the per-seed lowest.)
               Catches padding, scoring and label misalignment.
    imitation  a "perfect imitation" PFC (the oracles' labels as logits scale * one-hot, its own oracle instances) on
               mixed batches of A1-A5: the imitation terms of the loss (command, cue) must be ~0, and the answer term
               ~0 on every episode the oracle answers right. Catches labels taken from the wrong step or mask.
    gradients  a randomly initialized GRU PFC, one backward pass on a mixed batch of A1-A5 (A4 is the only source
               of W_y's gradient): every trained parameter gets a finite, nonzero gradient; no buffer gets one.
               Reported per parameter for the total loss and for each term.
    overfit    training on one fixed small batch (A1, one L and D), with PFC's own choices and fresh labels each step
               (DAgger); the loss should fall close to 0.
    timing     seconds per training step for batches like M2b's (and wider), to estimate M2b's length.

Random-number keys: make_rng(seed, key, ...) with keys disjoint from M1's (0-5 drivers, 10-14 HPC alone, 20-25
recovery).
"""

from __future__ import annotations

import resource
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.m0_check import scaffold_fixed_points
from hpcpfc_lab.tasks.m1_check import DRIVERS, _batch, _conditions, driver_name, on_nonfixed
from hpcpfc_lab.tasks.mixed import merge, sample_mixed
from hpcpfc_lab.tasks.rollout import MixedOraclePFC, episode_losses, losses, rollout, score
from hpcpfc_lab.tasks.seq import RULES, SeqParams, make_batch, make_rng, oracle_steps
from hpcpfc_lab.tasks.train import TrainParams, draw_batch, make_optimizer, make_pfc, train_step, trainable

SHUFFLE_KEY = 30
IMITATION_KEY = 31
GRADIENT_KEY = 32
OVERFIT_KEY = 33
TIMING_KEY = 34
TERMS = ("answer", "cmd", "cue", "activity")


@dataclass(frozen=True)
class M2Params:
    """ceiling_*: episodes per M1 condition, groups per mixed batch, accuracy criterion, A4 scan threshold (None =
    1 / N_s). imitation_*: mixed batches of all rules, logit scale, tolerance of the imitation terms. gradient_*: one
    batch of all rules. overfit_*: the fixed batch (A1) and its training. timing_*: batches timed per setting."""

    ceiling_n: int = 128
    ceiling_groups_per_batch: int = 4
    pass_acc: float = 0.99
    scan_threshold: float | None = None
    imitation_batches: int = 4
    imitation_batch: int = 256
    imitation_lengths: tuple = (2, 3, 4, 6, 8, 12, 16)
    imitation_scale: float = 30.0
    tol_imitation: float = 1e-6
    gradient_batch: int = 64
    gradient_lengths: tuple = (2, 3, 4)
    overfit_rule: str = "A1"
    overfit_L: int = 4
    overfit_D: int = 0
    overfit_batch: int = 16
    overfit_steps: int = 1500
    overfit_lr: float = 1e-3
    overfit_log_every: int = 10
    timing_settings: dict = field(default_factory=dict)
    timing_steps: int = 10
    timing_warmup: int = 2

    @classmethod
    def from_dict(cls, d: dict) -> M2Params:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("imitation_lengths", "gradient_lengths"):
            if k in kw:
                kw[k] = tuple(int(c) for c in kw[k])
        return cls(**kw)


def load_m2_config(path) -> tuple[ModelConfig, SeqParams, TrainParams, M2Params, list[int], dict]:
    raw = load_json(path)
    return (model_config_from_dict(raw["model"], str(path)), SeqParams.from_dict(raw.get("seq", {})),
            TrainParams.from_dict(raw.get("train", {})), M2Params.from_dict(raw.get("m2", {})),
            [int(s) for s in raw["seeds"]], raw)


# --- (a) the oracle through the mixed pipeline ---------------------------------------------------------------

def check_ceiling(model, sp: SeqParams, prm: M2Params, seed: int) -> dict:
    fixed = scaffold_fixed_points(model)
    items = []
    for di, (rule, strat) in enumerate(DRIVERS):
        for L, D, ri, region, ii, item_set in _conditions(sp):
            b = _batch(model, sp, rule, L, D, prm.ceiling_n, make_rng(seed, di, L, D, ri, ii), region, item_set)
            items.append(({"driver": driver_name(rule, strat), "rule": rule, "L": L, "D": D, "region": region,
                           "items": item_set}, b, strat))
    order = make_rng(seed, SHUFFLE_KEY).permutation(len(items))
    rows, Ts = [], []
    for lo in range(0, len(order), prm.ceiling_groups_per_batch):
        chunk = [items[i] for i in order[lo:lo + prm.ceiling_groups_per_batch]]
        mb = merge([c[1] for c in chunk], [c[2] or ("compare" if c[1].rule == "A4" else None) for c in chunk],
                   sp.k_scale)
        pfc = MixedOraclePFC(model, mb, 1.0, prm.scan_threshold)
        with torch.no_grad():
            ro = rollout(model, pfc, mb, labels=False)
        correct = score(ro, mb)["episode_correct"]
        Ts.append(mb.T)
        for (meta, b, _), sl, orc in zip(chunk, mb.slices, pfc.go.oracles):
            ok = correct[sl]
            nonfixed = on_nonfixed(model, b, fixed)
            steps = orc.done_q + 1
            rows.append({**meta, "episode_acc": float(ok.mean()),
                         "episode_acc_fixed": float(ok[~nonfixed].mean()) if (~nonfixed).any() else None,
                         "steps_mean": float(steps.mean()),
                         "steps_max": int(steps.max()), "oracle_steps": oracle_steps(b.rule, b.L), "T": b.T,
                         "batch_T": mb.T, "n_wrong": int((~ok).sum()),
                         "n_wrong_nonfixed": int((~ok & nonfixed).sum())})
    return {"rows": rows, "n_nonfixed": int((~fixed).sum()), "n_batches": len(Ts),
            "padding_frac": float(np.mean([1 - r["T"] / r["batch_T"] for r in rows]))}


def compare_with_m1(rows: list[dict], m1_rows: list[dict]) -> dict:
    """Per-condition differences to M1's ceiling rows (same keys): max |diff| of accuracy and mean steps."""
    key = lambda r: (r["driver"], r["L"], r["D"], r["region"], r["items"])
    ref = {key(r): r for r in m1_rows}
    missing = [key(r) for r in rows if key(r) not in ref]
    both = [(r, ref[key(r)]) for r in rows if key(r) in ref]
    return {"n_compared": len(both), "n_missing": len(missing),
            "max_abs_diff_acc": max(abs(a["episode_acc"] - b["episode_acc"]) for a, b in both) if both else None,
            "max_abs_diff_steps_mean": max(abs(a["steps_mean"] - b["steps_mean"]) for a, b in both) if both else None,
            "max_abs_diff_steps_max": max(abs(a["steps_max"] - b["steps_max"]) for a, b in both) if both else None}


# --- (b) perfect imitation -------------------------------------------------------------------------------------

def check_imitation(model, sp: SeqParams, prm: M2Params, seed: int) -> dict:
    fixed = scaffold_fixed_points(model)
    rng = make_rng(seed, IMITATION_KEY)
    combos = [(r, L, D) for r in RULES for L in prm.imitation_lengths for D in sp.delays]
    rows = []
    for i in range(prm.imitation_batches):
        mb = sample_mixed(rng, combos, prm.imitation_batch, model.cfg.n_items, model.mec.grid.side, sp)
        pfc = MixedOraclePFC(model, mb, prm.imitation_scale, prm.scan_threshold)
        with torch.no_grad():
            ro = rollout(model, pfc, mb, labels=True)
            per = episode_losses(ro, mb)
            tot = losses(ro, mb, 1.0, 0.0)
        sc = score(ro, mb)
        ok = sc["episode_correct"]
        nonfixed = np.concatenate([on_nonfixed(model, g, fixed) for g in mb.groups])
        ans, has_ans = per["answer"]
        ans = ans.numpy()
        rows.append({"batch": i, "B": mb.B, "T": mb.T, "n_groups": len(mb.groups),
                     **{f"loss_{k}": float(v) for k, v in tot.items()},
                     "max_episode_cmd": float(per["cmd"][0].max()), "max_episode_cue": float(per["cue"][0].max()),
                     "max_answer_ce_correct": float(ans[ok & has_ans].max()),
                     "n_wrong": int((~ok).sum()), "n_wrong_nonfixed": int((~ok & nonfixed).sum()),
                     "cmd_agree": sc["cmd_agree"], "cue_agree": sc["cue_agree"],
                     "n_cmd_steps": int((mb.query & mb.valid & mb.aux[None, :]).sum()),
                     "n_cue_steps": int((mb.query & mb.valid & mb.aux[None, :] & ro.lab_cue_used).sum())})
    return {"rows": rows}


# --- (c) gradients of a random PFC -----------------------------------------------------------------------------

def check_gradients(model, sp: SeqParams, tp: TrainParams, prm: M2Params, seed: int) -> dict:
    pfc = make_pfc(model, seed)
    rng = make_rng(seed, GRADIENT_KEY)
    combos = [(r, L, D) for r in RULES for L in prm.gradient_lengths for D in sp.delays]
    mb = sample_mixed(rng, combos, prm.gradient_batch, model.cfg.n_items, model.mec.grid.side, sp)
    ro = rollout(model, pfc, mb, labels=True)
    loss = losses(ro, mb, tp.lambda_aux, model.cfg.activity_cost)
    weight = {"answer": 1.0, "cmd": tp.lambda_aux, "cue": tp.lambda_aux, "activity": model.cfg.activity_cost}
    named = trainable(model, pfc)
    params = [p for _, p in named]
    norms = {}
    for term in ("total",) + TERMS:
        val = loss[term] * (1.0 if term == "total" else weight[term])
        grads = torch.autograd.grad(val, params, retain_graph=True, allow_unused=True)
        norms[term] = [None if g is None else float(g.norm()) for g in grads]
    finite = [bool(torch.isfinite(g).all()) for g in torch.autograd.grad(loss["total"], params, retain_graph=True)]
    buffers = [pre + n for mod, pre in ((model, "hpc."), (pfc, "pfc.")) for n, b in mod.named_buffers()
               if b.requires_grad or b.grad is not None]
    rows = [{"name": n, "shape": list(p.shape), "numel": p.numel(), "finite": finite[i],
             **{f"grad_{t}": norms[t][i] for t in norms},
             "rms_grad_total": (norms["total"][i] or 0.0) / np.sqrt(p.numel())} for i, (n, p) in enumerate(named)]
    return {"rows": rows, "losses": {k: float(v.detach()) for k, v in loss.items()}, "buffers_with_grad": buffers,
            "B": mb.B, "T": mb.T, "rules": sorted({g.rule for g in mb.groups}),
            "n_answer_steps_A4": int(((mb.target >= 0) & mb.valid)[:, np.concatenate(
                [np.full(g.B, g.rule == "A4") for g in mb.groups])].sum())}


# --- (d) overfit one small batch -------------------------------------------------------------------------------

def overfit(model, sp: SeqParams, tp: TrainParams, prm: M2Params, seed: int, log=print) -> dict:
    pfc = make_pfc(model, seed)
    rng = make_rng(seed, OVERFIT_KEY)
    b = make_batch(prm.overfit_rule, prm.overfit_L, prm.overfit_D, prm.overfit_batch, rng, model.cfg.n_items,
                   model.mec.grid.side, sp.regions[tp.region], sp.item_sets[tp.items], sp.query_slack)
    mb = merge([b], [None], sp.k_scale)
    otp = TrainParams(**{**tp.__dict__, "lr": prm.overfit_lr, "batch": prm.overfit_batch})
    opt = make_optimizer(model, pfc, otp)
    hist = []
    for it in range(prm.overfit_steps):
        r = train_step(model, pfc, opt, mb, otp)
        r["step"] = it
        hist.append(r)
        if it % prm.overfit_log_every == 0 or it == prm.overfit_steps - 1:
            log(f"step {it:5d}  total {r['total']:.4g}  answer {r['answer']:.4g}  cmd {r['cmd']:.4g}  "
                f"cue {r['cue']:.4g}  activity {r['activity']:.4g}  episode acc {r['episode_acc']:.3f}  "
                f"cmd agree {r['cmd_agree']:.3f}  |grad| {r['grad_norm']:.3g}")
    return {"history": hist, "batch": {"rule": b.rule, "L": b.L, "D": b.D, "B": b.B, "T": b.T}}


# --- timing ----------------------------------------------------------------------------------------------------

def time_training(model, sp: SeqParams, tp: TrainParams, prm: M2Params, seed: int, log=print) -> dict:
    """Seconds per train_step for each timing setting {name: {rules, lengths, delays, batch}} (torch threads as set
    by the caller). Peak RSS of the process is reported after each setting."""
    rows = []
    for name, s in prm.timing_settings.items():
        stp = TrainParams(**{**tp.__dict__, **{k: (tuple(v) if isinstance(v, list) else v) for k, v in s.items()}})
        pfc = make_pfc(model, seed)
        opt = make_optimizer(model, pfc, stp)
        rng = make_rng(seed, TIMING_KEY)
        times = []
        for it in range(prm.timing_warmup + prm.timing_steps):
            mb = draw_batch(model, sp, stp, rng)
            t0 = time.perf_counter()
            r = train_step(model, pfc, opt, mb, stp)
            dt = time.perf_counter() - t0
            if it >= prm.timing_warmup:
                times.append({"total": dt, "forward": r["t_forward"], "backward": r["t_backward"], "T": mb.T,
                              "groups": len(mb.groups)})
        row = {"setting": name, "rules": list(stp.rules), "lengths": list(stp.lengths), "batch": stp.batch,
               "threads": torch.get_num_threads(),
               "sec_per_step": float(np.mean([t["total"] for t in times])),
               "sec_forward": float(np.mean([t["forward"] for t in times])),
               "sec_backward": float(np.mean([t["backward"] for t in times])),
               "T_mean": float(np.mean([t["T"] for t in times])),
               "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30}
        log(f"{name:>12s}: {row['sec_per_step']:.3f} s/step (forward {row['sec_forward']:.3f}, backward + update "
            f"{row['sec_backward']:.3f}), T {row['T_mean']:.0f}, threads {row['threads']}, peak RSS "
            f"{row['peak_rss_gb']:.2f} GB")
        rows.append(row)
    return {"rows": rows}


CHECKS = ("ceiling", "imitation", "gradients")


def run_checks(cfg: ModelConfig, sp: SeqParams, tp: TrainParams, prm: M2Params, seed: int, checks=None) -> dict:
    model = build_model(cfg, seed)
    out = {}
    for name in checks or CHECKS:
        if name == "ceiling":
            out[name] = check_ceiling(model, sp, prm, seed)
        elif name == "imitation":
            out[name] = check_imitation(model, sp, prm, seed)
        elif name == "gradients":
            out[name] = check_gradients(model, sp, tp, prm, seed)
        else:
            raise ValueError(f"unknown check {name!r}; expected one of {CHECKS}")
    return out


def evaluate(res: dict, prm: M2Params, m1_cmp: dict | None = None) -> dict[str, bool]:
    v = {}
    if "ceiling" in res:
        rows = res["ceiling"]["rows"]
        if m1_cmp is not None:
            v["(a) ceiling: equal to M1 in every condition (acc, steps)"] = (
                m1_cmp["n_missing"] == 0 and m1_cmp["max_abs_diff_acc"] == 0 and m1_cmp["max_abs_diff_steps_mean"] == 0
                and m1_cmp["max_abs_diff_steps_max"] == 0)
        v["(a) ceiling: every wrong episode has a slot on a non-fixed point"] = all(
            r["n_wrong"] == r["n_wrong_nonfixed"] for r in rows)
        v["(a) ceiling: acc >= pass_acc in every condition, non-fixed-point episodes left out"] = all(
            r["episode_acc_fixed"] is None or r["episode_acc_fixed"] >= prm.pass_acc for r in rows)
    if "imitation" in res:
        rows = res["imitation"]["rows"]
        v["(b) imitation: command and cue terms ~ 0"] = all(
            max(r["max_episode_cmd"], r["max_episode_cue"]) < prm.tol_imitation for r in rows)
        v["(b) imitation: answer term ~ 0 on episodes the oracle answers right"] = all(
            r["max_answer_ce_correct"] < prm.tol_imitation for r in rows)
        v["(b) imitation: every wrong episode has a slot on a non-fixed point"] = all(
            r["n_wrong"] == r["n_wrong_nonfixed"] for r in rows)
    if "gradients" in res:
        r = res["gradients"]
        v["(c) gradients: every trained parameter has a finite nonzero gradient"] = all(
            x["finite"] and (x["grad_total"] or 0) > 0 for x in r["rows"])
        v["(c) gradients: no buffer gets a gradient"] = not r["buffers_with_grad"]
    return v
