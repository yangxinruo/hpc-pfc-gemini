"""Stage II-2a: training a GRU PFC on the two-environment context route tasks (A2, B0, B2; task spec v2.1).

Reuses the rollout, SplitGradPFC, loss, optimizer, exit1, and curriculum mechanics of tasks.route_train, while adding:
  - two-environment ContextBatch sampling across (rule, scope, L, delay)
  - lossless zero-initialized widening from v3-M3 checkpoints (TOKEN_DIM=14, blank_strict=False) or Step-1 context
    checkpoints (TOKEN_DIM=15, blank_strict=False) to Step-1 / Step-2 context PFCs (TOKEN_DIM=15, blank_strict=False/True)
  - stratified evaluation across train, test_env (unseen envs 16..31), test_region, test_items, and test_env_region,
    with accuracy broken down by the four site classes (shared, own_only, other_only, empty) and B2 diff_scope.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.config import PRESETS, ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.paths import runs_root
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks import curriculum as cur
from hpcpfc_lab.tasks.curriculum import CurriculumParams, CurriculumState
from hpcpfc_lab.tasks.m2_train import load_params, save_checkpoint, spread
from hpcpfc_lab.tasks.route import TOKEN_DIM, RouteParams
from hpcpfc_lab.tasks.route_context import (
    CONTEXT_RULES,
    SCOPES,
    SITE_CLASSES,
    TOKEN_DIM_CONTEXT,
    ContextParams,
    make_context_batch,
)
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch, merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_rollout import HPC_GRADS, loss_masks, rollout, score
from hpcpfc_lab.tasks.route_train import (
    EVAL_KEY,
    FINAL_KEY,
    HISTORY_KEYS,
    TRAIN_KEY,
    RouteRunParams,
    RouteTrainParams,
    _nanmean,
    _noise_seed,
    _strip_docs,
    delay_of,
    make_optimizer,
    n_delays,
    new_history,
    train_step,
)
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.train import trainable

STREAM = 35     # distinct random-stream suffix for v3.5 context training


# ---- configuration --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ContextTrainParams(RouteTrainParams):
    """RouteTrainParams extended with context scopes and environment set."""

    rules: tuple = CONTEXT_RULES
    scopes: tuple = ("any",)
    env_set: str = "train"

    def __post_init__(self):
        super().__post_init__()
        for r in self.rules:
            if r not in CONTEXT_RULES:
                raise ValueError(f"unknown context rule {r!r}; expected subset of {CONTEXT_RULES}")
        for s in self.scopes:
            if s not in SCOPES:
                raise ValueError(f"unknown scope {s!r}; expected subset of {SCOPES}")
        if not self.scopes:
            raise ValueError("need at least one scope")

    @classmethod
    def from_dict(cls, d: dict) -> ContextTrainParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("rules", "lengths", "scopes"):
            if k in kw:
                kw[k] = tuple(kw[k])
        return cls(**kw)


DEFAULT_CONTEXT_SPLITS = {
    "train": {"region": "train", "items": "train", "env_set": "train"},
    "test_env": {"region": "train", "items": "train", "env_set": "test"},
    "test_region": {"region": "test", "items": "train", "env_set": "train"},
    "test_items": {"region": "train", "items": "test", "env_set": "train"},
    "test_env_region": {"region": "test", "items": "train", "env_set": "test"},
}


@dataclass(frozen=True)
class ContextEvalParams:
    lengths: tuple = (2, 4, 8, 12)
    splits: dict = field(default_factory=lambda: {k: dict(v) for k, v in DEFAULT_CONTEXT_SPLITS.items()})
    periodic_splits: tuple | None = ("train", "test_env")
    curriculum_split: str = "train"
    every: int = 100
    n: int = 32
    final_n: int = 64
    batch_max: int = 64

    @classmethod
    def from_dict(cls, d: dict) -> ContextEvalParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "lengths" in kw:
            kw["lengths"] = tuple(int(L) for L in kw["lengths"])
        if "splits" in kw:
            kw["splits"] = {k: dict(v) for k, v in kw["splits"].items() if not k.startswith("_")}
        if kw.get("periodic_splits") is not None:
            kw["periodic_splits"] = tuple(kw["periodic_splits"])
        return cls(**kw)


@dataclass(frozen=True)
class AnnealParams:
    """steps: steps after the stop rule at lr * lr_scale (0: no annealing)."""

    steps: int = 0
    lr_scale: float = 0.1

    @classmethod
    def from_dict(cls, d: dict) -> AnnealParams:
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})


@dataclass(frozen=True)
class ContextTrainConfig:
    model: ModelConfig
    route: RouteParams
    context: ContextParams
    controller: ControllerParams
    train: ContextTrainParams
    curriculum: CurriculumParams
    anneal: AnnealParams
    eval: ContextEvalParams
    run: RouteRunParams
    exit1: dict
    init: dict
    seeds: list
    raw: dict


def load_context_train_config(path_or_raw) -> ContextTrainConfig:
    raw = load_json(path_or_raw) if isinstance(path_or_raw, (str, Path)) else path_or_raw
    preset = raw.get("preset", "v3.5")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    cfg = model_config_from_dict({**PRESETS[preset], **_strip_docs(raw.get("model", {}))}, "route_context_train")
    return ContextTrainConfig(
        model=cfg,
        route=RouteParams.from_dict(raw.get("route", {})),
        context=ContextParams.from_dict(raw.get("context", {})),
        controller=ControllerParams.from_dict(raw.get("controller", {})),
        train=ContextTrainParams.from_dict(raw.get("train", {})),
        curriculum=CurriculumParams.from_dict(raw.get("curriculum", {})),
        anneal=AnnealParams.from_dict(raw.get("anneal", {})),
        eval=ContextEvalParams.from_dict(raw.get("eval", {})),
        run=RouteRunParams.from_dict(raw.get("run", {})),
        exit1=_strip_docs(raw.get("exit1", {})),
        init=_strip_docs(raw.get("init", {})),
        seeds=[int(s) for s in raw.get("seeds", [0])],
        raw=raw,
    )


# ---- PFC creation and lossless checkpoint widening ------------------------------------------------------------------

def make_context_pfc(model, init_seed: int) -> GRUPFC:
    torch.manual_seed(int(init_seed))
    return GRUPFC(model.cfg, model.cortex.E, TOKEN_DIM_CONTEXT, 0)


def init_checkpoint_path(c: ContextTrainConfig, seed: int, init_run: str | Path | None = None) -> Path | None:
    """Resolve init checkpoint path if configured (None when training from scratch)."""
    if init_run is not None:
        return Path(init_run).expanduser() / "checkpoints" / c.init.get("checkpoint", "final.pt")
    runs = c.init.get("runs")
    if not runs:
        return None
    if str(seed) not in runs:
        raise KeyError(f"init.runs has no entry for seed {seed} ({sorted(runs)})")
    return runs_root() / "lab" / runs[str(seed)] / "checkpoints" / c.init.get("checkpoint", "final.pt")


def init_from_checkpoint(path: Path, model, pfc: GRUPFC) -> dict:
    """Load parameters from a v3-M3 (TOKEN_DIM=14, blank_strict=False) or Step-1 context checkpoint
    (TOKEN_DIM=15, blank_strict=False) into `pfc`, zero-initializing any newly added scope or blank_strict input
    columns of pfc.gru.weight_ih."""
    ck = torch.load(path, weights_only=False)
    old = ck["params"]
    params = dict(trainable(model, pfc))
    unknown = sorted(set(old) - set(params))
    if unknown:
        raise KeyError(f"{path}: parameters {unknown} are not in the model")
    cfg = model.cfg
    base_non_tok = (2 * cfg.d_read + cfg.d_r
                    + (1 + int(cfg.blank_to_pfc) + (4 if cfg.heading == "landmark" else 0)))
    info = {"path": str(path), "step": int(ck["step"]), "copied": [], "widened": [],
            "new": sorted(set(params) - set(old))}
    with torch.no_grad():
        for name, value in old.items():
            p = params[name]
            if p.shape == value.shape:
                p.copy_(value)
                info["copied"].append(name)
            elif name == "pfc.gru.weight_ih" and p.shape[0] == value.shape[0] and p.shape[1] > value.shape[1]:
                old_in = value.shape[1]
                # Deduce whether old checkpoint had TOKEN_DIM (14) or TOKEN_DIM_CONTEXT (15), without blank_strict
                if old_in == TOKEN_DIM + base_non_tok:
                    old_tok = TOKEN_DIM
                elif old_in == TOKEN_DIM_CONTEXT + base_non_tok:
                    old_tok = TOKEN_DIM_CONTEXT
                else:
                    raise ValueError(f"{path}: unexpected weight_ih input dim {old_in} (base_non_tok={base_non_tok})")
                new_tok = pfc.token_dim
                if new_tok < old_tok:
                    raise ValueError(f"cannot narrow token_dim {old_tok} -> {new_tok}")
                p.zero_()
                p[:, :old_tok] = value[:, :old_tok]
                p[:, new_tok:new_tok + base_non_tok] = value[:, old_tok:old_tok + base_non_tok]
                info["widened"].append(name)
            else:
                raise ValueError(f"{path}: {name} shape {tuple(value.shape)} incompatible with {tuple(p.shape)}")
    return info


# ---- batch sampling -------------------------------------------------------------------------------------------------

def rule_scope_pairs(rules: tuple, scopes: tuple) -> list[tuple[str, str]]:
    """All valid (rule, scope) pairs: A2 always uses scope='any'; B0 and B2 use every scope in `scopes`."""
    out = []
    for r in rules:
        for sc in (("any",) if r == "A2" else scopes):
            out.append((r, sc))
    return out


def context_combos(rules: tuple, scopes: tuple, lengths: tuple, rp: RouteParams) -> list[tuple[str, str, int, int]]:
    combos = []
    for r, sc in rule_scope_pairs(rules, scopes):
        delays = rp.b0_segments if r == "B0" else rp.delays
        for L in lengths:
            for d in delays:
                combos.append((r, sc, int(L), int(d)))
    return combos


def draw_batch(model, c: ContextTrainConfig, rng: np.random.Generator,
               lengths: tuple | None = None) -> RouteMixedBatch:
    tp, rp, cp = c.train, c.route, c.context
    combos = context_combos(tp.rules, tp.scopes, tp.lengths if lengths is None else lengths, rp)
    counts = np.bincount(rng.integers(len(combos), size=int(tp.batch)), minlength=len(combos))
    E_np = model.cortex.E.detach().cpu().numpy()
    groups = []
    for (rule, sc, L, delay), n in zip(combos, counts):
        if n == 0:
            continue
        n_diff = None
        if rule == "B2":
            want = cp.b2_diff_scope_frac * n
            n_diff = int(np.floor(want)) + int(rng.random() < want - np.floor(want))
        groups.append(make_context_batch(
            rule, L, delay, int(n), rng, model.cfg.n_items, rp, cp,
            region=tp.region, items=tp.items, env_set=tp.env_set, scope=sc, E=E_np, n_diff=n_diff,
        ))
    return merge_routes(groups, E_np, token_dim=TOKEN_DIM_CONTEXT)


# ---- evaluation -----------------------------------------------------------------------------------------------------

def eval_conditions(ep: ContextEvalParams, rp: RouteParams, rules: tuple, scopes: tuple,
                    splits=None) -> list[dict]:
    out = []
    pairs = rule_scope_pairs(rules, scopes)
    for split, spec in ep.splits.items():
        if splits is not None and split not in splits:
            continue
        lo, hi = rp.item_sets[spec["items"]]
        for L in ep.lengths:
            if hi - lo < 2 * L:
                continue
            for rule, sc in pairs:
                out.append({
                    "split": split, "L": int(L), "rule": rule, "scope": sc,
                    "region": spec["region"], "items": spec["items"], "env_set": spec["env_set"],
                })
    return out


def _rs_key(rule: str, scope: str, multi_scope: bool) -> str:
    return f"{rule}_{scope}" if multi_scope else rule


def run_eval(model, pfc, c: ContextTrainConfig, conds: list[dict], counts: list[int],
             rng: np.random.Generator, noise_seed: int, keep_episodes: bool = False) -> list[dict]:
    rp, ctx_prm, ep = c.route, c.context, c.eval
    E_fixed = model.cortex.E.detach().cpu().numpy()
    groups = []
    for ci, cond in enumerate(conds):
        for di, n in enumerate(counts):
            left = int(n)
            delay = delay_of(rp, cond["rule"], di)
            while left > 0:
                b = make_context_batch(
                    cond["rule"], cond["L"], delay, min(left, ep.batch_max), rng, model.cfg.n_items,
                    rp, ctx_prm, region=cond["region"], items=cond["items"], env_set=cond["env_set"],
                    scope=cond["scope"], E=E_fixed,
                )
                groups.append((ci, di, delay, b))
                left -= b.B
    groups.sort(key=lambda g: g[3].T)
    packs, pack, size = [], [], 0
    for g in groups:
        if size + g[3].B > ep.batch_max and pack:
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
            mb = merge_routes([g[3] for g in pack], E_fixed, token_dim=TOKEN_DIM_CONTEXT)
            ro = rollout(model, pfc, mb, labels=True, cp=c.controller)
            sc = score(ro, mb)
            m = loss_masks(ro, mb)["cmd"]
            agree = ((ro.cmd == ro.lab_cmd) & m).sum(axis=0)
            labelled = m.sum(axis=0)
            for (ci, di, delay, b), sl in zip(pack, mb.slices):
                row = acc.setdefault((ci, di), {
                    "delay": delay, "n": 0, "correct": 0, "answered": 0, "agree": 0, "labelled": 0,
                    "n_diff": 0, "correct_diff": 0,
                    **{f"n_{cls}": 0 for cls in SITE_CLASSES},
                    **{f"correct_{cls}": 0 for cls in SITE_CLASSES},
                    "ok": [], "site_class": [], "diff_scope": [],
                })
                ok = sc["episode_correct"][sl]
                row["n"] += b.B
                row["correct"] += int(ok.sum())
                row["answered"] += int((sc["answer_step"][sl] >= 0).sum())
                row["agree"] += int(agree[sl].sum())
                row["labelled"] += int(labelled[sl].sum())
                for cls_i, cls_name in enumerate(SITE_CLASSES):
                    cm = b.site_class == cls_i
                    row[f"n_{cls_name}"] += int(cm.sum())
                    row[f"correct_{cls_name}"] += int(ok[cm].sum())
                if b.rule == "B2":
                    row["n_diff"] += int(b.diff_scope.sum())
                    row["correct_diff"] += int(ok[b.diff_scope].sum())
                if keep_episodes:
                    row["ok"] += ok.astype(int).tolist()
                    row["site_class"] += b.site_class.tolist()
                    if b.rule == "B2":
                        row["diff_scope"] += b.diff_scope.astype(int).tolist()

    rows = []
    for (ci, di), r in sorted(acc.items()):
        cond = conds[ci]
        out = {
            "split": cond["split"], "L": cond["L"], "rule": cond["rule"], "scope": cond["scope"],
            "region": cond["region"], "items": cond["items"], "env_set": cond["env_set"],
            "delay": int(r["delay"]), "delay_index": di,
            "n": r["n"], "correct": r["correct"], "answered": r["answered"],
            "acc": r["correct"] / max(r["n"], 1),
            "cmd_agree": r["agree"] / r["labelled"] if r["labelled"] else None,
        }
        for cls_name in SITE_CLASSES:
            out[f"n_{cls_name}"] = r[f"n_{cls_name}"]
            out[f"correct_{cls_name}"] = r[f"correct_{cls_name}"]
        if cond["rule"] == "B2":
            out["n_diff"] = r["n_diff"]
            out["correct_diff"] = r["correct_diff"]
        if keep_episodes:
            out["ok"] = r["ok"]
            out["site_class"] = r["site_class"]
            if cond["rule"] == "B2":
                out["diff_scope"] = r["diff_scope"]
        rows.append(out)
    return rows


def pooled_context(rows: list[dict], num: str = "correct", den: str = "n") -> dict:
    tot = {}
    for r in rows:
        if r.get(num) is None or r.get(den) is None:
            continue
        t = tot.setdefault((r["split"], r["rule"], r["scope"], r["L"]), [0, 0])
        t[0] += r[num]
        t[1] += r[den]
    return {k: c / n for k, (c, n) in tot.items() if n > 0}


def periodic_eval(model, pfc, c: ContextTrainConfig, seed: int, step: int) -> dict:
    t0 = time.perf_counter()
    conds = eval_conditions(c.eval, c.route, c.train.rules, c.train.scopes, c.eval.periodic_splits)
    rows = run_eval(model, pfc, c, conds, spread(c.eval.n, range(n_delays(c.route))),
                    make_rng(seed, EVAL_KEY, step, 0, STREAM), _noise_seed(seed, EVAL_KEY, step, 1, STREAM))
    return {"step": int(step), "rows": rows, "seconds": time.perf_counter() - t0}


def final_eval(model, pfc, c: ContextTrainConfig, seed: int, final_n: int | None = None) -> dict:
    t0 = time.perf_counter()
    n = c.eval.final_n if final_n is None else int(final_n)
    rng = make_rng(seed, FINAL_KEY, 0, STREAM)
    noise_seed = _noise_seed(seed, FINAL_KEY, 1, STREAM)
    rows = []
    for si, split in enumerate(c.eval.splits):
        conds = eval_conditions(c.eval, c.route, c.train.rules, c.train.scopes, splits=(split,))
        if not conds:
            continue
        rows += run_eval(model, pfc, c, conds, [n] * n_delays(c.route), rng, noise_seed + si, keep_episodes=True)
    return {"rows": rows, "seconds": time.perf_counter() - t0}


def format_eval(ev: dict, c: ContextTrainConfig) -> list[str]:
    rows, ep = ev["rows"], c.eval
    acc = pooled_context(rows)
    by_cls = {cls: pooled_context(rows, f"correct_{cls}", f"n_{cls}") for cls in SITE_CLASSES}
    b2_diff = pooled_context(rows, "correct_diff", "n_diff")
    cell = lambda v: f"{v:7.3f}" if v is not None else f"{'-':>7s}"
    pairs = rule_scope_pairs(c.train.rules, c.train.scopes)
    lines = [f"{'':>30s}" + "".join(f"{'L' + str(L):>7s}" for L in ep.lengths)]
    for split in ep.splits:
        for rule, sc in pairs:
            vals = [acc.get((split, rule, sc, L)) for L in ep.lengths]
            if all(v is None for v in vals):
                continue
            tag = f"{split} {rule}({sc})"
            lines.append(f"{tag:>30s}" + "".join(cell(v) for v in vals))
            for cls in SITE_CLASSES:
                cvals = [by_cls[cls].get((split, rule, sc, L)) for L in ep.lengths]
                if any(v is not None for v in cvals):
                    lines.append(f"{tag + ' ' + cls:>30s}" + "".join(cell(v) for v in cvals))
            if rule == "B2":
                dvals = [b2_diff.get((split, rule, sc, L)) for L in ep.lengths]
                if any(v is not None for v in dvals):
                    lines.append(f"{tag + ' diff_scope':>30s}" + "".join(cell(v) for v in dvals))
    return lines


def learned_verdict(rows: list[dict], lengths, criterion: float = 0.95, splits=None) -> dict:
    use = [r for r in rows if r["L"] in lengths and (splits is None or r["split"] in splits)]
    cells = {}
    for (split, rule, sc, L), a in pooled_context(use).items():
        cells[(split, f"{rule}({sc})", L)] = a
    failed = sorted((*k, a) for k, a in cells.items() if a < criterion)
    return {
        "pass": bool(cells) and not failed,
        "min": min(cells.values()) if cells else None,
        "n_cells": len(cells),
        "failed": failed,
        "criterion": criterion,
    }


def final_report(fe: dict, c: ContextTrainConfig, raw: dict, seed: int, res: dict) -> tuple[dict, list[str]]:
    learned = raw.get("learned", {})
    lengths = learned.get("lengths", [L for L in c.eval.lengths if L in c.train.lengths])
    verdict = learned_verdict(fe["rows"], lengths, float(learned.get("criterion", 0.95)),
                              learned.get("splits", ["train", "test_env"]))
    lines = [
        f"final evaluation of seed {seed} at step {res['step']} (stop: {res['stop']}); "
        f"{c.eval.final_n} episodes per (rule, scope, L, delay, split)"
    ]
    lines += format_eval(fe, c)
    low = "-" if verdict["min"] is None else f"{verdict['min']:.3f}"
    lines.append(
        f"learned (L {lengths} >= {verdict['criterion']} on {learned.get('splits', ['train', 'test_env'])}): "
        f"{'YES' if verdict['pass'] else 'NO'}; lowest cell {low} of {verdict['n_cells']}"
    )
    for split, rs, L, a in verdict["failed"][:30]:
        lines.append(f"  below criterion: {split} {rs} L{L} {a:.3f}")
    return verdict, lines


# ---- training loop --------------------------------------------------------------------------------------------------

def train(model, pfc, c: ContextTrainConfig, seed: int, run_dir: Path, resume: bool = False, log=print,
          hours: float | None = None) -> dict:
    tp, cp, ap, ep, rp = c.train, c.curriculum, c.anneal, c.eval, c.run
    pairs = rule_scope_pairs(tp.rules, tp.scopes)
    multi_scope = len(tp.scopes) > 1
    cur_rules = tuple(_rs_key(r, sc, multi_scope) for r, sc in pairs)
    cur_lengths = tuple(L for L in ep.lengths if L in tp.lengths)
    if not cur_lengths:
        raise ValueError(f"no overlap between eval.lengths {ep.lengths} and train.lengths {tp.lengths}")

    run_dir = Path(run_dir)
    ck_dir = run_dir / "checkpoints"
    opt = make_optimizer(model, pfc, tp)
    rng = make_rng(seed, TRAIN_KEY, STREAM)
    cstate, history, evals, step = CurriculumState(), new_history(), [], 0
    stop_rule, anneal_from = None, None
    if resume:
        ck = load_params(ck_dir / "latest.pt", model, pfc, opt)
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        cstate = CurriculumState.from_dict(ck["curriculum"])
        history, evals, step = ck["history"], ck["evals"], ck["step"]
        stop_rule, anneal_from = ck.get("stop_rule"), ck.get("anneal_from")
        for k in HISTORY_KEYS:
            history.setdefault(k, [float("nan")] * len(history["step"]))
        log(f"resumed from step {step}" + ("" if anneal_from is None else f" (annealing since step {anneal_from})"))

    def dump():
        (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
        (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))

    def state_extra(final: bool = False) -> dict:
        out = {"stop_rule": stop_rule, "anneal_from": anneal_from}
        if final:
            out["stop"] = stop
        return out

    stop, paused, t_start = None, False, time.time()
    while True:
        if rp.keep_every and step % rp.keep_every == 0 and not (ck_dir / f"step{step:06d}.pt").exists():
            save_checkpoint(ck_dir / f"step{step:06d}.pt", step, model, pfc, opt, rng, cstate, extra=state_extra())
        if step % ep.every == 0 and (not evals or evals[-1]["step"] != step):
            ev = periodic_eval(model, pfc, c, seed, step)
            acc = pooled_context(ev["rows"])
            train_acc = {
                (_rs_key(r, sc, multi_scope), L): a
                for (s, r, sc, L), a in acc.items() if s == ep.curriculum_split
            }
            # Curriculum check over the evaluated training lengths
            cp_eval = CurriculumParams(
                levels=(cur_lengths,), criterion=cp.criterion, patience=cp.patience,
                consolidate_steps=cp.consolidate_steps, max_steps=cp.max_steps,
                require_pass_at_stop=cp.require_pass_at_stop, fail_check=cp.fail_check,
            )
            chk = cur.check(cp_eval, cstate, step, train_acc, cur_rules)
            ev["curriculum"] = chk
            evals.append(ev)
            log(f"eval step {step}: {ep.curriculum_split} min {chk['min_acc']:.3f} over L {list(cur_lengths)}, "
                f"pass {cstate.streak if chk['pass'] else 0}/{cp.patience}"
                f"{', ' + chk['event'] if chk['event'] else ''} ({ev['seconds']:.1f} s)")
            for line in format_eval(ev, c):
                log("  " + line)
            if chk["event"] == "last_passed":
                log(f"stop rule: passed at step {step}; stop at step {step + cp.consolidate_steps}")
        if anneal_from is None:
            stop_rule = cur.done(cp, cstate, step)
            if stop_rule is not None:
                if ap.steps <= 0:
                    stop = stop_rule
                    break
                anneal_from = step
                for group in opt.param_groups:
                    group["lr"] = tp.lr * ap.lr_scale
                log(f"stop rule: {stop_rule} at step {step}; annealing for {ap.steps} steps at lr "
                    f"{tp.lr * ap.lr_scale:g}")
        if anneal_from is not None and step >= anneal_from + ap.steps:
            stop = f"{stop_rule}+anneal"
            break
        if hours is not None and time.time() - t_start >= hours * 3600:
            paused = True
            break
        mb = draw_batch(model, c, rng)
        t0 = time.perf_counter()
        if anneal_from is not None:
            for group in opt.param_groups:
                group["lr"] = tp.lr * ap.lr_scale
        elif tp.lr_warmup > 0:
            for group in opt.param_groups:
                group["lr"] = tp.lr * min(1.0, (step + 1) / tp.lr_warmup)
        p_force = tp.force_prob(step)
        force = rng.random(mb.B) < p_force if p_force > 0 else None
        r = train_step(model, pfc, opt, mb, tp, c.controller, force)
        rec = {**r, "step": step, "sec": time.perf_counter() - t0, "T": mb.T, "n_groups": len(mb.groups)}
        for k in HISTORY_KEYS:
            v = rec.get(k)
            history[k].append(float("nan") if v is None else v)
        step += 1
        if step % rp.log_every == 0:
            w = slice(-rp.log_every, None)
            m = {k: _nanmean(history[k][w]) for k in ("total", "answer", "cmd", "cue", "episode_acc",
                                                       "cmd_agree", "cue_agree", "answer_agree", "grad_norm", "sec")}
            log(f"step {step:6d}  total {m['total']:.4f}  ans {m['answer']:.4f}  cmd {m['cmd']:.4f}  "
                f"cue {m['cue']:.4f}  acc {m['episode_acc']:.3f}  agree cmd {m['cmd_agree']:.3f} "
                f"cue {m['cue_agree']:.3f} ans {m['answer_agree']:.3f}  |grad| {m['grad_norm']:.3g}  "
                f"{m['sec']:.2f} s/step")
        if step % rp.checkpoint_every == 0:
            save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals, state_extra())
            dump()

    save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals,
                    state_extra(final=not paused))
    dump()
    if paused:
        log(f"paused at step {step}: {hours:g} h elapsed (resume from checkpoints/latest.pt)")
    else:
        save_checkpoint(ck_dir / "final.pt", step, model, pfc, opt, None, None, extra=state_extra(final=True))
        log(f"stopped at step {step}: {stop}")
    return {"step": step, "stop": stop, "anneal_from": anneal_from, "curriculum": cstate.to_dict(), "paused": paused}


def config_summary(c: ContextTrainConfig) -> str:
    tp, cp, ap, ep = c.train, c.curriculum, c.anneal, c.eval
    return (f"rules {list(tp.rules)}, scopes {list(tp.scopes)}, L {list(tp.lengths)}, overlap {c.context.overlap}, "
            f"m_e {c.model.context_gain_sd}, tau_nu {c.model.rls_novelty_tau}, blank_strict {c.model.blank_strict}, "
            f"batch {tp.batch}, lr {tp.lr} (warmup {tp.lr_warmup}), hpc_grad {tp.hpc_grad}; "
            f"stop: {cp.criterion} x {cp.patience} + {cp.consolidate_steps}, max {cp.max_steps}, "
            f"anneal {ap.steps} x {ap.lr_scale}; "
            f"eval every {ep.every}, n {ep.n}, final_n {ep.final_n}, periodic {ep.periodic_splits}")
