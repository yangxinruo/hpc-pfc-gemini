"""Unified two-environment training across all 9 Stage A + Stage B tasks (A1, A2, A3, A5, B0, B2, B1, B3, B4).

Combines Stage A two-environment context tasks (tasks.route_context, TOKEN_DIM_CONTEXT -> TOKEN_DIM_DUAL = 18) and
Stage B two-environment spatial tasks (tasks.route_context_space, TOKEN_DIM_DUAL = 18) in one mixed-batch training loop:
  - lossless zero-initialized widening from v3-M4 (TOKEN_DIM_SPACE = 17), v3-M3 (14), or Stage II-2a (15) checkpoints
    via load_dual_widened()
  - exact equal per-rule sampling across all selected Stage A (rule, scope) and Stage B rules
  - stratified evaluation over train, test_env, test_region, test_items, and test_env_region, splitting Stage B by
    same_env vs cross_env (and non-shortcut / me_empty) and Stage A by site classes (and B2 diff_scope), plus an
    optional zero-shot shared_items > 0 duplicate-item probe in final_eval().

Training-label option relabel_early_jump (Claude, dual-env replay, 2026-12-04; off by default): the step of an early
aligning jump that ContextOracle accepts as the arrival (early_trace) is labelled with the jump PFC executed (command
JUMP, cue = that landmark, cue used) instead of the controller's walk label, and enters the loss. This is the early half
of the original repo's relabel_timing (c2', hpc_pfc b8f1a9e, ControllerParams.relabel_timing). It replaces
mask_early_jump (the two are exclusive). The late half of c2', the pending mask and the off-track mask are unchanged.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.config import PRESETS, ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.mec import JUMP
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.paths import runs_root
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks import curriculum as cur
from hpcpfc_lab.tasks.curriculum import CurriculumParams, CurriculumState
from hpcpfc_lab.tasks.m2_train import load_params, save_checkpoint, spread
from hpcpfc_lab.tasks.route import REPLAY_RULES, RouteParams
from hpcpfc_lab.tasks.route_context import (
    ALL_CONTEXT_RULES,
    SCOPES,
    SITE_CLASSES,
    ContextParams,
    make_context_batch,
)
from hpcpfc_lab.tasks.route_context_space import (
    PAIRINGS,
    TOKEN_DIM_DUAL,
    load_dual_widened,
    make_context_space_batch,
    to_dual_token,
)
from hpcpfc_lab.tasks.route_context_train import AnnealParams, DEFAULT_CONTEXT_SPLITS
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch, merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_rollout import (
    _episode_mean,
    _masked_ce,
    episode_losses,
    gradient_pfc,
    loss_masks,
    rollout,
    score,
)
from hpcpfc_lab.tasks.route_space import ME_RULES, SPACE_RULES, SpaceParams, n_answers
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
    make_optimizer,
    new_history,
    train_step,
    trained_params,
)
from hpcpfc_lab.tasks.seq import make_rng

STREAM = 36                                     # distinct random-stream suffix for dual-env 9-task training
ALL_DUAL_RULES = ALL_CONTEXT_RULES + SPACE_RULES


# ---- configuration --------------------------------------------------------------------------------------------------

# How draw_batch picks (L, k) for an A3 training episode:
#   per_L    L uniform over the training lengths, then k ~ U(1, L) (the original rule; k = 7, 8 are rare)
#   k_first  k ~ U(1, max training length), then L uniform over the training lengths >= k (A3 diagnosis 2026-12-06)
A3_K_SAMPLINGS = ("per_L", "k_first")

@dataclass(frozen=True)
class DualTrainParams(RouteTrainParams):
    """RouteTrainParams extended for all 9 dual-env Stage A + Stage B tasks."""

    rules: tuple = ALL_DUAL_RULES
    scopes: tuple = ("any",)
    env_set: str = "train"
    space_pairing: str = "mixed"
    rule_weights: dict[str, float] | None = None
    max_off_jump_run: int | None = None
    mask_early_jump: bool = False
    min_jump_blank: float | None = None
    min_jump_blank_pending_only: bool = True
    relabel_early_jump: bool = False
    a3_k_sampling: str = "per_L"
    batch_stream: int = 0

    def __post_init__(self):
        super().__post_init__()
        if int(self.batch_stream) < 0:
            raise ValueError(f"batch_stream must be >= 0, got {self.batch_stream}")
        if self.a3_k_sampling not in A3_K_SAMPLINGS:
            raise ValueError(f"unknown a3_k_sampling {self.a3_k_sampling!r}; expected one of {A3_K_SAMPLINGS}")
        if self.relabel_early_jump and self.mask_early_jump:
            raise ValueError("relabel_early_jump and mask_early_jump are exclusive (the early step is either "
                             "labelled with the executed jump or left out of the loss)")
        for r in self.rules:
            if r not in ALL_DUAL_RULES:
                raise ValueError(f"unknown dual rule {r!r}; expected subset of {ALL_DUAL_RULES}")
        for s in self.scopes:
            if s not in SCOPES:
                raise ValueError(f"unknown scope {s!r}; expected subset of {SCOPES}")
        if not self.scopes:
            raise ValueError("need at least one scope")
        if self.space_pairing not in PAIRINGS:
            raise ValueError(f"unknown space_pairing {self.space_pairing!r}; expected one of {PAIRINGS}")
        if self.rule_weights is not None:
            for r, w in self.rule_weights.items():
                if r not in ALL_DUAL_RULES:
                    raise ValueError(f"unknown rule {r!r} in rule_weights; expected subset of {ALL_DUAL_RULES}")
                if not np.isfinite(float(w)) or float(w) <= 0.0:
                    raise ValueError(f"rule_weights[{r!r}] must be finite and > 0, got {w}")
        if self.max_off_jump_run is not None and self.max_off_jump_run < 0:
            raise ValueError(f"max_off_jump_run must be >= 0 or None, got {self.max_off_jump_run}")
        if self.min_jump_blank is not None and not (0.0 < self.min_jump_blank < 1.0):
            raise ValueError(f"min_jump_blank must be in (0, 1) or None, got {self.min_jump_blank}")

    @classmethod
    def from_dict(cls, d: dict) -> DualTrainParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("rules", "lengths", "scopes"):
            if k in kw:
                kw[k] = tuple(kw[k])
        if kw.get("rule_weights") is not None:
            kw["rule_weights"] = {
                str(k): float(v) for k, v in kw["rule_weights"].items() if not str(k).startswith("_")
            }
        return cls(**kw)


@dataclass(frozen=True)
class DualEvalParams:
    lengths: tuple = (2, 4, 8, 12)
    periodic_lengths: tuple | None = (2, 4, 8)
    splits: dict = field(default_factory=lambda: {k: dict(v) for k, v in DEFAULT_CONTEXT_SPLITS.items()})
    periodic_splits: tuple | None = ("train", "test_env")
    curriculum_split: str = "train"
    space_pairings: tuple = ("same_env", "cross_env")
    probe_shared_items: int = 2
    probe_splits: tuple = ("train", "test_env")
    probe_lengths: tuple = (2, 4, 8)
    every: int = 250
    n: int = 18
    final_n: int = 24
    batch_max: int = 36

    @classmethod
    def from_dict(cls, d: dict) -> DualEvalParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("lengths", "periodic_lengths", "probe_lengths"):
            if kw.get(k) is not None:
                kw[k] = tuple(int(L) for L in kw[k])
        for k in ("periodic_splits", "space_pairings", "probe_splits"):
            if kw.get(k) is not None:
                kw[k] = tuple(kw[k])
        if "splits" in kw:
            kw["splits"] = {k: dict(v) for k, v in kw["splits"].items() if not k.startswith("_")}
        return cls(**kw)


@dataclass(frozen=True)
class DualTrainConfig:
    model: ModelConfig
    route: RouteParams
    space: SpaceParams
    context: ContextParams
    controller: ControllerParams
    train: DualTrainParams
    curriculum: CurriculumParams
    anneal: AnnealParams
    eval: DualEvalParams
    run: RouteRunParams
    exit1: dict
    init: dict
    seeds: list
    raw: dict


def load_dual_train_config(path_or_raw) -> DualTrainConfig:
    raw = load_json(path_or_raw) if isinstance(path_or_raw, (str, Path)) else path_or_raw
    preset = raw.get("preset", "v3.5")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    cfg = model_config_from_dict({**PRESETS[preset], **_strip_docs(raw.get("model", {}))}, "route_dual_train")
    return DualTrainConfig(
        model=cfg,
        route=RouteParams.from_dict(raw.get("route", {})),
        space=SpaceParams.from_dict(raw.get("space", {})),
        context=ContextParams.from_dict(raw.get("context", {})),
        controller=ControllerParams.from_dict(raw.get("controller", {})),
        train=DualTrainParams.from_dict(raw.get("train", {})),
        curriculum=CurriculumParams.from_dict(raw.get("curriculum", {})),
        anneal=AnnealParams.from_dict(raw.get("anneal", {})),
        eval=DualEvalParams.from_dict(raw.get("eval", {})),
        run=RouteRunParams.from_dict(raw.get("run", {})),
        exit1=_strip_docs(raw.get("exit1", {})),
        init=_strip_docs(raw.get("init", {})),
        seeds=[int(s) for s in raw.get("seeds", [0])],
        raw=raw,
    )


# ---- PFC creation and checkpoint loading ----------------------------------------------------------------------------

def make_dual_pfc(model, rp: RouteParams, init_seed: int) -> GRUPFC:
    """Unified 9-task dual-env GRU PFC (TOKEN_DIM_DUAL = 18, V + 3 item classes + 28 spatial classes)."""
    torch.manual_seed(int(init_seed))
    n_bin = n_answers(model.cfg.n_items, rp) - model.cfg.n_vocab
    return GRUPFC(model.cfg, model.cortex.E, TOKEN_DIM_DUAL, n_bin)


def init_checkpoint_path(c: DualTrainConfig, seed: int, init_run: str | Path | None = None) -> Path | None:
    if init_run is not None:
        return Path(init_run).expanduser() / "checkpoints" / c.init.get("checkpoint", "final.pt")
    runs = c.init.get("runs")
    if not runs:
        return None
    if str(seed) not in runs:
        raise KeyError(f"init.runs has no entry for seed {seed} ({sorted(runs)})")
    return runs_root() / "lab" / runs[str(seed)] / "checkpoints" / c.init.get("checkpoint", "final.pt")


def init_from_checkpoint(path: Path, model, pfc: GRUPFC) -> dict:
    return load_dual_widened(path, model, pfc)


# ---- rule / delay helpers & batch sampling --------------------------------------------------------------------------

def dual_rule_delays(rp: RouteParams, sp: SpaceParams, rule: str) -> tuple[int, ...]:
    if rule == "B0":
        return rp.b0_segments
    if rule in ME_RULES:
        return sp.me_segments
    return rp.delays


def dual_rule_slots(rules: tuple, scopes: tuple) -> list[tuple[str, str]]:
    """All (rule, scope) training units: B0/B2 use every scope in `scopes`; A1/A2/A3/A5 and B1/B3/B4 use 'any'."""
    out = []
    for r in rules:
        for sc in (scopes if r in ("B0", "B2") else ("any",)):
            out.append((r, sc))
    return out


def draw_batch(model, c: DualTrainConfig, rng: np.random.Generator,
               lengths: tuple | None = None) -> RouteMixedBatch:
    """Sample a mixed batch of size train.batch across (rule, scope) slots (uniform or weighted by rule_weights),
    with uniform L and delay. A3 episodes draw (L, k) per train.a3_k_sampling (A3_K_SAMPLINGS); with the default
    'per_L' the random stream is the same as before the option existed."""
    tp, rp, sp, cp = c.train, c.route, c.space, c.context
    slots = dual_rule_slots(tp.rules, tp.scopes)
    use_L = tp.lengths if lengths is None else lengths
    # Sample each episode's (rule, scope) uniformly (or via rule_weights), then L and delay uniformly
    if tp.rule_weights is None:
        slot_indices = [int(rng.integers(len(slots))) for _ in range(int(tp.batch))]
    else:
        weights = np.array([float(tp.rule_weights.get(r, 1.0)) for r, _ in slots], dtype=np.float64)
        probs = weights / weights.sum()
        slot_indices = [int(idx) for idx in rng.choice(len(slots), size=int(tp.batch), p=probs)]
    draws: dict[tuple[str, str, int, int, int | None], int] = {}
    for s_idx in slot_indices:
        rule, sc = slots[s_idx]
        if rule == "A3" and tp.a3_k_sampling == "k_first":
            k = int(rng.integers(1, max(use_L) + 1))
            ok = [L for L in use_L if L >= k]
            L = int(ok[int(rng.integers(len(ok)))])
        else:
            k = None                                   # per_L: make_context_batch draws k ~ U(1, L)
            L = int(use_L[int(rng.integers(len(use_L)))])
        d_list = dual_rule_delays(rp, sp, rule)
        delay = int(d_list[int(rng.integers(len(d_list)))])
        key = (rule, sc, L, delay, k)
        draws[key] = draws.get(key, 0) + 1

    E_np = model.cortex.E.detach().cpu().numpy()
    groups = []
    for (rule, sc, L, delay, k), n in draws.items():
        if rule in SPACE_RULES:
            b = make_context_space_batch(
                rule, L, delay, int(n), rng, model.cfg.n_items, rp, sp, cp,
                region=tp.region, items=tp.items, env_set=tp.env_set, pairing=tp.space_pairing, E=E_np,
            )
        else:
            n_diff = None
            if rule == "B2":
                want = cp.b2_diff_scope_frac * n
                n_diff = int(np.floor(want)) + int(rng.random() < want - np.floor(want))
            b = make_context_batch(
                rule, L, delay, int(n), rng, model.cfg.n_items, rp, cp,
                region=tp.region, items=tp.items, env_set=tp.env_set, scope=sc, E=E_np, n_diff=n_diff,
                k_range=None if k is None else (k, k),
            )
            b.token = to_dual_token(b.token)
        assert b.token.shape[-1] == TOKEN_DIM_DUAL
        groups.append(b)
    return merge_routes(groups, E_np, token_dim=TOKEN_DIM_DUAL)


# ---- evaluation -----------------------------------------------------------------------------------------------------

def eval_conditions(ep: DualEvalParams, rp: RouteParams, rules: tuple, scopes: tuple,
                    splits=None, lengths=None, include_space: bool = True) -> list[dict]:
    out = []
    slots = dual_rule_slots(rules, scopes)
    use_L = ep.lengths if lengths is None else lengths
    for split, spec in ep.splits.items():
        if splits is not None and split not in splits:
            continue
        lo, hi = rp.item_sets[spec["items"]]
        for L in use_L:
            if hi - lo < 2 * L:
                continue
            for rule, sc in slots:
                if rule in SPACE_RULES:
                    if not include_space:
                        continue
                    for pair in ep.space_pairings:
                        out.append({
                            "split": split, "L": int(L), "rule": rule, "scope": sc, "pairing": pair,
                            "region": spec["region"], "items": spec["items"], "env_set": spec["env_set"],
                        })
                else:
                    out.append({
                        "split": split, "L": int(L), "rule": rule, "scope": sc, "pairing": "ctx",
                        "region": spec["region"], "items": spec["items"], "env_set": spec["env_set"],
                    })
    return out


def _cond_tag(rule: str, scope: str, pairing: str, multi_scope: bool) -> str:
    if rule in SPACE_RULES:
        return f"{rule}_{pairing}"
    return f"{rule}_{scope}" if multi_scope else rule


def run_eval(model, pfc, c: DualTrainConfig, conds: list[dict], n_per_cond: int,
             rng: np.random.Generator, noise_seed: int, keep_episodes: bool = False,
             ctx_override: ContextParams | None = None, per_delay: bool = False) -> list[dict]:
    rp, sp, ep = c.route, c.space, c.eval
    ctx_prm = c.context if ctx_override is None else ctx_override
    E_fixed = model.cortex.E.detach().cpu().numpy()
    groups = []
    for ci, cond in enumerate(conds):
        delays = dual_rule_delays(rp, sp, cond["rule"])
        counts = [int(n_per_cond)] * len(delays) if per_delay else spread(int(n_per_cond), range(len(delays)))
        for di, (delay, n) in enumerate(zip(delays, counts)):
            left = int(n)
            while left > 0:
                sz = min(left, ep.batch_max)
                if cond["rule"] in SPACE_RULES:
                    b = make_context_space_batch(
                        cond["rule"], cond["L"], int(delay), sz, rng, model.cfg.n_items, rp, sp, ctx_prm,
                        region=cond["region"], items=cond["items"], env_set=cond["env_set"],
                        pairing=cond["pairing"], E=E_fixed,
                    )
                else:
                    b = make_context_batch(
                        cond["rule"], cond["L"], int(delay), sz, rng, model.cfg.n_items, rp, ctx_prm,
                        region=cond["region"], items=cond["items"], env_set=cond["env_set"],
                        scope=cond["scope"], E=E_fixed,
                    )
                    b.token = to_dual_token(b.token)
                groups.append((ci, di, int(delay), b))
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
            mb = merge_routes([g[3] for g in pack], E_fixed, token_dim=TOKEN_DIM_DUAL)
            ro = rollout(model, pfc, mb, labels=True, cp=c.controller)
            sc = score(ro, mb)
            m = loss_masks(ro, mb)["cmd"]
            agree = ((ro.cmd == ro.lab_cmd) & m).sum(axis=0)
            labelled = m.sum(axis=0)
            for (ci, di, delay, b), sl in zip(pack, mb.slices):
                row = acc.setdefault((ci, di), {
                    "delay": delay, "n": 0, "correct": 0, "lenient": 0, "answered": 0,
                    "agree": 0, "labelled": 0, "n_diff": 0, "correct_diff": 0,
                    "n_plain": 0, "correct_plain": 0, "n_empty": 0, "correct_empty": 0,
                    **{f"n_{cls}": 0 for cls in SITE_CLASSES},
                    **{f"correct_{cls}": 0 for cls in SITE_CLASSES},
                    "ok": [],
                })
                ok = sc["episode_correct"][sl]
                len_ok = sc["lenient_correct"][sl]
                row["n"] += b.B
                row["correct"] += int(ok.sum())
                row["lenient"] += int(len_ok.sum())
                row["answered"] += int((sc["answer_step"][sl] >= 0).sum())
                row["agree"] += int(agree[sl].sum())
                row["labelled"] += int(labelled[sl].sum())
                if b.rule in SPACE_RULES:
                    plain = ~b.shortcut
                    row["n_plain"] += int(plain.sum())
                    row["correct_plain"] += int(ok[plain].sum())
                    if b.rule in ME_RULES:
                        emp = b.me_site_class == SITE_CLASSES.index("empty")
                        row["n_empty"] += int(emp.sum())
                        row["correct_empty"] += int(ok[emp].sum())
                else:
                    for cls_i, cls_name in enumerate(SITE_CLASSES):
                        cm = b.site_class == cls_i
                        row[f"n_{cls_name}"] += int(cm.sum())
                        row[f"correct_{cls_name}"] += int(ok[cm].sum())
                    if b.rule == "B2":
                        row["n_diff"] += int(b.diff_scope.sum())
                        row["correct_diff"] += int(ok[b.diff_scope].sum())
                if keep_episodes:
                    row["ok"] += ok.astype(int).tolist()

    rows = []
    for (ci, di), r in sorted(acc.items()):
        cond = conds[ci]
        out = {
            "split": cond["split"], "L": cond["L"], "rule": cond["rule"], "scope": cond["scope"],
            "pairing": cond["pairing"], "region": cond["region"], "items": cond["items"], "env_set": cond["env_set"],
            "delay": int(r["delay"]), "delay_index": di,
            "n": r["n"], "correct": r["correct"], "answered": r["answered"],
            "acc": r["correct"] / max(r["n"], 1),
            "cmd_agree": r["agree"] / r["labelled"] if r["labelled"] else None,
        }
        if cond["rule"] in REPLAY_RULES:
            out["lenient"] = r["lenient"]
            out["lenient_acc"] = r["lenient"] / max(r["n"], 1)
        if cond["rule"] in SPACE_RULES:
            out["n_plain"] = r["n_plain"]
            out["correct_plain"] = r["correct_plain"]
            if cond["rule"] in ME_RULES:
                out["n_empty"] = r["n_empty"]
                out["correct_empty"] = r["correct_empty"]
        else:
            for cls_name in SITE_CLASSES:
                out[f"n_{cls_name}"] = r[f"n_{cls_name}"]
                out[f"correct_{cls_name}"] = r[f"correct_{cls_name}"]
            if cond["rule"] == "B2":
                out["n_diff"] = r["n_diff"]
                out["correct_diff"] = r["correct_diff"]
        if keep_episodes:
            out["ok"] = r["ok"]
        rows.append(out)
    return rows


def pooled_dual(rows: list[dict], num: str = "correct", den: str = "n") -> dict:
    tot = {}
    for r in rows:
        if r.get(num) is None or r.get(den) is None:
            continue
        t = tot.setdefault((r["split"], r["rule"], r["scope"], r["pairing"], r["L"]), [0, 0])
        t[0] += r[num]
        t[1] += r[den]
    return {k: c / n for k, (c, n) in tot.items() if n > 0}


def periodic_eval(model, pfc, c: DualTrainConfig, seed: int, step: int) -> dict:
    t0 = time.perf_counter()
    p_lengths = c.eval.periodic_lengths or c.eval.lengths
    conds = eval_conditions(c.eval, c.route, c.train.rules, c.train.scopes,
                            splits=c.eval.periodic_splits, lengths=p_lengths)
    rows = run_eval(model, pfc, c, conds, c.eval.n,
                    make_rng(seed, EVAL_KEY, step, 0, STREAM), _noise_seed(seed, EVAL_KEY, step, 1, STREAM),
                    per_delay=False)
    return {"step": int(step), "rows": rows, "seconds": time.perf_counter() - t0}


def final_eval(model, pfc, c: DualTrainConfig, seed: int, final_n: int | None = None) -> dict:
    t0 = time.perf_counter()
    n = c.eval.final_n if final_n is None else int(final_n)
    rng = make_rng(seed, FINAL_KEY, 0, STREAM)
    noise_seed = _noise_seed(seed, FINAL_KEY, 1, STREAM)
    rows = []
    for si, split in enumerate(c.eval.splits):
        conds = eval_conditions(c.eval, c.route, c.train.rules, c.train.scopes, splits=(split,))
        if not conds:
            continue
        rows += run_eval(model, pfc, c, conds, n, rng, noise_seed + si, keep_episodes=True, per_delay=True)

    probe_rows = []
    if c.eval.probe_shared_items > 0:
        ctx_sh = dataclasses.replace(c.context, shared_items=int(c.eval.probe_shared_items))
        stage_a_rules = tuple(r for r in c.train.rules if r in ALL_CONTEXT_RULES)
        if stage_a_rules:
            p_conds = eval_conditions(c.eval, c.route, stage_a_rules, c.train.scopes,
                                      splits=c.eval.probe_splits, lengths=c.eval.probe_lengths, include_space=False)
            if p_conds:
                probe_rows = run_eval(model, pfc, c, p_conds, n,
                                      make_rng(seed, FINAL_KEY, 2, STREAM), noise_seed + 100,
                                      keep_episodes=False, ctx_override=ctx_sh, per_delay=True)
    return {"rows": rows, "probe_shared_rows": probe_rows, "seconds": time.perf_counter() - t0}


def format_eval(ev: dict, c: DualTrainConfig, lengths=None) -> list[str]:
    rows, ep = ev["rows"], c.eval
    use_L = ep.lengths if lengths is None else lengths
    acc = pooled_dual(rows)
    lenient = pooled_dual(rows, "lenient", "n")
    plain = pooled_dual(rows, "correct_plain", "n_plain")
    cell = lambda v: f"{v:7.3f}" if v is not None else f"{'-':>7s}"
    slots = dual_rule_slots(c.train.rules, c.train.scopes)
    multi_scope = len(c.train.scopes) > 1
    lines = [f"{'':>30s}" + "".join(f"{'L' + str(L):>7s}" for L in use_L)]
    for split in ep.splits:
        for rule, sc in slots:
            pairings = ep.space_pairings if rule in SPACE_RULES else ("ctx",)
            for pair in pairings:
                vals = [acc.get((split, rule, sc, pair, L)) for L in use_L]
                if all(v is None for v in vals):
                    continue
                tag = f"{split} {_cond_tag(rule, sc, pair, multi_scope)}"
                lines.append(f"{tag:>30s}" + "".join(cell(v) for v in vals))
                if rule in REPLAY_RULES:
                    lvals = [lenient.get((split, rule, sc, pair, L)) for L in use_L]
                    if any(v is not None for v in lvals):
                        lines.append(f"{tag + ' lenient':>30s}" + "".join(cell(v) for v in lvals))
                if rule in ("B3", "B4"):
                    pvals = [plain.get((split, rule, sc, pair, L)) for L in use_L]
                    if any(v is not None for v in pvals):
                        lines.append(f"{tag + ' no_short':>30s}" + "".join(cell(v) for v in pvals))
    return lines


def learned_verdict(rows: list[dict], lengths, criterion: float = 0.90, splits=None) -> dict:
    use = [r for r in rows if r["L"] in lengths and (splits is None or r["split"] in splits)]
    cells = {}
    for (split, rule, sc, pair, L), a in pooled_dual(use).items():
        tag = f"{rule}_{pair}" if rule in SPACE_RULES else f"{rule}({sc})"
        cells[(split, tag, L)] = a
    failed = sorted((*k, a) for k, a in cells.items() if a < criterion)
    return {
        "pass": bool(cells) and not failed,
        "min": min(cells.values()) if cells else None,
        "n_cells": len(cells),
        "failed": failed,
        "criterion": criterion,
    }


def final_report(fe: dict, c: DualTrainConfig, raw: dict, seed: int, res: dict) -> tuple[dict, list[str]]:
    learned = raw.get("learned", {})
    lengths = learned.get("lengths", [L for L in c.eval.lengths if L in c.train.lengths])
    verdict = learned_verdict(fe["rows"], lengths, float(learned.get("criterion", 0.90)),
                              learned.get("splits", ["train", "test_env"]))
    lines = [
        f"final evaluation of seed {seed} at step {res['step']} (stop: {res['stop']}); "
        f"{c.eval.final_n} episodes per (rule, pairing/scope, L, delay, split)"
    ]
    lines += format_eval(fe, c)
    if fe.get("probe_shared_rows"):
        lines.append(f"zero-shot duplicate-item probe (shared_items={c.eval.probe_shared_items}):")
        lines += format_eval({"rows": fe["probe_shared_rows"]}, c, lengths=c.eval.probe_lengths)
    low = "-" if verdict["min"] is None else f"{verdict['min']:.3f}"
    lines.append(
        f"learned (L {lengths} >= {verdict['criterion']} on {learned.get('splits', ['train', 'test_env'])}): "
        f"{'YES' if verdict['pass'] else 'NO'}; lowest cell {low} of {verdict['n_cells']}"
    )
    for split, rs, L, a in verdict["failed"][:30]:
        lines.append(f"  below criterion: {split} {rs} L{L} {a:.3f}")
    return verdict, lines


# ---- training loop --------------------------------------------------------------------------------------------------

def relabel_early_jumps(ro) -> np.ndarray:
    """In place on a labelled rollout: every step a ContextOracle took as an early aligning jump (early_trace) gets the
    jump PFC executed there as its label (command JUMP, cue = the executed cue, cue used). Returns the (T, B) bool of
    the relabelled steps. SpaceOracle groups (B1 / B3 / B4) have no early_trace and are unchanged (module docstring,
    relabel_early_jump)."""
    T, B = ro.lab_cmd.shape
    done = np.zeros((T, B), dtype=bool)
    if ro.oracles is None:
        return done
    for sl, orc in zip(ro.oracles.slices, ro.oracles.oracles):
        early = getattr(orc, "early_trace", None)
        if early is None:
            continue
        done[:orc.batch.T, sl] |= early
    ro.lab_cmd[done] = JUMP
    ro.lab_cue[done] = ro.cue[done]
    ro.lab_cue_used[done] = True
    return done


def dual_train_step(model, pfc, opt: torch.optim.Optimizer, mb: RouteMixedBatch, tp: DualTrainParams,
                    cp: ControllerParams = ControllerParams(), force: np.ndarray | None = None) -> dict:
    """One optimizer step on mb, optionally masking ContextOracle off-track JUMP spam (max_off_jump_run), accepted
    early-jump steps (mask_early_jump) or labelling them with the executed jump (relabel_early_jump), and post-start
    pending JUMP labels on landmark centers (min_jump_blank). SpaceOracle (B1/B3/B4) is never masked or relabelled."""
    if (tp.max_off_jump_run is None and not tp.mask_early_jump and tp.min_jump_blank is None
            and not tp.relabel_early_jump):
        return train_step(model, pfc, opt, mb, tp, cp, force)

    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    ro = rollout(model, gradient_pfc(pfc, tp.hpc_grad), mb, labels=True, cp=cp, hard=tp.hpc_grad == "none",
                 force=force)
    t1 = time.perf_counter()
    if tp.relabel_early_jump:
        relabel_early_jumps(ro)
    m = loss_masks(ro, mb)
    T, B = ro.lab_cmd.shape
    spam = np.zeros((T, B), dtype=bool)
    early_step = np.zeros((T, B), dtype=bool)
    blk_in = np.vstack([np.ones((1, B)), ro.blank[:-1]])
    cap = tp.max_off_jump_run
    if ro.oracles is not None:
        for sl, orc in zip(ro.oracles.slices, ro.oracles.oracles):
            # Only ContextOracle tracks off_trace / early_trace; SpaceOracle (B1/B3/B4) is never masked.
            if not hasattr(orc, "off_trace"):
                continue
            if cap is not None:
                spam[:orc.batch.T, sl] |= orc.off_trace > cap
            if tp.mask_early_jump:
                early_step[:orc.batch.T, sl] |= orc.early_trace
            if tp.min_jump_blank is not None:
                t_lo, t_hi = orc.batch.t_act + 1, orc.batch.T
                if t_lo < t_hi:
                    low_blk = (ro.lab_cmd[t_lo:t_hi, sl] == JUMP) & (blk_in[t_lo:t_hi, sl] < tp.min_jump_blank)
                    if tp.min_jump_blank_pending_only and hasattr(orc, "pending_trace"):
                        low_blk &= orc.pending_trace[t_lo:t_hi]
                    spam[t_lo:t_hi, sl] |= low_blk

    ep = episode_losses(ro, mb)
    zero = ro.y.sum() * 0
    mc = m["cmd"] & ~spam & ~early_step
    mq = m["cue"] & ~spam

    def _mean_term(per_ep: torch.Tensor, has: np.ndarray) -> torch.Tensor:
        return per_ep[torch.as_tensor(has, device=per_ep.device)].mean() if has.any() else zero

    l_ans = _mean_term(*ep["answer"]) if "answer" in ep else zero
    l_cmd = _mean_term(*_episode_mean(_masked_ce(ro.cmd_logits, ro.lab_cmd, mc), mc))
    l_cue = _mean_term(*_episode_mean(_masked_ce(ro.cue_logits, ro.lab_cue, mq), mq))
    l_act = _mean_term(*ep["activity"]) if "activity" in ep else zero
    total = l_ans + tp.lambda_aux * (l_cmd + l_cue) + model.cfg.activity_cost * l_act
    loss = {"answer": l_ans, "cmd": l_cmd, "cue": l_cue, "activity": l_act, "total": total}
    sc = score(ro, mb)
    if not bool(torch.isfinite(total)):
        raise FloatingPointError(f"non-finite loss: { {k: float(v.detach()) for k, v in loss.items()} }")
    total.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(trained_params(model, pfc), tp.grad_clip)
    if not bool(torch.isfinite(gnorm)):
        raise FloatingPointError("non-finite gradient")
    opt.step()
    t2 = time.perf_counter()
    return {**{k: float(v.detach()) for k, v in loss.items()}, "episode_acc": sc["episode_acc"],
            "lenient_acc": sc["lenient_acc"], "cmd_agree": sc["cmd_agree"], "cue_agree": sc["cue_agree"],
            "answer_agree": sc["answer_agree"], "grad_norm": float(gnorm), "t_forward": t1 - t0,
            "t_backward": t2 - t1, "force_frac": 0.0 if force is None else float(np.mean(force)),
            "own_episode_acc": sc.get("own_episode_acc", sc["episode_acc"])}


def train_rng(seed: int, tp: DualTrainParams) -> np.random.Generator:
    """Random stream of the training batches. batch_stream 0 is the original stream of this seed; another value gives
    a disjoint stream, e.g. so that a continuation from a checkpoint does not replay the batches it was trained on."""
    if int(tp.batch_stream) == 0:
        return make_rng(seed, TRAIN_KEY, STREAM)
    return make_rng(seed, TRAIN_KEY, STREAM, int(tp.batch_stream))


def train(model, pfc, c: DualTrainConfig, seed: int, run_dir: Path, resume: bool = False, log=print,
          hours: float | None = None) -> dict:
    tp, cp, ap, ep, rp = c.train, c.curriculum, c.anneal, c.eval, c.run
    slots = dual_rule_slots(tp.rules, tp.scopes)
    multi_scope = len(tp.scopes) > 1
    cur_rules = tuple(
        _cond_tag(r, sc, pair, multi_scope)
        for r, sc in slots
        for pair in (ep.space_pairings if r in SPACE_RULES else ("ctx",))
    )
    p_lengths = ep.periodic_lengths or ep.lengths
    cur_lengths = tuple(L for L in p_lengths if L in tp.lengths)
    if not cur_lengths:
        raise ValueError(f"no overlap between eval lengths {p_lengths} and train.lengths {tp.lengths}")

    run_dir = Path(run_dir)
    ck_dir = run_dir / "checkpoints"
    opt = make_optimizer(model, pfc, tp)
    rng = train_rng(seed, tp)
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
            acc = pooled_dual(ev["rows"])
            train_acc = {
                (_cond_tag(r, sc, pair, multi_scope), L): a
                for (s, r, sc, pair, L), a in acc.items() if s == ep.curriculum_split
            }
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
            for line in format_eval(ev, c, lengths=p_lengths):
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
        r = dual_train_step(model, pfc, opt, mb, tp, c.controller, force)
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


def config_summary(c: DualTrainConfig) -> str:
    tp, cp, ap, ep = c.train, c.curriculum, c.anneal, c.eval
    rw = "uniform" if tp.rule_weights is None else tp.rule_weights
    mjb = (f"{tp.min_jump_blank}({'pending' if tp.min_jump_blank_pending_only else 'all'})"
           if tp.min_jump_blank is not None else "None")
    return (f"rules {list(tp.rules)}, weights {rw}, scopes {list(tp.scopes)}, space_pairing {tp.space_pairing}, "
            f"L {list(tp.lengths)}, overlap {c.context.overlap}, shared_items {c.context.shared_items}, "
            f"m_e {c.model.context_gain_sd}, tau_nu {c.model.rls_novelty_tau}, cqg {c.model.content_query_gain}, "
            f"batch {tp.batch}, lr {tp.lr} (warmup {tp.lr_warmup}), force {tp.force_start}->{tp.force_steps}, "
            f"walk_thr {c.controller.walk_blank_threshold}, off_cap {tp.max_off_jump_run}, "
            f"mask_early {tp.mask_early_jump}, relabel_early {tp.relabel_early_jump}, min_j_blk {mjb}, "
            f"a3_k {tp.a3_k_sampling}, batch_stream {tp.batch_stream}; "
            f"stop {cp.criterion} x {cp.patience} + {cp.consolidate_steps}, max {cp.max_steps}, "
            f"anneal {ap.steps} x {ap.lr_scale}; eval every {ep.every}, n {ep.n}, final_n {ep.final_n}")
