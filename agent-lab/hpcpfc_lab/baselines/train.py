"""Configuration, training loop and evaluation of the baselines (plan agreed with the user 2026-11-18).

Configuration (configs/v3/base_train.json). The blocks "preset", "model", "route", "train", "eval", "run" and "seeds"
are a training config of tasks.route_train (as configs/v3/alone_train.json), read with load_route_train_config:
    model   only for the embedding: the episodes are drawn with build_model(model, seed).cortex.E and n_items, as the
            main network's and PFC alone's are (so the same seed draws the same episodes); no HPC step is ever run
    route   the episodes (fresh object embeddings per episode for both item sets, as PFC alone's evaluation)
    train   rules, training lengths, region, object set, batch, gradient clipping, A3's k_max; train.lr is the
            default learning rate (a variant may set its own)
    eval    the periodic evaluation and the first final evaluation (L = 2 .. 12, five splits): the episodes of the main
            network's re-evaluation and of PFC alone's final evaluation
Own blocks:
    eval_long   changes to "eval" for the second final evaluation (L = 2 .. 24): the episodes of the main network's
                evaluation on longer routes and of PFC alone's longer group
    schedule    ScheduleParams: steps at the learning rate (after a linear warmup), then anneal_steps at
                anneal_lr_scale times it, in one run (PFC alone's 25000 + 3000)
    variants    name -> the network: {"arch": "transformer", pos, d_model, n_layers, n_heads, d_ff} or
                {"arch": "dnc", n_hidden, n_reads, word, n_slots, n_slots_long}, plus optional lr, head_beta, dtype
A run trains one variant (scripts/v3_base_train.py --variant).

Training. Each step draws a batch from the main network's training stream (tasks.route_train.draw_batch with
make_rng(seed, TRAIN_KEY): the same episodes as the main network and PFC alone), cuts it after the last answer
(tasks.route_alone.alone_batch), runs the network on the encoded inputs (baselines.inputs) and takes an Adam step on
the answer loss with global gradient-norm clipping. No noise, no activity cost (the baselines are not models of PFC).
The network's initial weights come from torch.manual_seed(seed).

Evaluation. tasks.route_alone's periodic and final evaluations with predict = the network's answers, so the rows have
PFC alone's format. The DNC reads with n_slots slots, and n_slots_long in the evaluation on longer routes (CA1 has 16
and 32 cells there).
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.baselines.dnc import DNC
from hpcpfc_lab.baselines.inputs import DTYPES, answer_loss, answers_given, encode_inputs, input_dim, make_predict
from hpcpfc_lab.baselines.transformer import CausalTransformer
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.route import TOKEN_DIM
from hpcpfc_lab.tasks.route_alone import alone_batch, alone_final_eval, alone_periodic_eval, alone_score, \
    format_alone_eval
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch
from hpcpfc_lab.tasks.route_train import TRAIN_KEY, RouteTrainConfig, draw_batch, load_route_train_config, pooled
from hpcpfc_lab.tasks.seq import make_rng

ARCHS = ("transformer", "dnc")
HISTORY_KEYS = ("step", "loss", "episode_acc", "answer_acc", "grad_norm", "lr", "sec", "T")


# ---- configuration --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ScheduleParams:
    """steps at the learning rate (the first `warmup` of them rising linearly from lr / warmup), then anneal_steps at
    lr * anneal_lr_scale. final_chunk: conditions drawn and run at a time in the final evaluations (memory)."""

    steps: int = 25000
    anneal_steps: int = 3000
    anneal_lr_scale: float = 0.1
    warmup: int = 500
    final_chunk: int | None = 12

    def __post_init__(self):
        if self.steps < 0 or self.anneal_steps < 0 or self.anneal_lr_scale <= 0 or self.warmup < 0:
            raise ValueError("need steps, anneal_steps, warmup >= 0 and anneal_lr_scale > 0")

    @classmethod
    def from_dict(cls, d: dict) -> ScheduleParams:
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})

    @property
    def total(self) -> int:
        return int(self.steps + self.anneal_steps)

    def lr(self, step: int, base: float) -> float:
        """Learning rate of optimizer step `step` (0-based)."""
        if step >= self.steps:
            return float(base * self.anneal_lr_scale)
        if self.warmup and step < self.warmup:
            return float(base * (step + 1) / self.warmup)
        return float(base)


@dataclass(frozen=True)
class BaselineConfig:
    base: RouteTrainConfig            # model (for E), route, train, eval, run, seeds
    long: RouteTrainConfig            # the same with eval_long applied to "eval"
    schedule: ScheduleParams
    name: str                         # the variant's name
    variant: dict                     # the variant's settings
    raw: dict

    @property
    def lr(self) -> float:
        return float(self.variant.get("lr", self.base.train.lr))

    @property
    def dtype(self) -> torch.dtype:
        return DTYPES[self.variant.get("dtype", "float32")]

    @property
    def arch(self) -> str:
        return self.variant["arch"]


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def load_baseline_config(path_or_raw, variant: str) -> BaselineConfig:
    """From a JSON file or a loaded dict, for the variant `variant` (a key of the block "variants")."""
    raw = json.loads(Path(path_or_raw).read_text()) if isinstance(path_or_raw, (str, Path)) else path_or_raw
    variants = _strip(raw.get("variants", {}))
    if variant not in variants:
        raise KeyError(f"unknown variant {variant!r}; the config has {sorted(variants)}")
    v = _strip(variants[variant])
    if v.get("arch") not in ARCHS:
        raise ValueError(f"variant {variant!r}: arch {v.get('arch')!r}, expected one of {ARCHS}")
    if v.get("dtype", "float32") not in DTYPES:
        raise ValueError(f"variant {variant!r}: dtype {v.get('dtype')!r}, expected one of {sorted(DTYPES)}")
    base = load_route_train_config(raw)
    long_raw = copy.deepcopy(raw)
    long_raw["eval"] = {**raw.get("eval", {}), **_strip(raw.get("eval_long", {}))}
    long = load_route_train_config(long_raw)
    return BaselineConfig(base=base, long=long, schedule=ScheduleParams.from_dict(raw.get("schedule", {})),
                          name=variant, variant=v, raw=raw)


def build_net(c: BaselineConfig, n_s: int, seed: int) -> torch.nn.Module:
    """The variant's network, initialized from torch.manual_seed(seed)."""
    v, dt = c.variant, c.dtype
    torch.manual_seed(int(seed))
    d_in = input_dim(n_s, TOKEN_DIM)
    beta = float(v.get("head_beta", 1.0))
    if c.arch == "transformer":
        return CausalTransformer(d_in, n_s, int(v["d_model"]), int(v["n_layers"]), int(v["n_heads"]), int(v["d_ff"]),
                                 v["pos"], float(v.get("pos_base", 10000.0)), beta, dt)
    return DNC(d_in, n_s, int(v["n_hidden"]), int(v["n_reads"]), int(v["word"]), int(v["n_slots"]), beta, dt)


def net_kwargs(c: BaselineConfig, long: bool = False) -> dict:
    """Extra forward arguments: the DNC's slots (n_slots_long on the longer routes)."""
    if c.arch == "dnc":
        v = c.variant
        return {"n_slots": int(v.get("n_slots_long", v["n_slots"]) if long else v["n_slots"])}
    return {}


def n_params(net: torch.nn.Module) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def summary(c: BaselineConfig, net: torch.nn.Module) -> str:
    b, s = c.base, c.schedule
    return (f"variant {c.name}: {c.variant}; {n_params(net)} trainable parameters; rules {b.train.rules}, L "
            f"{b.train.lengths}, delays {b.route.delays} (B0: {b.route.b0_segments} segments), k_max {b.train.k_max}, "
            f"batch {b.train.batch}, Adam lr {c.lr} (warmup {s.warmup}) for {s.steps} steps then x {s.anneal_lr_scale} "
            f"for {s.anneal_steps}, clip {b.train.grad_clip}; object sets with fresh embeddings per episode "
            f"{b.route.resample_sets}; eval every {b.eval.every}, n {b.eval.n}; final evaluations: L {b.eval.lengths} "
            f"and L {c.long.eval.lengths}, {b.eval.final_n} episodes per (rule, L, delay, split)")


# ---- one step -------------------------------------------------------------------------------------------------------

def forward_batch(net, mb: RouteMixedBatch, E_fixed: np.ndarray, dtype, **kw):
    """The cut batch (tasks.route_alone.AloneBatch) and the network's answer logits on it."""
    ab = alone_batch(mb)
    x, E = encode_inputs(ab.mb, E_fixed, dtype)
    return ab, net(x, E, **kw)


def train_step(net, opt, mb: RouteMixedBatch, E_fixed: np.ndarray, dtype, grad_clip: float, **kw) -> dict:
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    ab, y = forward_batch(net, mb, E_fixed, dtype, **kw)
    loss = answer_loss(y, ab)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError(f"non-finite loss {float(loss)}")
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
    if not bool(torch.isfinite(gnorm)):
        raise FloatingPointError("non-finite gradient")
    opt.step()
    sc = alone_score(answers_given(y.detach()), ab)
    return {"loss": float(loss.detach()), "episode_acc": sc["episode_acc"], "answer_acc": sc["answer_acc"],
            "grad_norm": float(gnorm), "sec": time.perf_counter() - t0, "T": ab.mb.T}


# ---- checkpoints ----------------------------------------------------------------------------------------------------

def save_ck(path: Path, step: int, net, opt, rng: np.random.Generator | None = None, history: dict | None = None,
            evals: list | None = None, extra: dict | None = None) -> None:
    """Parameters and optimizer; with rng / history / evals everything a resume needs. Written to a temporary file
    first, then renamed."""
    state = {"step": int(step), "net": net.state_dict(), "optimizer": opt.state_dict(), **(extra or {})}
    if rng is not None:
        state["numpy_rng"] = rng.bit_generator.state
        state["torch_rng"] = torch.get_rng_state()
    if history is not None:
        state["history"] = history
    if evals is not None:
        state["evals"] = evals
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_ck(path: Path, net, opt=None) -> dict:
    ck = torch.load(path, weights_only=False)
    net.load_state_dict(ck["net"])
    if opt is not None:
        opt.load_state_dict(ck["optimizer"])
    return ck


# ---- evaluation -----------------------------------------------------------------------------------------------------

def periodic_eval(net, model, c: BaselineConfig, seed: int, step: int) -> dict:
    E_fixed = model.cortex.E.detach().cpu().numpy()
    return alone_periodic_eval(model, None, c.base, seed, step,
                               predict=make_predict(net, E_fixed, c.dtype, **net_kwargs(c)))


def final_eval(net, model, c: BaselineConfig, seed: int, long: bool = False, final_n: int | None = None,
               conds: list[dict] | None = None) -> dict:
    """The final evaluation on the main network's episodes: L = 2 .. 12 (long False) or the longer routes."""
    E_fixed = model.cortex.E.detach().cpu().numpy()
    cfg = c.long if long else c.base
    return alone_final_eval(model, None, cfg, seed, final_n=final_n, chunk=c.schedule.final_chunk,
                            predict=make_predict(net, E_fixed, c.dtype, **net_kwargs(c, long)), conds=conds)


def final_report(fe: dict, c: BaselineConfig, seed: int, res: dict, long: bool = False) -> list[str]:
    cfg = c.long if long else c.base
    return [f"baseline {c.name}, seed {seed}, at step {res['step']} (stop: {res['stop']}); strict episode accuracy per "
            f"(split, rule) and L; {cfg.eval.final_n} episodes per (rule, L, delay, split); trained L "
            f"{list(c.base.train.lengths)}"] + format_alone_eval(fe, cfg.eval, c.base.train.rules)


# ---- the training loop ----------------------------------------------------------------------------------------------

def train_baseline(net, model, c: BaselineConfig, seed: int, run_dir: Path, resume: bool = False, log=print,
                   deadline: float | None = None) -> dict:
    """Train for c.schedule.total steps. Writes checkpoints/latest.pt every run.checkpoint_every steps, a kept
    step<N>.pt every run.keep_every steps, final.pt at the end, history.json and evals.json. resume: continue from
    latest.pt (the continuation repeats the uninterrupted run on the same platform). deadline (time.time()): once
    passed, stop at the next step boundary with latest.pt written ({"paused": True}). Returns {"step", "stop"}."""
    b, s = c.base, c.schedule
    tp, ep, rp = b.train, b.eval, b.run
    run_dir = Path(run_dir)
    ck_dir = run_dir / "checkpoints"
    E_fixed = model.cortex.E.detach().cpu().numpy()
    opt = torch.optim.Adam(net.parameters(), lr=c.lr)
    rng = make_rng(seed, TRAIN_KEY)
    history, evals, step = {k: [] for k in HISTORY_KEYS}, [], 0
    if resume:
        ck = load_ck(ck_dir / "latest.pt", net, opt)
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        history, evals, step = ck["history"], ck["evals"], ck["step"]
        log(f"resumed from step {step}")

    def dump():
        (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
        (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))

    kw = net_kwargs(c)
    net.train()
    while True:
        if rp.keep_every and step % rp.keep_every == 0 and not (ck_dir / f"step{step:06d}.pt").exists():
            save_ck(ck_dir / f"step{step:06d}.pt", step, net, opt, rng)
        if step % ep.every == 0 and (not evals or evals[-1]["step"] != step):
            ev = periodic_eval(net, model, c, seed, step)
            evals.append(ev)
            train_acc = [a for (sp, _, L), a in pooled(ev["rows"]).items() if sp == "train" and L in tp.lengths]
            log(f"eval step {step}: train split, trained L: mean {np.mean(train_acc):.3f}, min {np.min(train_acc):.3f} "
                f"({ev['seconds']:.1f} s)")
            for line in format_alone_eval(ev, ep, tp.rules):
                log("  " + line)
        if step >= s.total:
            break
        if deadline is not None and time.time() > deadline:
            save_ck(ck_dir / "latest.pt", step, net, opt, rng, history, evals)
            dump()
            log(f"paused at step {step} (deadline); resume from latest.pt")
            return {"step": step, "stop": None, "paused": True}
        lr = s.lr(step, c.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        if step == s.steps and s.anneal_steps > 0:
            log(f"step {step}: learning rate {c.lr} -> {lr} for the last {s.anneal_steps} steps")
        mb = draw_batch(model, b.route, tp, rng)
        r = train_step(net, opt, mb, E_fixed, c.dtype, tp.grad_clip, **kw)
        rec = {**r, "step": step, "lr": lr}
        for k in HISTORY_KEYS:
            history[k].append(rec[k])
        step += 1
        if step % rp.log_every == 0:
            m = {k: float(np.mean(history[k][-rp.log_every:])) for k in ("loss", "episode_acc", "answer_acc",
                                                                         "grad_norm", "sec")}
            log(f"step {step:6d}  loss {m['loss']:.4f}  batch acc {m['episode_acc']:.3f} (per answer "
                f"{m['answer_acc']:.3f})  |grad| {m['grad_norm']:.3g}  lr {lr:g}  {m['sec']:.2f} s/step")
        if step % rp.checkpoint_every == 0:
            save_ck(ck_dir / "latest.pt", step, net, opt, rng, history, evals)
            dump()
    save_ck(ck_dir / "latest.pt", step, net, opt, rng, history, evals, {"stop": "steps"})
    save_ck(ck_dir / "final.pt", step, net, opt, extra={"stop": "steps"})
    dump()
    log(f"stopped at step {step}: the fixed number of steps")
    return {"step": step, "stop": "steps"}
