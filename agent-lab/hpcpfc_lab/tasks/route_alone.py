"""The control "PFC alone" of v3-M3: a GRU PFC that cannot use HPC in the query phase, trained from scratch on the same
six route tasks (A1, A2, A3, A5, B0, B2) as the main network of tasks.route_train, to see from which route length L
on it falls behind the main network and how wide the GRU has to be to catch up (user 2026-11-15).

Definition (the user's, 2026-11-15). ModelConfig.lesion = "pfc_alone" (model.step): on every query step PFC reads 0
for the five readouts it gets from HPC (x_rec, r, n, the blank signal a_0, the headings v_in / v_out), and its command
does not move MEC's pointer. The study and the delay are untouched, and the percept x_perc is not a readout of HPC, so
X of A2 / B2 is still read. Alternatives recorded and not implemented: the readouts also removed in the delay; in the
whole episode; x_rec alone removed in the whole episode.
With this definition B0 is given away: on the last step before the query PFC still reads what is stored on the site
it is about to stop on (the readout reaches 2 - 3 cells). B0 is reported and left out of the comparison's conclusion.

What an answer is. There is nothing to walk over in the query, so the scripted controllers are not imitated: only the
answers are trained (the user's decision). The steps the answers are due on are the agent's assumptions, the simplest
ones that fit the main network's conventions:

    replay rules (A1, A5)   one item per step on the L + 2 steps from the first query step on: BEGIN, the objects, END
                            (A5: reversed). Every one must be right (the main network's strict scoring)
    A3, B0                  on the first query step
    A2, B2                  on the step after the first query step: the first one shows X, and PFC reads X one step
                            later
    i.e. for every rule the answers start on the group's t_act (tasks.route.RouteBatch).

After its last answer an episode is over: later steps are not run, not scored and carry no activity cost (the main
network ends a replay by not jumping again; a PFC whose commands do nothing has no such way. This is slightly lenient
towards PFC alone). Nothing is asked of PFC's output in the study and the delay, as in the main network.

Loss of one batch (each episode weighs the same):

    L = mean_b CE_ans(b) + lambda_z mean_b |z|^2(b)

    CE_ans(b)   mean over b's scored steps of the cross-entropy of the answer logits over the V + 3 item classes
    |z|^2(b)    mean over b's steps up to its last answer of the squared norm of z_t

Gradient. The executed commands and cues are plain one-hots (rollout(hard=True)): nothing goes back through HPC. Under
the lesion PFC's command acts on no step at all (real moves drive MEC in the study and the delay, the lesion holds the
pointer in the query), so the command head has no way to matter. The cue does act in the study and the delay: on a
step without an observation it is what CA1 compares the stored item with, so the mismatch n that PFC reads there
depends on the cue head, which stays at its initial values. Trained: the GRU, R_p, R_r and the answer head U_y; the
command head W_cmd and the cue head U_c get no gradient; exit 1's P_r is the frozen pretrained one of the main
network. Alternative recorded and not implemented: the answer loss going back through cue -> n.

Training. A fixed number of steps, no stop rule: AloneParams.steps at train.lr, then anneal_steps at
train.lr * anneal_lr_scale, in one run (the main network: its stop rule, then 3000 steps at a tenth of the learning
rate). Optimizer, clipping, batch, noise and activity cost are the main network's. The batches come from the main
network's random stream (make_rng(seed, TRAIN_KEY), same draws), and with the same GRU width the initial weights are
the main network's (make_route_pfc(model, seed)).

Evaluation. The episodes of a periodic and of the final evaluation are drawn exactly as the main network's
(tasks.route_train.eval_groups with the same random keys), so with the same config blocks "route" and "eval" the final
evaluation here runs on the very episodes of the main network's final evaluation, and the two can be compared episode
by episode. The final evaluation draws and runs a few conditions at a time (AloneParams.final_chunk) to bound the
memory; the episodes do not depend on that. A row holds, per (split, L, rule, delay): the strict episode accuracy, the fraction of single answers that
are right (answers_right / answers), B0 with an item / empty and B2 "far" apart, and for the replay rules how many
episodes got each position of the list right (pos_right).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import load_params, save_checkpoint, spread
from hpcpfc_lab.tasks.rollout import _episode_mean, _masked_ce
from hpcpfc_lab.tasks.route import REPLAY_RULES, RouteParams
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch, merge_routes
from hpcpfc_lab.tasks.route_rollout import RouteRollout, rollout
from hpcpfc_lab.tasks.route_train import (EVAL_KEY, FINAL_KEY, TRAIN_KEY, RouteEvalParams, RouteTrainConfig,
                                          _noise_seed, cond_chunks, delay_of, draw_batch, eval_conditions,
                                          eval_groups, load_route_train_config, make_optimizer, n_delays, pack_groups,
                                          pooled, trained_params)
from hpcpfc_lab.tasks.seq import make_rng

LESION = "pfc_alone"
HISTORY_KEYS = ("step", "total", "answer", "activity", "episode_acc", "answer_acc", "grad_norm", "lr", "sec", "T",
                "n_groups")


# ---- parameters -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class AloneParams:
    """steps: optimizer steps at train.lr. anneal_steps: further steps at train.lr * anneal_lr_scale.
    final_chunk: the final evaluation draws and runs the episodes of this many conditions (split, L, rule) at a time
    (tasks.route_train.run_eval's chunk; None: all at once, which holds every episode's own embedding in memory:
    about 9 GB for the main group's 87600 episodes)."""

    steps: int = 25000
    anneal_steps: int = 3000
    anneal_lr_scale: float = 0.1
    final_chunk: int | None = 12

    def __post_init__(self):
        if self.steps < 0 or self.anneal_steps < 0 or self.anneal_lr_scale <= 0:
            raise ValueError("need steps >= 0, anneal_steps >= 0 and anneal_lr_scale > 0")
        if self.final_chunk is not None and self.final_chunk < 1:
            raise ValueError("final_chunk must be at least 1 (or None)")

    @classmethod
    def from_dict(cls, d: dict) -> AloneParams:
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})

    @property
    def total(self) -> int:
        return int(self.steps + self.anneal_steps)

    def lr(self, step: int, base: float) -> float:
        """Learning rate of the optimizer step number `step` (0-based)."""
        return float(base * (self.anneal_lr_scale if step >= self.steps else 1.0))


@dataclass(frozen=True)
class AloneConfig:
    """base: the blocks shared with the main network's training config (model, route, exit1, train, eval, run, seeds;
    its controller and curriculum are not used here). alone: the fixed schedule."""

    base: RouteTrainConfig
    alone: AloneParams
    raw: dict


def load_alone_config(path_or_raw) -> AloneConfig:
    """From a JSON file or a loaded dict: a training config of tasks.route_train whose model has the lesion, plus the
    block "alone" (AloneParams)."""
    raw = json.loads(Path(path_or_raw).read_text()) if isinstance(path_or_raw, (str, Path)) else path_or_raw
    base = load_route_train_config(raw)
    if base.model.lesion != LESION:
        raise ValueError(f"the model's lesion is {base.model.lesion!r}: a PFC-alone config needs model.lesion = "
                         f"{LESION!r}")
    return AloneConfig(base=base, alone=AloneParams.from_dict(raw.get("alone", {})), raw=raw)


# ---- answers: targets, loss, score ----------------------------------------------------------------------------------

@dataclass
class AloneBatch:
    """A mixed batch cut after its last scored step, with the answers PFC alone owes (module docstring)."""

    mb: RouteMixedBatch      # steps 0 .. max(last); its groups are the full ones (their own T is longer)
    target: np.ndarray       # (T, B) answer class on the scored steps, -1 elsewhere
    live: np.ndarray         # (T, B) bool: the episode's steps up to its last answer
    first: np.ndarray        # (B,) the first scored step (the group's t_act)
    last: np.ndarray         # (B,) the last scored step

    @property
    def scored(self) -> np.ndarray:
        return self.target >= 0


def n_scored(rule: str, L: int) -> int:
    """Answers an episode owes: the L + 2 items of the list for a replay rule, else 1."""
    return L + 2 if rule in REPLAY_RULES else 1


def alone_batch(mb: RouteMixedBatch) -> AloneBatch:
    """The scored steps and their targets for every episode of mb, and mb cut after the last of them."""
    B = mb.B
    first, last = np.zeros(B, dtype=np.int64), np.zeros(B, dtype=np.int64)
    target = np.full((mb.T, B), -1)
    for g, sl in zip(mb.groups, mb.slices):
        n = n_scored(g.rule, g.L)
        if g.t_act + n > g.T or g.answers.shape[1] < n or (g.answers[:, :n] < 0).any():
            raise ValueError(f"{g.rule} L {g.L}: {n} answers from step {g.t_act} do not fit the episode")
        for i in range(n):
            target[g.t_act + i, sl] = g.answers[:, i]
        first[sl], last[sl] = g.t_act, g.t_act + n - 1
    T = int(last.max()) + 1
    cut = RouteMixedBatch(groups=mb.groups, n_items=mb.n_items, start=mb.start, obs=mb.obs[:T], move=mb.move[:T],
                          write=mb.write[:T], token=mb.token[:T], query=mb.query[:T], act=mb.act[:T],
                          valid=mb.valid[:T], E=mb.E)
    live = np.arange(T)[:, None] <= last[None, :]
    return AloneBatch(mb=cut, target=target[:T], live=live, first=first, last=last)


def alone_rollout(model, pfc, ab: AloneBatch) -> RouteRollout:
    """PFC's run on the cut batch, no labels, nothing going back through HPC. The lesion is the model's
    (ModelConfig.lesion); a model without it runs the same steps with HPC in place."""
    return rollout(model, pfc, ab.mb, labels=False, hard=True)


def alone_losses(ro: RouteRollout, ab: AloneBatch, lambda_z: float) -> dict[str, torch.Tensor]:
    """The loss terms of the module docstring (tensors; 'total' is the training loss)."""
    scored = ab.scored
    answer, _ = _episode_mean(_masked_ce(ro.y, ab.target, scored), scored)
    out = {"answer": answer.mean(), "activity": ro.y.sum() * 0}
    if ro.z is not None:
        out["activity"] = _episode_mean((ro.z ** 2).sum(dim=-1), ab.live)[0].mean()
    out["total"] = out["answer"] + lambda_z * out["activity"]
    return out


def alone_score(pred: np.ndarray, ab: AloneBatch) -> dict:
    """pred (T, B): the answer given at each step (RouteRollout.pred). An episode is right when every scored step is.
    Returns right (T, B) bool on the scored steps, n_right, n_scored, episode_correct (B,), episode_acc, and
    answer_acc: the fraction of all scored steps that are right."""
    scored = ab.scored
    right = (pred[:ab.target.shape[0]] == ab.target) & scored
    n_right, n = right.sum(axis=0), scored.sum(axis=0)
    correct = n_right == n
    return {"right": right, "n_right": n_right, "n_scored": n, "episode_correct": correct,
            "episode_acc": float(correct.mean()), "answer_acc": float(n_right.sum() / max(int(n.sum()), 1))}


# ---- one step -------------------------------------------------------------------------------------------------------

def alone_train_step(model, pfc, opt: torch.optim.Optimizer, mb: RouteMixedBatch, grad_clip: float) -> dict:
    """One optimizer step on the answers of mb. Returns the loss terms, the batch's strict episode accuracy and
    per-answer accuracy, the gradient norm before clipping and timings."""
    t0 = time.perf_counter()
    ab = alone_batch(mb)
    opt.zero_grad(set_to_none=True)
    ro = alone_rollout(model, pfc, ab)
    t1 = time.perf_counter()
    loss = alone_losses(ro, ab, model.cfg.activity_cost)
    if not bool(torch.isfinite(loss["total"])):
        raise FloatingPointError(f"non-finite loss: { {k: float(v.detach()) for k, v in loss.items()} }")
    loss["total"].backward()
    gnorm = torch.nn.utils.clip_grad_norm_(trained_params(model, pfc), grad_clip)
    if not bool(torch.isfinite(gnorm)):
        raise FloatingPointError("non-finite gradient")
    opt.step()
    sc = alone_score(ro.pred, ab)
    t2 = time.perf_counter()
    return {**{k: float(v.detach()) for k, v in loss.items()}, "episode_acc": sc["episode_acc"],
            "answer_acc": sc["answer_acc"], "grad_norm": float(gnorm), "t_forward": t1 - t0, "t_backward": t2 - t1,
            "T": ab.mb.T}


# ---- evaluation -----------------------------------------------------------------------------------------------------

_COUNTS = ("n", "correct", "answers", "answers_right", "n_item", "correct_item", "n_none", "correct_none", "n_far",
           "correct_far")


def run_alone_eval(model, pfc, rp: RouteParams, conds: list[dict], counts: list[int], rng: np.random.Generator,
                   noise_seed: int, batch_max: int, keep_episodes: bool = False,
                   chunk: int | None = None, predict=None) -> list[dict]:
    """PFC's answers on fresh episodes of each condition, counts[i] episodes per (condition, delay index i); the
    episodes and their packing are tasks.route_train.run_eval's, and so is `chunk` (conditions drawn and run at a
    time: the same episodes, less memory).

    predict: a function AloneBatch -> the answer given at each step (T, B) that replaces PFC's run (the baselines of
    hpcpfc_lab.baselines answer the same episodes without HPC); None: alone_rollout(model, pfc, ab).pred. `model` is
    then only used for its embedding E and n_items, which the episodes are drawn with.

    One row per (split, L, rule, delay): n, correct (episodes with every answer right), acc, answers (scored steps),
    answers_right, answer_acc; B0: n_item / correct_item (the stop site holds an item) and n_none / correct_none (it
    is empty); B2: n_far / correct_far (the answer is not X's neighbour on the route); replay rules: pos_right, the
    number of episodes that got each of the L + 2 positions right.
    keep_episodes: also per episode "ok", and "n_right" (replay), "k" (A3), "far" (B2), "has_item" (B0)."""
    E_fixed = model.cortex.E.detach().cpu().numpy()
    acc = {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(noise_seed))
        packs = ((lo, pack) for lo, part in cond_chunks(conds, chunk)
                 for pack in pack_groups(eval_groups(model, rp, part, counts, rng, batch_max), batch_max))
        for lo, pack in packs:
            ab = alone_batch(merge_routes([g[2] for g in pack], E_fixed))
            pred = alone_rollout(model, pfc, ab).pred if predict is None else predict(ab)
            sc = alone_score(pred, ab)
            for (ci, di, b), sl in zip(pack, ab.mb.slices):
                row = acc.setdefault((lo + ci, di), {**{k: 0 for k in _COUNTS}, "ok": [], "n_right": [], "k": [],
                                                      "far": [], "has_item": [],
                                                      "pos_right": np.zeros(n_scored(b.rule, b.L), dtype=np.int64)})
                ok = sc["episode_correct"][sl]
                row["n"] += b.B
                row["correct"] += int(ok.sum())
                row["answers"] += int(sc["n_scored"][sl].sum())
                row["answers_right"] += int(sc["n_right"][sl].sum())
                row["ok"] += ok.astype(int).tolist()
                if b.rule == "B0":
                    has = b.answer_slot >= 0
                    row["n_item"] += int(has.sum())
                    row["correct_item"] += int(ok[has].sum())
                    row["n_none"] += int((~has).sum())
                    row["correct_none"] += int(ok[~has].sum())
                    row["has_item"] += has.astype(int).tolist()
                if b.rule == "B2":
                    row["n_far"] += int(b.far.sum())
                    row["correct_far"] += int(ok[b.far].sum())
                    row["far"] += b.far.astype(int).tolist()
                if b.rule in REPLAY_RULES:
                    row["pos_right"] += sc["right"][b.t_act:b.t_act + b.L + 2, sl].sum(axis=1)
                    row["n_right"] += sc["n_right"][sl].tolist()
                if b.rule == "A3":
                    row["k"] += b.k.tolist()
    rows = []
    for (ci, di), r in sorted(acc.items()):
        c = conds[ci]
        rule = c["rule"]
        out = {"split": c["split"], "L": c["L"], "rule": rule, "region": c["region"], "items": c["items"],
               "delay": delay_of(rp, rule, di), "delay_index": di, "n": r["n"], "correct": r["correct"],
               "acc": r["correct"] / r["n"], "answers": r["answers"], "answers_right": r["answers_right"],
               "answer_acc": r["answers_right"] / r["answers"]}
        if rule == "B0":
            out.update({k: r[k] for k in ("n_item", "correct_item", "n_none", "correct_none")})
        if rule == "B2":
            out.update({k: r[k] for k in ("n_far", "correct_far")})
        if rule in REPLAY_RULES:
            out["pos_right"] = r["pos_right"].tolist()
        if keep_episodes:
            out["ok"] = r["ok"]
            for k, rules_k in (("n_right", REPLAY_RULES), ("k", ("A3",)), ("far", ("B2",)), ("has_item", ("B0",))):
                if rule in rules_k:
                    out[k] = r[k]
        rows.append(out)
    return rows


def alone_periodic_eval(model, pfc, c: RouteTrainConfig, seed: int, step: int, predict=None) -> dict:
    """The episodes of the main network's periodic evaluation of `step` (same random keys). predict: run_alone_eval's."""
    t0 = time.perf_counter()
    conds = eval_conditions(c.eval, c.route, c.train.rules, c.train.k_max, c.eval.periodic_splits)
    rows = run_alone_eval(model, pfc, c.route, conds, spread(c.eval.n, range(n_delays(c.route))),
                          make_rng(seed, EVAL_KEY, step, 0), _noise_seed(seed, EVAL_KEY, step, 1), c.eval.batch_max,
                          predict=predict)
    return {"step": int(step), "rows": rows, "seconds": time.perf_counter() - t0}


def alone_final_eval(model, pfc, c: RouteTrainConfig, seed: int, final_n: int | None = None,
                     chunk: int | None = None, predict=None, conds: list[dict] | None = None) -> dict:
    """The episodes of the main network's final evaluation (same random keys), every split. chunk: run_alone_eval's
    (AloneParams.final_chunk in a training run). predict: run_alone_eval's. conds: the conditions to run instead of
    all of eval_conditions (a pilot measures the time and memory of the heaviest ones; the episodes of a condition
    depend on the conditions drawn before it, so a subset other than a prefix gets other episodes)."""
    t0 = time.perf_counter()
    if conds is None:
        conds = eval_conditions(c.eval, c.route, c.train.rules, c.train.k_max)
    n = c.eval.final_n if final_n is None else int(final_n)
    rows = run_alone_eval(model, pfc, c.route, conds, [n] * n_delays(c.route), make_rng(seed, FINAL_KEY, 0),
                          _noise_seed(seed, FINAL_KEY, 1), c.eval.batch_max, keep_episodes=True, chunk=chunk,
                          predict=predict)
    return {"rows": rows, "seconds": time.perf_counter() - t0}


def format_alone_eval(ev: dict, ep: RouteEvalParams, rules) -> list[str]:
    """Accuracy table of one evaluation: a line per (split, rule), a column per L (strict episode accuracy); then,
    per split: the replay rules' accuracy per single answer, B0 with an item / empty, B2 with an answer that is not
    X's route neighbour."""
    rows = ev["rows"]
    strict = pooled(rows)
    extra = [("per answer", pooled(rows, "answers_right", "answers"), REPLAY_RULES),
             ("item", pooled(rows, "correct_item", "n_item"), ("B0",)),
             ("empty", pooled(rows, "correct_none", "n_none"), ("B0",)),
             ("far", pooled(rows, "correct_far", "n_far"), ("B2",))]
    cell = lambda v: f"{v:7.3f}" if v is not None else f"{'-':>7s}"
    lines = [f"{'':>26s}" + "".join(f"{'L' + str(L):>7s}" for L in ep.lengths)]
    for split in ep.splits:
        for rule in rules:
            vals = [strict.get((split, rule, L)) for L in ep.lengths]
            if all(v is None for v in vals):
                continue
            lines.append(f"{split + ' ' + rule:>26s}" + "".join(cell(v) for v in vals))
            for name, tab, which in extra:
                if rule in which:
                    lines.append(f"{split + ' ' + rule + ' ' + name:>26s}"
                                 + "".join(cell(tab.get((split, rule, L))) for L in ep.lengths))
    return lines


def alone_final_report(fe: dict, c: AloneConfig, seed: int, res: dict) -> list[str]:
    """The lines of final_report.txt. res: {"step", "stop"} of the evaluated checkpoint."""
    b = c.base
    return [f"PFC alone, seed {seed}, GRU {b.model.n_z}, at step {res['step']} (stop: {res['stop']}); strict episode "
            f"accuracy per (split, rule) and L; {b.eval.final_n} episodes per (rule, L, delay, split); trained L "
            f"{list(b.train.lengths)}"] + format_alone_eval(fe, b.eval, b.train.rules)


# ---- the training loop ----------------------------------------------------------------------------------------------

def train_alone(model, pfc, c: AloneConfig, seed: int, run_dir: Path, resume: bool = False, log=print,
                deadline: float | None = None) -> dict:
    """Train for c.alone.total steps (module docstring, "Training"). Writes run_dir/checkpoints/latest.pt every
    run.checkpoint_every steps, a kept step<N>.pt every run.keep_every steps, final.pt at the end, and history.json /
    evals.json. resume: continue from latest.pt (the continuation repeats the uninterrupted run). deadline
    (time.time()): once it has passed, stop at the next step boundary with latest.pt written, to be resumed
    ({"paused": True}). Returns {"step", "stop"}."""
    b, ap = c.base, c.alone
    tp, ep, rp = b.train, b.eval, b.run
    run_dir = Path(run_dir)
    ck_dir = run_dir / "checkpoints"
    opt = make_optimizer(model, pfc, tp)
    rng = make_rng(seed, TRAIN_KEY)
    history, evals, step = {k: [] for k in HISTORY_KEYS}, [], 0
    if resume:
        ck = load_params(ck_dir / "latest.pt", model, pfc, opt)
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        history, evals, step = ck["history"], ck["evals"], ck["step"]
        log(f"resumed from step {step}")

    def dump():
        (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
        (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))

    while True:
        if rp.keep_every and step % rp.keep_every == 0 and not (ck_dir / f"step{step:06d}.pt").exists():
            save_checkpoint(ck_dir / f"step{step:06d}.pt", step, model, pfc, opt, rng, None)
        if step % ep.every == 0 and (not evals or evals[-1]["step"] != step):
            ev = alone_periodic_eval(model, pfc, b, seed, step)
            evals.append(ev)
            train_acc = [a for (s, _, L), a in pooled(ev["rows"]).items() if s == "train" and L in tp.lengths]
            log(f"eval step {step}: train split, trained L: mean {np.mean(train_acc):.3f}, min {np.min(train_acc):.3f} "
                f"({ev['seconds']:.1f} s)")
            for line in format_alone_eval(ev, ep, tp.rules):
                log("  " + line)
        if step >= ap.total:
            break
        if deadline is not None and time.time() > deadline:
            save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, None, history, evals)
            dump()
            log(f"paused at step {step} (deadline); resume from latest.pt")
            return {"step": step, "stop": None, "paused": True}
        lr = ap.lr(step, tp.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        if step == ap.steps and ap.anneal_steps > 0:
            log(f"step {step}: learning rate {tp.lr} -> {lr} for the last {ap.anneal_steps} steps")
        mb = draw_batch(model, b.route, tp, rng)
        t0 = time.perf_counter()
        r = alone_train_step(model, pfc, opt, mb, tp.grad_clip)
        rec = {**r, "step": step, "lr": lr, "sec": time.perf_counter() - t0, "n_groups": len(mb.groups)}
        for k in HISTORY_KEYS:
            history[k].append(rec[k])
        step += 1
        if step % rp.log_every == 0:
            m = {k: float(np.mean(history[k][-rp.log_every:])) for k in ("total", "answer", "activity", "episode_acc",
                                                                         "answer_acc", "grad_norm", "sec")}
            log(f"step {step:6d}  total {m['total']:.4f}  answer {m['answer']:.4f}  |z|^2 {m['activity']:.2f}  "
                f"batch acc {m['episode_acc']:.3f} (per answer {m['answer_acc']:.3f})  |grad| {m['grad_norm']:.3g}  "
                f"lr {lr:g}  {m['sec']:.2f} s/step")
        if step % rp.checkpoint_every == 0:
            save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, None, history, evals)
            dump()
    save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, None, history, evals, {"stop": "steps"})
    save_checkpoint(ck_dir / "final.pt", step, model, pfc, opt, None, None, extra={"stop": "steps"})
    dump()
    log(f"stopped at step {step}: the fixed number of steps")
    return {"step": step, "stop": "steps"}


def alone_summary(c: AloneConfig) -> str:
    b, ap = c.base, c.alone
    tp, ep = b.train, b.eval
    return (f"lesion {b.model.lesion}, GRU {b.model.n_z}, d_read {b.model.d_read}, N_a {b.model.n_a}; rules "
            f"{tp.rules}, L {tp.lengths}, delays {b.route.delays} (B0: {b.route.b0_segments} segments), k_max "
            f"{tp.k_max}, batch {tp.batch}, lr {tp.lr} for {ap.steps} steps then x {ap.anneal_lr_scale} for "
            f"{ap.anneal_steps}, clip {tp.grad_clip}, sigma {b.model.noise_sigma}, lambda_z "
            f"{b.model.activity_cost}; object sets with fresh embeddings per episode {b.route.resample_sets}; eval "
            f"every {ep.every}, n {ep.n}, lengths {ep.lengths}, splits {list(ep.splits)} (periodic: "
            f"{ep.periodic_splits or 'all'}); exit 1: {b.exit1}")
