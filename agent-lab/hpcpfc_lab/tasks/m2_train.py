"""M2b: training PFC on stage A with a curriculum over L, periodic evaluation and checkpoints (model spec 8-9,
task spec 5).

Training: every step draws a fresh mixed batch from the current curriculum level (tasks.curriculum) and takes one
optimizer step (tasks.train.train_step: PFC's own choices, the oracles' DAgger labels, lambda_aux fixed).

Evaluation: every `eval.every` steps, each (rule, L) of `eval.lengths` on each split, `eval.n` episodes spread evenly
over the delays. A split fixes the region, the object set and A3's range of k:

    train         training region, training objects, k <= k_max (the training distribution; the curriculum uses it)
    test_region   test region, otherwise as train
    test_items    test objects, otherwise as train
    test_both     test region and test objects
    k_extrap      A3 only, L > k_max: k in (k_max, L], otherwise as train

A split may also set "embeddings": "episode" (every episode draws fresh object embeddings, variant resample_items;
drawn from the evaluation stream right after the group's episodes) or "fixed" (the model's E; the default).

A split with objects that cannot fill a sequence of L distinct objects is skipped at that L (the 20 test objects;
decisions 2026-11-02: object generalization only at L <= 16). The final evaluation runs the same conditions with
`eval.final_n` episodes per (rule, L, D, split) and keeps each A3 episode's k.

Random streams (all from the run's seed): training batches make_rng(seed, TRAIN_KEY); evaluation episodes
make_rng(seed, EVAL_KEY, step); PFC's noise during an evaluation comes from a forked torch generator, so evaluating
does not change the training run. A run resumed from a checkpoint repeats the uninterrupted run exactly.

M2c: a run may start from another run's trained parameters (train(init=...): parameters only, a fresh optimizer; the
step count starts at 0), and keeps a params + optimizer checkpoint every `run.keep_every` steps (step000000.pt is
the starting point) for later diagnostics.

M2e: rules trained by REINFORCE (TrainParams.rl_rules, A4; tasks.reinforce) keep their per-L baseline in latest.pt,
so a resumed run repeats the uninterrupted one exactly (the sampled choices come from torch's generator, saved too).
The init block may also load the source run's optimizer state ("optimizer": true). Evaluations record what PFC does
on A4 (tasks.reinforce.trajectory_stats): a summary per row ("a4"), and per episode in the final evaluation.

M2e-cue: with TrainParams.rl_cue_label > 0 the history also keeps the cue label loss and agreement; the log shows
A4's fraction of compared steps cueing Y per L at every evaluation (a4_cue_y).
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.config import ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.paths import runs_root
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks import curriculum as cur
from hpcpfc_lab.tasks.curriculum import CurriculumParams, CurriculumState
from hpcpfc_lab.tasks.mixed import episode_embeddings, merge
from hpcpfc_lab.tasks.reinforce import Baseline, summarize_stats, trajectory_stats
from hpcpfc_lab.tasks.rollout import rollout, score
from hpcpfc_lab.tasks.seq import REPLAY_RULES, SeqParams, make_batch, make_rng
from hpcpfc_lab.tasks.train import TrainParams, draw_batch, make_optimizer, train_step, trainable

TRAIN_KEY = 40
EVAL_KEY = 41
FINAL_KEY = 42

HISTORY_KEYS = ("step", "level", "total", "answer", "cmd", "cue", "activity", "episode_acc", "answer_acc",
                "cmd_agree", "cue_agree", "grad_norm", "sec", "T", "rl", "entropy_cmd", "entropy_cue", "rl_reward",
                "cue_label", "cue_label_agree")


@dataclass(frozen=True)
class EvalParams:
    lengths: tuple = (2, 3, 4, 6, 8, 12, 16, 24)
    splits: dict = field(default_factory=lambda: {
        "train": {"region": "train", "items": "train", "k": "train"},
        "test_region": {"region": "test", "items": "train", "k": "train"},
        "test_items": {"region": "train", "items": "test", "k": "train"},
        "test_both": {"region": "test", "items": "test", "k": "train"},
        "k_extrap": {"region": "train", "items": "train", "k": "extrap"},
    })
    curriculum_split: str = "train"
    every: int = 250
    n: int = 64              # episodes per (rule, L, split) at a periodic evaluation, spread over the delays
    final_n: int = 200       # episodes per (rule, L, D, split) in the final evaluation
    batch_max: int = 128     # episodes per rollout

    @classmethod
    def from_dict(cls, d: dict) -> EvalParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "lengths" in kw:
            kw["lengths"] = tuple(int(L) for L in kw["lengths"])
        if "splits" in kw:
            kw["splits"] = {k: dict(v) for k, v in kw["splits"].items() if not k.startswith("_")}
        return cls(**kw)


@dataclass(frozen=True)
class RunParams:
    checkpoint_every: int = 500
    log_every: int = 50
    keep_every: int | None = None    # M2c: checkpoints/step<N>.pt every keep_every steps, kept (None = none)

    @classmethod
    def from_dict(cls, d: dict) -> RunParams:
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})


def load_train_config(path_or_raw) -> tuple:
    """(ModelConfig, SeqParams, TrainParams, CurriculumParams, EvalParams, RunParams, seeds, raw) from a JSON file or
    an already loaded dict (run_meta.json's config, when resuming)."""
    raw = load_json(path_or_raw) if isinstance(path_or_raw, (str, Path)) else path_or_raw
    return (model_config_from_dict(raw["model"], "m2_train"), SeqParams.from_dict(raw.get("seq", {})),
            TrainParams.from_dict(raw.get("train", {})), CurriculumParams.from_dict(raw.get("curriculum", {})),
            EvalParams.from_dict(raw.get("eval", {})), RunParams.from_dict(raw.get("run", {})),
            [int(s) for s in raw["seeds"]], raw)


# --- starting from another run (M2c) ---------------------------------------------------------------------------

def _strip_docs(d):
    if isinstance(d, dict):
        return {k: _strip_docs(v) for k, v in d.items() if not k.startswith("_")}
    return d


def init_source(raw: dict, seed: int) -> dict | None:
    """The checkpoint a new run of `seed` starts from (config block "init"), after checking that the source run
    was built with the same model and seq settings; None without an init block."""
    init = raw.get("init")
    if not init:
        return None
    runs = {str(k): v for k, v in init["runs"].items() if not str(k).startswith("_")}
    if str(seed) not in runs:
        raise KeyError(f"config init block has no source run for seed {seed}")
    src = runs_root() / runs[str(seed)]
    src_meta = json.loads((src / "run_meta.json").read_text())
    if int(src_meta["seed"]) != seed:
        raise ValueError(f"source run {src} has seed {src_meta['seed']}, not {seed}")
    for block in ("model", "seq"):
        if _strip_docs(src_meta["config"][block]) != _strip_docs(raw[block]):
            raise ValueError(f"source run {src} differs from this config in block {block!r}")
    path = src / "checkpoints" / init.get("checkpoint", "final.pt")
    ck = torch.load(path, weights_only=False)
    return {"checkpoint": str(path), "source_run": src.name, "source_step": int(ck["step"]),
            "source_stop": ck.get("stop"), "source_commit": src_meta["commit"],
            "optimizer": bool(init.get("optimizer", False))}


# --- evaluation ------------------------------------------------------------------------------------------------

def eval_conditions(ep: EvalParams, sp: SeqParams, rules, k_max: int | None) -> list[dict]:
    """Every evaluated (split, L, rule) with its region, object set and A3's k range."""
    out = []
    for split, spec in ep.splits.items():
        lo, hi = sp.item_sets[spec["items"]]
        emb = spec.get("embeddings", "fixed")
        if emb not in ("fixed", "episode"):
            raise ValueError(f"unknown embeddings setting {emb!r} in split {split!r}")
        for L in ep.lengths:
            if hi - lo < L:
                continue
            for rule in rules:
                if spec["k"] == "extrap":
                    if rule != "A3" or k_max is None or L <= k_max:
                        continue
                    k_range = (k_max + 1, L)
                elif spec["k"] == "train":
                    k_range = None if k_max is None else (1, k_max)
                else:
                    raise ValueError(f"unknown k setting {spec['k']!r} in split {split!r}")
                out.append({"split": split, "L": int(L), "rule": rule, "region": spec["region"],
                            "items": spec["items"], "k_range": k_range, "embeddings": emb})
    return out


def spread(n: int, delays) -> list[int]:
    """n episodes spread as evenly as possible over the delays (the first ones get the remainder)."""
    base, extra = divmod(int(n), len(delays))
    return [base + (i < extra) for i in range(len(delays))]


def run_eval(model, pfc, sp: SeqParams, conds: list[dict], counts: dict, rng: np.random.Generator, noise_seed: int,
             batch_max: int, keep_episodes: bool = False, token_dim: int | None = None,
             n_answers: int | None = None) -> list[dict]:
    """PFC's own run on fresh episodes of each condition, counts[D] episodes per (condition, D).
    token_dim, n_answers: passed to tasks.mixed.merge (M3: a PFC extended to stage B; None = stage A's).

    Returns one row per (split, L, rule, D): n, correct, cmd_agree (fraction of labelled query steps whose executed
    command equals the oracle's). A4 rows also carry "a4", a summary of what PFC did (tasks.reinforce.summarize_stats).
    With keep_episodes: A3 rows also carry each episode's k and correctness ("k", "ok"),
    A2 rows each episode's slot of X and correctness ("x_slot", "ok"), replay rows (A1, A5) the number of episodes
    right at each answer of the replay, in order ("pos_correct", L + 1 counts), A4 rows each episode's slots of X and
    Y, correctness and trajectory statistics ("x_slot", "y_slot", "ok", "traj": {name: list})."""
    E_fixed = model.cortex.E.detach().cpu().numpy()
    groups = []
    for ci, c in enumerate(conds):
        for D, n in counts.items():
            left = int(n)
            while left > 0:
                b = make_batch(c["rule"], c["L"], int(D), min(left, batch_max), rng, model.cfg.n_items,
                               model.mec.grid.side, sp.regions[c["region"]], sp.item_sets[c["items"]],
                               sp.query_slack, c["k_range"])
                E = (episode_embeddings(E_fixed, model.cfg.n_items, b.B, rng)
                     if c.get("embeddings", "fixed") == "episode" else None)
                groups.append((ci, int(D), b, E))
                left -= b.B
    # pack groups of similar length together (less padding)
    groups.sort(key=lambda g: g[2].T)
    packs, cur_pack, size = [], [], 0
    for g in groups:
        if size + g[2].B > batch_max and cur_pack:
            packs.append(cur_pack)
            cur_pack, size = [], 0
        cur_pack.append(g)
        size += g[2].B
    if cur_pack:
        packs.append(cur_pack)

    acc = {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(noise_seed))
        for pack in packs:
            mb = merge([g[2] for g in pack], None, sp.k_scale, token_dim, n_answers)
            if any(g[3] is not None for g in pack):
                mb.E = np.concatenate([np.broadcast_to(E_fixed, (g[2].B,) + E_fixed.shape) if g[3] is None else g[3]
                                       for g in pack])
            ro = rollout(model, pfc, mb, labels=True)
            correct = score(ro, mb)["episode_correct"]
            scored = (mb.target >= 0) & mb.valid
            right = (ro.pred == mb.target) & scored
            q = mb.query & mb.valid & mb.aux[None, :]
            agree = ((ro.cmd == ro.lab_cmd) & q).sum(axis=0)
            labelled = q.sum(axis=0)
            for (ci, D, b, _), sl in zip(pack, mb.slices):
                row = acc.setdefault((ci, D), {**{k: v for k, v in conds[ci].items() if k != "k_range"}, "D": D,
                                               "n": 0, "correct": 0, "agree": 0, "labelled": 0, "k": [], "x_slot": [],
                                               "y_slot": [], "ok": [], "pos_correct": None, "traj": []})
                row["n"] += b.B
                row["correct"] += int(correct[sl].sum())
                row["agree"] += int(agree[sl].sum())
                row["labelled"] += int(labelled[sl].sum())
                if keep_episodes and b.rule in ("A2", "A3"):
                    row["k" if b.rule == "A3" else "x_slot"] += (b.k if b.rule == "A3" else b.x_slot).tolist()
                    row["ok"] += correct[sl].astype(int).tolist()
                if b.rule == "A4":
                    row["traj"].append(trajectory_stats(ro, b, sl))
                    if keep_episodes:
                        row["x_slot"] += b.x_slot.tolist()
                        row["y_slot"] += b.y_slot.tolist()
                        row["ok"] += correct[sl].astype(int).tolist()
                if keep_episodes and b.rule in REPLAY_RULES:
                    times = np.flatnonzero(scored[:, sl.start])         # the group's answer steps, in order
                    pc = right[times][:, sl].sum(axis=1)
                    row["pos_correct"] = pc if row["pos_correct"] is None else row["pos_correct"] + pc
    rows = []
    for (ci, D), r in sorted(acc.items()):
        out = {k: r[k] for k in ("split", "L", "rule", "region", "items", "D", "n", "correct")}
        out["acc"] = r["correct"] / r["n"]
        out["cmd_agree"] = r["agree"] / r["labelled"] if r["labelled"] else None
        if keep_episodes and r["k"]:
            out["k"], out["ok"] = r["k"], r["ok"]
        if keep_episodes and r["x_slot"]:
            out["x_slot"], out["ok"] = r["x_slot"], r["ok"]
        if keep_episodes and r["pos_correct"] is not None:
            out["pos_correct"] = r["pos_correct"].tolist()
        if r["traj"]:
            out["a4"] = summarize_stats(r["traj"])
            if keep_episodes:
                out["x_slot"], out["y_slot"], out["ok"] = r["x_slot"], r["y_slot"], r["ok"]
                out["traj"] = {k: np.concatenate([t[k] for t in r["traj"]]).tolist() for k in r["traj"][0]}
        rows.append(out)
    return rows


def by_condition(rows: list[dict]) -> dict:
    """Episode accuracy per (split, rule, L), pooled over the delays."""
    tot = {}
    for r in rows:
        t = tot.setdefault((r["split"], r["rule"], r["L"]), [0, 0])
        t[0] += r["correct"]
        t[1] += r["n"]
    return {k: c / n for k, (c, n) in tot.items()}


def _noise_seed(seed: int, *key: int) -> int:
    return int(make_rng(seed, *key).integers(2 ** 62))


def periodic_eval(model, pfc, sp, tp: TrainParams, ep: EvalParams, seed: int, step: int) -> dict:
    t0 = time.perf_counter()
    conds = eval_conditions(ep, sp, tp.rules, tp.k_max)
    counts = dict(zip(tp.delays, spread(ep.n, tp.delays)))
    rows = run_eval(model, pfc, sp, conds, counts, make_rng(seed, EVAL_KEY, step, 0),
                    _noise_seed(seed, EVAL_KEY, step, 1), ep.batch_max)
    return {"step": int(step), "rows": rows, "seconds": time.perf_counter() - t0}


def final_eval(model, pfc, sp, tp: TrainParams, ep: EvalParams, seed: int) -> dict:
    t0 = time.perf_counter()
    conds = eval_conditions(ep, sp, tp.rules, tp.k_max)
    counts = {D: ep.final_n for D in tp.delays}
    rows = run_eval(model, pfc, sp, conds, counts, make_rng(seed, FINAL_KEY, 0), _noise_seed(seed, FINAL_KEY, 1),
                    ep.batch_max, keep_episodes=True)
    return {"rows": rows, "seconds": time.perf_counter() - t0}


def format_eval(ev: dict, ep: EvalParams, rules) -> list[str]:
    """Accuracy table of one evaluation: a line per (split, rule), a column per L."""
    accs = by_condition(ev["rows"])
    head = f"{'':>18s}" + "".join(f"{'L' + str(L):>7s}" for L in ep.lengths)
    lines = [head]
    for split in ep.splits:
        for rule in rules:
            cells = [accs.get((split, rule, L)) for L in ep.lengths]
            if all(c is None for c in cells):
                continue
            lines.append(f"{split + ' ' + rule:>18s}" + "".join(f"{c:7.3f}" if c is not None else f"{'-':>7s}"
                                                                 for c in cells))
    cue = a4_cue_y(ev["rows"], ep.curriculum_split)
    if cue:
        lines.append(f"{ep.curriculum_split + ' A4 cue Y':>18s}" + "".join(
            f"{cue[L]:7.3f}" if L in cue else f"{'-':>7s}" for L in ep.lengths))
    return lines


def a4_cue_y(rows: list[dict], split: str) -> dict:
    """A4's fraction of compared steps (nothing observed, no jump) on which PFC cues Y, per L on one split: the mean
    over the episodes that have such steps, pooled over the delays."""
    tot = {}
    for r in rows:
        a = r.get("a4")
        if r["split"] != split or a is None or a.get("mean_cue_y") is None:
            continue
        t = tot.setdefault(r["L"], [0.0, 0])
        t[0] += a["mean_cue_y"] * a["n_cue_y"]
        t[1] += a["n_cue_y"]
    return {L: s / n for L, (s, n) in tot.items() if n}


# --- checkpoints -----------------------------------------------------------------------------------------------

def new_history() -> dict:
    return {k: [] for k in HISTORY_KEYS}


def save_checkpoint(path: Path, step: int, model, pfc, opt, rng: np.random.Generator | None,
                    cstate: CurriculumState | None, history: dict | None = None, evals: list | None = None,
                    extra: dict | None = None) -> None:
    """Trained parameters and optimizer; with rng / cstate / history / evals, everything a resume needs.
    Written to a temporary file first, then renamed (a crash never leaves a half-written checkpoint)."""
    state = {"step": int(step), "params": {n: p.detach().clone() for n, p in trainable(model, pfc)},
             "optimizer": opt.state_dict(), **(extra or {})}
    if rng is not None:
        state["numpy_rng"] = rng.bit_generator.state
        state["torch_rng"] = torch.get_rng_state()
    if cstate is not None:
        state["curriculum"] = cstate.to_dict()
    if history is not None:
        state["history"] = history
    if evals is not None:
        state["evals"] = evals
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_params(path: Path, model, pfc, opt=None) -> dict:
    """Copy a checkpoint's trained parameters (and the optimizer's state, if opt is given) in place; return it."""
    ck = torch.load(path, weights_only=False)
    params = dict(trainable(model, pfc))
    if set(params) != set(ck["params"]):
        raise KeyError(f"checkpoint parameters {sorted(ck['params'])} differ from the model's {sorted(params)}")
    with torch.no_grad():
        for n, v in ck["params"].items():
            params[n].copy_(v)
    if opt is not None:
        opt.load_state_dict(ck["optimizer"])
    return ck


# --- the training loop -----------------------------------------------------------------------------------------

def train(model, pfc, sp: SeqParams, tp: TrainParams, cp: CurriculumParams, ep: EvalParams, rp: RunParams,
          seed: int, run_dir: Path, resume: bool = False, log=print, init: Path | None = None,
          init_optimizer: bool = False) -> dict:
    """Train until the curriculum stops (tasks.curriculum.done). Writes run_dir/checkpoints/latest.pt every
    rp.checkpoint_every steps, a params-only checkpoint at every widening and at the end, step<N>.pt every
    rp.keep_every steps (if set), and history.json / evals.json next to the checkpoints.
    init: a checkpoint whose trained parameters a new run starts from (the optimizer starts fresh unless
    init_optimizer, M2e: then it also takes the checkpoint's optimizer state); ignored on resume, where latest.pt
    holds everything. Returns {"step", "stop", "curriculum"}."""
    run_dir = Path(run_dir)
    ck_dir = run_dir / "checkpoints"
    opt = make_optimizer(model, pfc, tp)
    rng = make_rng(seed, TRAIN_KEY)
    cstate, history, evals, step = CurriculumState(), new_history(), [], 0
    baseline = Baseline(tp.rl_baseline_decay, tp.rl_baseline_init) if tp.rl_rules else None
    if init is not None and not resume:
        ck = load_params(Path(init), model, pfc, opt if init_optimizer else None)
        log(f"initialized from {init} (its step {ck['step']}); "
            f"{'its optimizer state' if init_optimizer else 'fresh optimizer'}")
    if resume:
        ck = load_params(ck_dir / "latest.pt", model, pfc, opt)
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        cstate = CurriculumState.from_dict(ck["curriculum"])
        history, evals, step = ck["history"], ck["evals"], ck["step"]
        for k in HISTORY_KEYS:
            history.setdefault(k, [float("nan")] * len(history["step"]))
        if baseline is not None:
            baseline = Baseline.from_dict(ck["rl_baseline"])
        log(f"resumed from step {step} (level {cstate.level}, lengths {cp.lengths(cstate.level)})")

    def rl_extra() -> dict:
        return {} if baseline is None else {"rl_baseline": baseline.to_dict()}

    def dump():
        (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
        (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))

    stop = None
    while True:
        if rp.keep_every and step % rp.keep_every == 0 and not (ck_dir / f"step{step:06d}.pt").exists():
            save_checkpoint(ck_dir / f"step{step:06d}.pt", step, model, pfc, opt, None, None)
        if step % ep.every == 0 and (not evals or evals[-1]["step"] != step):
            ev = periodic_eval(model, pfc, sp, tp, ep, seed, step)
            accs = by_condition(ev["rows"])
            train_acc = {(r, L): a for (s, r, L), a in accs.items() if s == ep.curriculum_split}
            level_before = cstate.level
            chk = cur.check(cp, cstate, step, train_acc, tp.rules)
            ev.update(level=level_before, lengths=list(cp.lengths(level_before)), curriculum=chk)
            evals.append(ev)
            log(f"eval step {step}: level {level_before} (L {cp.lengths(level_before)}), training-split min "
                f"{chk['min_acc']:.3f}, pass {cstate.streak if chk['pass'] else 0}/{cp.patience}"
                f"{', ' + chk['event'] if chk['event'] else ''} ({ev['seconds']:.1f} s)")
            for line in format_eval(ev, ep, tp.rules):
                log("  " + line)
            if chk["event"] == "widen":
                save_checkpoint(ck_dir / f"widen_step{step:06d}_L{max(cp.lengths(level_before))}.pt", step, model,
                                pfc, opt, None, None)
                log(f"curriculum: level {cstate.level}, lengths {cp.lengths(cstate.level)}")
            elif chk["event"] == "last_passed":
                log(f"curriculum: last level passed at step {step}; stop at step {step + cp.consolidate_steps}")
            for fc in chk.get("fail_checks", []):
                log(f"fail check at step {step}: {fc['rule']} training-split mean over L {fc['lengths']} "
                    f"{fc['mean']:.3f} ({'below' if fc['failed'] else 'not below'} {fc['below']})")
        stop = cur.done(cp, cstate, step)
        if stop is not None:
            break
        tpl = dataclasses.replace(tp, lengths=cp.lengths(cstate.level))
        mb = draw_batch(model, sp, tpl, rng)
        t0 = time.perf_counter()
        if tp.lr_warmup > 0:
            for group in opt.param_groups:
                group["lr"] = tp.lr * min(1.0, (step + 1) / tp.lr_warmup)
        r = train_step(model, pfc, opt, mb, tpl, baseline)
        sec = time.perf_counter() - t0
        rec = {**r, "step": step, "level": cstate.level, "sec": sec, "T": mb.T}
        for k in HISTORY_KEYS:
            v = rec.get(k)
            history[k].append(float("nan") if v is None else v)
        step += 1
        if step % rp.log_every == 0:
            w = slice(-rp.log_every, None)
            m = {k: float(np.nanmean(history[k][w])) for k in ("total", "answer", "cmd", "cue", "episode_acc",
                                                                 "cmd_agree", "grad_norm", "sec")}
            rl_msg = ""
            if baseline is not None:
                mr = {k: float(np.nanmean(history[k][w])) for k in ("rl", "entropy_cmd", "entropy_cue", "rl_reward")}
                rl_msg = (f"  rl {mr['rl']:.4f}  {'/'.join(tp.rl_rules)} reward {mr['rl_reward']:.3f}  "
                          f"H cmd {mr['entropy_cmd']:.3f} cue {mr['entropy_cue']:.3f}")
                if tp.rl_cue_label > 0:
                    mc = {k: float(np.nanmean(history[k][w])) for k in ("cue_label", "cue_label_agree")}
                    rl_msg += f"  cue label {mc['cue_label']:.4f} on Y {mc['cue_label_agree']:.3f}"
            log(f"step {step:6d}  level {cstate.level}  total {m['total']:.4f}  answer {m['answer']:.4f}  "
                f"cmd {m['cmd']:.4f}  cue {m['cue']:.4f}  batch episode acc {m['episode_acc']:.3f}  "
                f"cmd agree {m['cmd_agree']:.3f}  |grad| {m['grad_norm']:.3g}  {m['sec']:.2f} s/step{rl_msg}")
        if step % rp.checkpoint_every == 0:
            save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals, rl_extra())
            dump()
    save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals,
                    {"stop": stop, **rl_extra()})
    save_checkpoint(ck_dir / "final.pt", step, model, pfc, opt, None, None, extra={"stop": stop})
    dump()
    log(f"stopped at step {step}: {stop}")
    return {"step": step, "stop": stop, "curriculum": cstate.to_dict()}


def config_summary(cfg: ModelConfig, tp: TrainParams, cp: CurriculumParams, ep: EvalParams) -> str:
    warm = f", lr warmup {tp.lr_warmup} steps" if tp.lr_warmup else ""
    rl = (f"; REINFORCE {tp.rl_rules} x {tp.rl_batch} on top, weight {tp.rl_weight}, entropy cmd {tp.rl_entropy_cmd} "
          f"cue {tp.rl_entropy_cue}, baseline decay {tp.rl_baseline_decay} init {tp.rl_baseline_init}, cue label "
          f"{tp.rl_cue_label}, fail check {cp.fail_check}" if tp.rl_rules else "")
    return (f"rules {tp.rules}, delays {tp.delays}, k_max {tp.k_max}, batch {tp.batch}, lr {tp.lr}, "
            f"lambda_aux {tp.lambda_aux}, sigma {cfg.noise_sigma}, lambda_z {cfg.activity_cost}; curriculum levels "
            f"{cp.levels}, criterion {cp.criterion} x {cp.patience}, consolidate {cp.consolidate_steps}, max "
            f"{cp.max_steps}; eval every {ep.every}, n {ep.n}, splits {list(ep.splits)}{warm}{rl}")
