"""v3-M4: the PFC of v3-M3 trained on B1, B3, B4 (tasks.route_space) added to the six route tasks, by imitation of
the scripted controllers (handoff 2026-11-15_v3-m4-prep.md; plan agreed with the user 2026-11-16).

Start. A finished v3-M3 run's checkpoint (the block "init": the run per seed and the checkpoint file). Its PFC is
widened (init_from_m3): the token gets the three rule bits of B1, B3, B4 (three new input columns of the GRU, zero at
the start, so on the six old rules the widened PFC computes what the old one did), and the answers get the 28 classes
after the V + 3 items (a new linear head W_y, GRUPFC's n_binary; PyTorch's default initialization from the run's
seed). Everything else is copied. The optimizer is a fresh Adam with a linear warm-up (train.lr_warmup), as v1.2 did
when it added tasks to a trained PFC. The step count starts at 0.

Exit 1 (the block "exit1", tasks.route_train.setup_exit1, applied after the checkpoint is loaded):
    {"pretrained": <file>, "rms": 1, "freeze": true}   P_r replaced by a saved one, e.g. part 1's format that repeats
                                                       along x with the 32 cells between the regions (the main line)
    {"freeze": true}                                   the checkpoint's own learned P_r stays (the control)

Training: tasks.route_train's step (train_step: PFC's own choices in the forward pass, DAgger labels, the answer term
through HPC open loop) on mixed batches of every trained rule, old and new: each episode draws a (rule, L, delay)
uniformly (tasks.route_mixed; B1 and B3 have four delays, the carried segments 0 .. 3, the other rules three).

Evaluation: PFC's own run on fresh episodes, per split (region and object set). A row is one (split, L, rule, delay)
as in tasks.route_train, with the counts v3-M3 reported for the old rules, and for the new ones:
    B3, B4   n_plain / correct_plain   the questions that are not a shortcut (tasks.route_space: B3 the nearer one
                                       is not the later on the route; B4 X and Y are not route neighbours)
    B1, B3   n_empty / correct_empty   the episodes whose stop site ("me") is empty
The stop rule is tasks.curriculum's with a single level, on the split eval.curriculum_split, over every trained rule.

Running out of time (train(hours=...)): training pauses at a step boundary, writes checkpoints/latest.pt and
returns; a resume continues exactly (the random streams are in the checkpoint).

Random streams: as tasks.route_train with one more key (STREAM), so they differ from v3-M3's.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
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
from hpcpfc_lab.tasks.route import REPLAY_RULES, TOKEN_DIM, RouteParams, make_route_batch
from hpcpfc_lab.tasks.route import n_answers as item_answers
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch, merge_routes, route_combos, rule_delays, sample_route_mixed
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_rollout import loss_masks, rollout, score
from hpcpfc_lab.tasks.route_space import (ME_RULES, SPACE_RULES, TOKEN_DIM_SPACE, SpaceParams, make_space_batch,
                                          n_answers)
from hpcpfc_lab.tasks.route_train import (EVAL_KEY, FINAL_KEY, HISTORY_KEYS, TRAIN_KEY, RouteEvalParams,
                                          RouteRunParams, RouteTrainParams, _nanmean, _noise_seed, _strip_docs,
                                          eval_conditions, learned_verdict, make_optimizer, new_history, pooled,
                                          train_step)
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.train import trainable

STREAM = 4      # last key of this module's random streams (v3-M4)


@dataclass(frozen=True)
class SpaceTrainConfig:
    model: ModelConfig
    route: RouteParams
    space: SpaceParams
    controller: ControllerParams
    train: RouteTrainParams
    curriculum: CurriculumParams
    eval: RouteEvalParams
    run: RouteRunParams
    exit1: dict
    init: dict
    seeds: list
    raw: dict


def load_space_train_config(path_or_raw) -> SpaceTrainConfig:
    """From a JSON file or an already loaded dict (run_meta.json's config, when resuming)."""
    raw = load_json(path_or_raw) if isinstance(path_or_raw, (str, Path)) else path_or_raw
    preset = raw.get("preset", "v3.3")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    cfg = model_config_from_dict({**PRESETS[preset], **_strip_docs(raw.get("model", {}))}, "route_space_train")
    return SpaceTrainConfig(
        model=cfg, route=RouteParams.from_dict(raw.get("route", {})),
        space=SpaceParams.from_dict(raw.get("space", {})),
        controller=ControllerParams.from_dict(raw.get("controller", {})),
        train=RouteTrainParams.from_dict(raw.get("train", {})),
        curriculum=CurriculumParams.from_dict(raw.get("curriculum", {})),
        eval=RouteEvalParams.from_dict(raw.get("eval", {})), run=RouteRunParams.from_dict(raw.get("run", {})),
        exit1=_strip_docs(raw.get("exit1", {})), init=_strip_docs(raw.get("init", {})),
        seeds=[int(s) for s in raw.get("seeds", [0])], raw=raw)


# ---- the widened PFC and its start ----------------------------------------------------------------------------------

def make_space_pfc(model, rp: RouteParams, init_seed: int) -> GRUPFC:
    """A GRU PFC for the nine rules: the token of TOKEN_DIM_SPACE numbers, and after the V + 3 item answers the
    classes of tasks.route_space (NEAR, DIRECTIONS, dx, dy) on a linear head. Initialized from
    torch.manual_seed(init_seed) with PyTorch's defaults."""
    torch.manual_seed(int(init_seed))
    n_extra = n_answers(model.cfg.n_items, rp) - item_answers(model.cfg.n_items)
    return GRUPFC(model.cfg, model.cortex.E, TOKEN_DIM_SPACE, n_extra)


def init_checkpoint(c: SpaceTrainConfig, seed: int, init_run: str | Path | None = None) -> Path:
    """The checkpoint a new run starts from: <init_run>/checkpoints/<init.checkpoint>; init_run defaults to
    $HPC_PFC_RUNS/lab/<init.runs[seed]>."""
    if init_run is None:
        runs = c.init.get("runs", {})
        if str(seed) not in runs:
            raise KeyError(f"the config's init.runs has no run for seed {seed} ({sorted(runs)})")
        init_run = runs_root() / "lab" / runs[str(seed)]
    return Path(init_run).expanduser() / "checkpoints" / c.init.get("checkpoint", "final.pt")


def init_from_m3(path: Path, model, pfc: GRUPFC) -> dict:
    """Copy the trained parameters of a v3-M3 checkpoint into the model and the widened PFC (module docstring).
    Returns {"path", "step", "copied", "widened", "new"} (parameter names)."""
    ck = torch.load(path, weights_only=False)
    old = ck["params"]
    params = dict(trainable(model, pfc))
    unknown = sorted(set(old) - set(params))
    if unknown:
        raise KeyError(f"{path}: parameters {unknown} are not in the model")
    info = {"path": str(path), "step": int(ck["step"]), "copied": [], "widened": [], "new": sorted(set(params) - set(old))}
    n_new = pfc.token_dim - TOKEN_DIM
    with torch.no_grad():
        for name, value in old.items():
            p = params[name]
            if name == "pfc.gru.weight_ih" and p.shape[1] == value.shape[1] + n_new:
                p[:, :TOKEN_DIM] = value[:, :TOKEN_DIM]
                p[:, TOKEN_DIM:TOKEN_DIM + n_new] = 0.0        # the new rule bits: no effect until trained
                p[:, TOKEN_DIM + n_new:] = value[:, TOKEN_DIM:]
                info["widened"].append(name)
            elif p.shape == value.shape:
                p.copy_(value)
                info["copied"].append(name)
            else:
                raise ValueError(f"{path}: {name} is {tuple(value.shape)}, the model's is {tuple(p.shape)}")
    return info


# ---- batches --------------------------------------------------------------------------------------------------------

def draw_batch(model, c: SpaceTrainConfig, rng: np.random.Generator) -> RouteMixedBatch:
    """A fresh training batch of the trained rules (old and new), tokens of TOKEN_DIM_SPACE numbers."""
    tp = c.train
    combos = route_combos(tp.rules, tp.lengths, c.route, c.space)
    return sample_route_mixed(rng, combos, tp.batch, model.cfg.n_items, c.route, tp.region, tp.items,
                              model.cortex.E.detach().cpu().numpy(), tp.k_range, c.space, TOKEN_DIM_SPACE)


# ---- evaluation -----------------------------------------------------------------------------------------------------

_COUNTS = ("n", "correct", "lenient", "answered", "agree", "labelled", "n_item", "correct_item", "n_none",
           "correct_none", "n_far", "correct_far", "n_right_count", "n_plain", "correct_plain", "n_empty",
           "correct_empty")
_EPISODE_LISTS = ("ok", "lenient_ok", "k", "far", "has_item", "shortcut", "me_empty")


def run_eval(model, pfc, c: SpaceTrainConfig, conds: list[dict], n_of, rng: np.random.Generator, noise_seed: int,
             keep_episodes: bool = False) -> list[dict]:
    """PFC's own run on fresh episodes of each condition (tasks.route_train.eval_conditions).

    n_of(rule) -> the number of episodes per delay of that rule (a list as long as its delays, rule_delays).
    One row per (split, L, rule, delay): n, correct (strict), lenient, answered, acc, lenient_acc, cmd_agree, and
    the rule's own counts (module docstring; the old rules' are tasks.route_train.run_eval's).
    keep_episodes: also per episode "ok", and "lenient_ok" (replay), "k" (A3), "far" (B2), "has_item" (B0),
    "shortcut" (B3, B4), "me_empty" (B1, B3)."""
    rp, sp, ep = c.route, c.space, c.eval
    E_fixed = model.cortex.E.detach().cpu().numpy()
    groups = []
    for ci, cond in enumerate(conds):
        rule = cond["rule"]
        for di, (delay, n) in enumerate(zip(rule_delays(rule, rp, sp), n_of(rule))):
            left = int(n)
            while left > 0:
                B = min(left, ep.batch_max)
                if rule in SPACE_RULES:
                    b = make_space_batch(rule, cond["L"], delay, B, rng, model.cfg.n_items, rp, sp, cond["region"],
                                         cond["items"], E_fixed)
                else:
                    b = make_route_batch(rule, cond["L"], delay, B, rng, model.cfg.n_items, rp, cond["region"],
                                         cond["items"], E_fixed, cond["k_range"])
                groups.append((ci, di, delay, b))
                left -= b.B
    groups.sort(key=lambda g: g[3].T)          # pack groups of similar length together (less padding)
    packs, pack, size = [], [], 0
    for g in groups:
        if size + g[3].B > ep.batch_max and pack:
            packs.append(pack)
            pack, size = [], 0
        pack.append(g)
        size += g[3].B
    if pack:
        packs.append(pack)

    acc, delays = {}, {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(noise_seed))
        for pack in packs:
            mb = merge_routes([g[3] for g in pack], E_fixed, TOKEN_DIM_SPACE)
            ro = rollout(model, pfc, mb, labels=True, cp=c.controller)
            sc = score(ro, mb)
            m = loss_masks(ro, mb)["cmd"]
            agree = ((ro.cmd == ro.lab_cmd) & m).sum(axis=0)
            labelled = m.sum(axis=0)
            for (ci, di, delay, b), sl in zip(pack, mb.slices):
                row = acc.setdefault((ci, di), {**{k: 0 for k in _COUNTS}, **{k: [] for k in _EPISODE_LISTS}})
                delays[(ci, di)] = delay
                ok, len_ok = sc["episode_correct"][sl], sc["lenient_correct"][sl]
                row["n"] += b.B
                row["correct"] += int(ok.sum())
                row["lenient"] += int(len_ok.sum())
                row["answered"] += int((sc["answer_step"][sl] >= 0).sum())
                row["agree"] += int(agree[sl].sum())
                row["labelled"] += int(labelled[sl].sum())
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
                    row["n_right_count"] += int((sc["n_given"][sl] == b.n_ans).sum())
                    row["lenient_ok"] += len_ok.astype(int).tolist()
                if b.rule == "A3":
                    row["k"] += b.k.tolist()
                if b.rule in ("B3", "B4"):
                    plain = ~b.shortcut
                    row["n_plain"] += int(plain.sum())
                    row["correct_plain"] += int(ok[plain].sum())
                    row["shortcut"] += b.shortcut.astype(int).tolist()
                if b.rule in ME_RULES:
                    empty = b.me_slot < 0
                    row["n_empty"] += int(empty.sum())
                    row["correct_empty"] += int(ok[empty].sum())
                    row["me_empty"] += empty.astype(int).tolist()
                row["ok"] += ok.astype(int).tolist()
    extras = {"B0": ("n_item", "correct_item", "n_none", "correct_none"), "B2": ("n_far", "correct_far"),
              "B1": ("n_empty", "correct_empty"), "B3": ("n_plain", "correct_plain", "n_empty", "correct_empty"),
              "B4": ("n_plain", "correct_plain")}
    lists = {"lenient_ok": REPLAY_RULES, "k": ("A3",), "far": ("B2",), "has_item": ("B0",),
             "shortcut": ("B3", "B4"), "me_empty": ME_RULES}
    rows = []
    for (ci, di), r in sorted(acc.items()):
        cond = conds[ci]
        rule = cond["rule"]
        out = {"split": cond["split"], "L": cond["L"], "rule": rule, "region": cond["region"], "items": cond["items"],
               "delay": int(delays[(ci, di)]), "delay_index": di, "n": r["n"], "correct": r["correct"],
               "lenient": r["lenient"], "answered": r["answered"], "acc": r["correct"] / r["n"],
               "lenient_acc": r["lenient"] / r["n"],
               "cmd_agree": r["agree"] / r["labelled"] if r["labelled"] else None}
        out.update({k: r[k] for k in extras.get(rule, ())})
        if rule in REPLAY_RULES:
            out["n_right_count"] = r["n_right_count"]
        if keep_episodes:
            out["ok"] = r["ok"]
            out.update({k: r[k] for k, rules in lists.items() if rule in rules})
        rows.append(out)
    return rows


def _conds(c: SpaceTrainConfig, splits=None) -> list[dict]:
    """The evaluated (split, L, rule); B3 and B4 need two objects (every evaluated L has them)."""
    return eval_conditions(c.eval, c.route, c.train.rules, c.train.k_max, splits)


def periodic_eval(model, pfc, c: SpaceTrainConfig, seed: int, step: int) -> dict:
    t0 = time.perf_counter()
    n_of = lambda rule: spread(c.eval.n, rule_delays(rule, c.route, c.space))
    rows = run_eval(model, pfc, c, _conds(c, c.eval.periodic_splits), n_of, make_rng(seed, EVAL_KEY, step, 0, STREAM),
                    _noise_seed(seed, EVAL_KEY, step, 1, STREAM))
    return {"step": int(step), "rows": rows, "seconds": time.perf_counter() - t0}


def final_eval(model, pfc, c: SpaceTrainConfig, seed: int, final_n: int | None = None) -> dict:
    t0 = time.perf_counter()
    n = c.eval.final_n if final_n is None else int(final_n)
    n_of = lambda rule: [n] * len(rule_delays(rule, c.route, c.space))
    rows = run_eval(model, pfc, c, _conds(c), n_of, make_rng(seed, FINAL_KEY, 0, STREAM),
                    _noise_seed(seed, FINAL_KEY, 1, STREAM), keep_episodes=True)
    return {"rows": rows, "seconds": time.perf_counter() - t0}


EXTRA_LINES = (("lenient", "lenient", "n", REPLAY_RULES), ("item", "correct_item", "n_item", ("B0",)),
               ("empty", "correct_none", "n_none", ("B0",)), ("far", "correct_far", "n_far", ("B2",)),
               ("no shortcut", "correct_plain", "n_plain", ("B3", "B4")),
               ("me empty", "correct_empty", "n_empty", ("B1", "B3")))


def format_eval(ev: dict, c: SpaceTrainConfig) -> list[str]:
    """Accuracy table of one evaluation: a line per (split, rule), a column per L (strict episode accuracy); then
    the rule's own lines (EXTRA_LINES): the replay rules' lenient accuracy, B0 with an item / empty, B2 with an
    answer that is not X's route neighbour, B3 and B4 on the questions that are not a shortcut, B1 and B3 with "me"
    on an empty site."""
    rows, ep = ev["rows"], c.eval
    strict = pooled(rows)
    extra = [(name, pooled(rows, num, den), rules) for name, num, den, rules in EXTRA_LINES]
    cell = lambda v: f"{v:7.3f}" if v is not None else f"{'-':>7s}"
    lines = [f"{'':>26s}" + "".join(f"{'L' + str(L):>7s}" for L in ep.lengths)]
    for split in ep.splits:
        for rule in c.train.rules:
            vals = [strict.get((split, rule, L)) for L in ep.lengths]
            if all(v is None for v in vals):
                continue
            lines.append(f"{split + ' ' + rule:>26s}" + "".join(cell(v) for v in vals))
            for name, tab, which in extra:
                if rule in which:
                    lines.append(f"{split + ' ' + rule + ' ' + name:>26s}"
                                 + "".join(cell(tab.get((split, rule, L))) for L in ep.lengths))
    return lines


def final_report(fe: dict, c: SpaceTrainConfig, raw: dict, seed: int, res: dict) -> tuple[dict, list[str]]:
    """The "learned" verdict of a final evaluation (the config block "learned": lengths, criterion, splits; default:
    the training lengths, 0.98, the training split) and the lines of final_report.txt."""
    learned = raw.get("learned", {})
    lengths = learned.get("lengths", list(c.train.lengths))
    verdict = learned_verdict(fe["rows"], lengths, float(learned.get("criterion", 0.98)),
                              learned.get("splits", [c.eval.curriculum_split]))
    lines = [f"final evaluation of seed {seed} at step {res['step']} (stop: {res['stop']}); strict episode "
             f"accuracy per (split, rule) and L; {c.eval.final_n} episodes per (rule, L, delay, split)"]
    lines += format_eval(fe, c)
    low = "-" if verdict["min"] is None else f"{verdict['min']:.3f}"
    lines.append(f"learned (every (rule, L) of L {lengths} >= {verdict['criterion']} on "
                 f"{learned.get('splits', [c.eval.curriculum_split])}; B0 with an item / empty apart): "
                 f"{'YES' if verdict['pass'] else 'NO'}; lowest cell {low} of {verdict['n_cells']}")
    for split, rule, L, which, a in verdict["failed"][:40]:
        lines.append(f"  below the criterion: {split} {rule} L{L} ({which}) {a:.3f}")
    if len(verdict["failed"]) > 40:
        lines.append(f"  ... and {len(verdict['failed']) - 40} more cells (all in final_eval.json)")
    return verdict, lines


# ---- the training loop ----------------------------------------------------------------------------------------------

def train(model, pfc, c: SpaceTrainConfig, seed: int, run_dir: Path, resume: bool = False, log=print,
          hours: float | None = None) -> dict:
    """Train until the stop rule says so (tasks.curriculum.done), as tasks.route_train.train: checkpoints/latest.pt
    every run.checkpoint_every steps, a kept step<N>.pt every run.keep_every steps, final.pt at the end, history.json
    and evals.json. resume: continue from latest.pt. hours: pause at the first step boundary after this much time
    (latest.pt is written; the result then has "paused": True and no final.pt).
    Returns {"step", "stop", "curriculum", "paused"}."""
    tp, cp, ep, rp = c.train, c.curriculum, c.eval, c.run
    if tuple(sorted(cp.lengths(cp.last))) != tuple(sorted(tp.lengths)):
        raise ValueError(f"the curriculum's lengths {cp.lengths(cp.last)} are not the training lengths {tp.lengths}")
    t_start = time.time()
    run_dir = Path(run_dir)
    ck_dir = run_dir / "checkpoints"
    opt = make_optimizer(model, pfc, tp)
    rng = make_rng(seed, TRAIN_KEY, STREAM)
    cstate, history, evals, step = CurriculumState(), new_history(), [], 0
    if resume:
        ck = load_params(ck_dir / "latest.pt", model, pfc, opt)
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        cstate = CurriculumState.from_dict(ck["curriculum"])
        history, evals, step = ck["history"], ck["evals"], ck["step"]
        log(f"resumed from step {step}")

    def dump():
        (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
        (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))

    stop, paused = None, False
    while True:
        if rp.keep_every and step % rp.keep_every == 0 and not (ck_dir / f"step{step:06d}.pt").exists():
            save_checkpoint(ck_dir / f"step{step:06d}.pt", step, model, pfc, opt, rng, cstate)
        if step % ep.every == 0 and (not evals or evals[-1]["step"] != step):
            ev = periodic_eval(model, pfc, c, seed, step)
            acc = pooled(ev["rows"])
            train_acc = {(r, L): a for (s, r, L), a in acc.items() if s == ep.curriculum_split}
            chk = cur.check(cp, cstate, step, train_acc, tp.rules)
            ev["curriculum"] = chk
            evals.append(ev)
            log(f"eval step {step}: {ep.curriculum_split} split min {chk['min_acc']:.3f} over L {list(tp.lengths)}, "
                f"pass {cstate.streak if chk['pass'] else 0}/{cp.patience}"
                f"{', ' + chk['event'] if chk['event'] else ''} ({ev['seconds']:.1f} s)")
            for line in format_eval(ev, c):
                log("  " + line)
            if chk["event"] == "last_passed":
                log(f"stop rule: passed at step {step}; stop at step {step + cp.consolidate_steps}"
                    f"{' (if the evaluation then passes)' if cp.require_pass_at_stop else ''}")
            for fc in chk.get("fail_checks", []):
                log(f"fail check at step {step}: {fc['rule']} {ep.curriculum_split}-split mean over L {fc['lengths']} "
                    f"{fc['mean']:.3f} ({'below' if fc['failed'] else 'not below'} {fc['below']})")
        stop = cur.done(cp, cstate, step)
        if stop is not None:
            break
        if hours is not None and time.time() - t_start >= hours * 3600:
            paused = True
            break
        mb = draw_batch(model, c, rng)
        t0 = time.perf_counter()
        if tp.lr_warmup > 0:
            for group in opt.param_groups:
                group["lr"] = tp.lr * min(1.0, (step + 1) / tp.lr_warmup)
        p_force = tp.force_prob(step)       # drawn only while it is on: without it the random stream is unchanged
        force = rng.random(mb.B) < p_force if p_force > 0 else None
        r = train_step(model, pfc, opt, mb, tp, c.controller, force)
        rec = {**r, "step": step, "sec": time.perf_counter() - t0, "T": mb.T, "n_groups": len(mb.groups)}
        for k in HISTORY_KEYS:
            v = rec.get(k)
            history[k].append(float("nan") if v is None else v)
        step += 1
        if step % rp.log_every == 0:
            w = slice(-rp.log_every, None)
            m = {k: _nanmean(history[k][w]) for k in ("total", "answer", "cmd", "cue", "episode_acc", "cmd_agree",
                                                       "cue_agree", "answer_agree", "grad_norm", "sec")}
            log(f"step {step:6d}  total {m['total']:.4f}  answer {m['answer']:.4f}  cmd {m['cmd']:.4f}  "
                f"cue {m['cue']:.4f}  batch acc {m['episode_acc']:.3f}  agree cmd {m['cmd_agree']:.3f} "
                f"cue {m['cue_agree']:.3f} answer {m['answer_agree']:.3f}  |grad| {m['grad_norm']:.3g}  "
                f"{m['sec']:.2f} s/step")
        if step % rp.checkpoint_every == 0:
            save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals)
            dump()
    save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals,
                    None if paused else {"stop": stop})
    dump()
    if paused:
        log(f"paused at step {step}: {hours:g} h are up (resume from checkpoints/latest.pt)")
    else:
        save_checkpoint(ck_dir / "final.pt", step, model, pfc, opt, None, None, extra={"stop": stop})
        log(f"stopped at step {step}: {stop}")
    return {"step": step, "stop": stop, "curriculum": cstate.to_dict(), "paused": paused}


def config_summary(c: SpaceTrainConfig) -> str:
    tp, cp, ep = c.train, c.curriculum, c.eval
    return (f"rules {list(tp.rules)}, L {list(tp.lengths)}, batch {tp.batch}, lr {tp.lr} (warm-up {tp.lr_warmup} "
            f"steps), clip {tp.grad_clip}, lambda_aux {tp.lambda_aux}, hpc_grad {tp.hpc_grad}; stop: criterion "
            f"{cp.criterion} x {cp.patience} on '{ep.curriculum_split}', then {cp.consolidate_steps} steps, max "
            f"{cp.max_steps}; evaluation every {ep.every} steps, splits {list(ep.splits)}; exit 1: {c.exit1}; "
            f"shortcut questions: {c.space.shortcut_share or 'as drawn'}")
