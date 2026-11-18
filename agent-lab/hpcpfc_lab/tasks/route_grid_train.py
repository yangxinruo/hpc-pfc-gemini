"""Training a GRU PFC from scratch on the field grid (tasks.route_grid; docs/decisions.md 2026-11-18), v3-M3's way.

What is trained and how: as tasks.route_train (v3-M3) on the model of preset_config("v3.3"): the GRU PFC from
scratch, its token input of tasks.route_grid.token_dim(mode) numbers ([phase | rule code | k]), answers on the V + 3
item classes; PFC's own choices in the forward pass, the scripted controllers' DAgger labels (GridOracle), the answer
term through HPC open loop, the imitation terms through PFC alone (tasks.route_train.train_step); Adam with global
gradient-norm clipping. Exit 1 as the config's block "exit1" (the cells do not use r).

Which cells: the block "grid" names the split (tasks.route_grid.SPLITS: the held-out cells are never trained) and the
token mode (fields / onehot / random, with code_seed). Each episode of a training batch draws (cell, L, delay)
uniformly from the trained cells x train.lengths x route.delays; the k column draws k from [1, min(L, k_max)].

Stop rule: tasks.curriculum with one level, over the trained cells only (pass = every trained (cell, L) of the
training lengths at or above `criterion` on the split eval.curriculum_split, `patience` evaluations in a row; then
`consolidate_steps` more steps; `max_steps` at the latest). Then the annealing phase (block "anneal", agent's choice
after v3-M3 and v3-M4): `steps` more steps with the learning rate times `lr_scale`, in the same run (v3-M3 made it a
second run; v3-M4's handoff suggested folding it in). The final checkpoint is the end of the annealing.

Evaluation: PFC's own run on fresh episodes of every cell, trained and held out (held-out cells zero-shot). A split
fixes region, object set and the range of k (tasks.route_train's meaning: "train" = k <= k_max, "extrap" = the k
column only, k in (k_max, L]). A row is one (split, L, cell, delay): n, correct (strict), lenient, answered, acc,
lenient_acc, cmd_agree; replay cells n_right_count. The final evaluation also breaks every episode down by what was
executed (tasks.route_grid.trajectory): which cell's controller the trajectory follows exactly (`follow` per cell,
counted over the wrong episodes and over all), and the fields read off it (`start`, `direction`, `hops`, counted over
the wrong episodes), for the error breakdown of the held-out cells against their row and column.

Episodes are generated in chunks of conditions (eval.chunk): the final evaluation of v3-M4 drew every episode first
and needed 6 - 11 GB (OOM on the cluster); a chunk bounds the memory and does not change which episodes are drawn.

Running out of time (train(hours=...)): training pauses at a step boundary, writes checkpoints/latest.pt and returns;
a resume continues exactly (random streams in the checkpoint).

Random streams: tasks.route_train's keys with one more (STREAM = 5), so they differ from v3-M3's and v3-M4's.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.config import PRESETS, ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks import curriculum as cur
from hpcpfc_lab.tasks.curriculum import CurriculumParams, CurriculumState
from hpcpfc_lab.tasks.m2_train import load_params, save_checkpoint, spread
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_grid import (CELL_NAMES, GridParams, cell_of, field_use, follows, held_out,
                                         make_grid_batch, token_dim, trained_cells, trajectory)
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch, merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_rollout import loss_masks, rollout, score
from hpcpfc_lab.tasks.route_train import (EVAL_KEY, FINAL_KEY, HISTORY_KEYS, TRAIN_KEY, RouteEvalParams,
                                          RouteRunParams, RouteTrainParams, _nanmean, _noise_seed, _strip_docs,
                                          cond_chunks, learned_verdict, make_optimizer, new_history, pooled,
                                          train_step)
from hpcpfc_lab.tasks.seq import make_rng

STREAM = 5      # last key of this module's random streams


@dataclass(frozen=True)
class AnnealParams:
    """steps: steps after the stop rule with the learning rate times lr_scale (0: none)."""

    steps: int = 3000
    lr_scale: float = 0.1

    @classmethod
    def from_dict(cls, d: dict) -> AnnealParams:
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})


@dataclass(frozen=True)
class GridTrainConfig:
    model: ModelConfig
    route: RouteParams
    controller: ControllerParams
    grid: GridParams
    split: str
    train: RouteTrainParams
    curriculum: CurriculumParams
    anneal: AnnealParams
    eval: RouteEvalParams
    chunk: int | None
    run: RouteRunParams
    exit1: dict
    seeds: list
    raw: dict
    cells: tuple = field(default=())         # the trained cells (from split)


def load_grid_train_config(path_or_raw) -> GridTrainConfig:
    """From a JSON file or an already loaded dict (run_meta.json's config, when resuming). The block "grid" holds
    split, token and code_seed; "eval" may hold chunk (conditions drawn at a time; None: all at once)."""
    raw = load_json(path_or_raw) if isinstance(path_or_raw, (str, Path)) else path_or_raw
    preset = raw.get("preset", "v3.3")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    cfg = model_config_from_dict({**PRESETS[preset], **_strip_docs(raw.get("model", {}))}, "route_grid_train")
    g = _strip_docs(raw.get("grid", {}))
    split = g.pop("split", "main")
    ev = _strip_docs(raw.get("eval", {}))
    chunk = ev.pop("chunk", None)
    return GridTrainConfig(
        model=cfg, route=RouteParams.from_dict(raw.get("route", {})),
        controller=ControllerParams.from_dict(raw.get("controller", {})), grid=GridParams.from_dict(g), split=split,
        train=RouteTrainParams.from_dict(raw.get("train", {})),
        curriculum=CurriculumParams.from_dict(raw.get("curriculum", {})),
        anneal=AnnealParams.from_dict(raw.get("anneal", {})), eval=RouteEvalParams.from_dict(ev),
        chunk=None if chunk is None else int(chunk), run=RouteRunParams.from_dict(raw.get("run", {})),
        exit1=_strip_docs(raw.get("exit1", {})), seeds=[int(s) for s in raw.get("seeds", [0])], raw=raw,
        cells=trained_cells(split))


def make_grid_pfc(model, gp: GridParams, init_seed: int) -> GRUPFC:
    """A GRU PFC for the grid (token of token_dim(gp.token) numbers, answers = the V + 3 items), initialized from
    torch.manual_seed(init_seed) with PyTorch's defaults (a held-out cell's one-hot input column included)."""
    torch.manual_seed(int(init_seed))
    return GRUPFC(model.cfg, model.cortex.E, token_dim(gp.token), 0)


# ---- batches --------------------------------------------------------------------------------------------------------

def grid_combos(cells, lengths, rp: RouteParams) -> list[tuple]:
    return [(c, int(L), int(d)) for c in cells for L in lengths for d in rp.delays]


def draw_batch(model, c: GridTrainConfig, rng: np.random.Generator, cells=None) -> RouteMixedBatch:
    """A fresh training batch: each episode a (cell, L, delay) drawn uniformly from the trained cells (or `cells`) x
    train.lengths x route.delays, grouped by combination."""
    tp, rp = c.train, c.route
    combos = grid_combos(c.cells if cells is None else cells, tp.lengths, rp)
    counts = np.bincount(rng.integers(len(combos), size=int(tp.batch)), minlength=len(combos))
    E = model.cortex.E.detach().cpu().numpy()
    groups = [make_grid_batch(cell, L, d, int(n), rng, model.cfg.n_items, rp, c.grid, tp.region, tp.items, E,
                              tp.k_range) for (cell, L, d), n in zip(combos, counts) if n > 0]
    return merge_routes(groups, E)


# ---- evaluation -----------------------------------------------------------------------------------------------------

def eval_conditions(ep: RouteEvalParams, rp: RouteParams, k_max: int | None, splits=None) -> list[dict]:
    """Every evaluated (split, L, cell): all 12 cells; a split with k "extrap" only for the k column with L > k_max."""
    out = []
    for split, spec in ep.splits.items():
        if splits is not None and split not in splits:
            continue
        lo, hi = rp.item_sets[spec["items"]]
        for L in ep.lengths:
            if hi - lo < L:
                continue
            for cell in CELL_NAMES:
                if spec["k"] == "extrap":
                    if cell_of(cell).dist != "k" or k_max is None or L <= k_max:
                        continue
                    k_range = (k_max + 1, L)
                elif spec["k"] == "train":
                    k_range = None if k_max is None else (1, k_max)
                else:
                    raise ValueError(f"unknown k setting {spec['k']!r} in split {split!r}")
                out.append({"split": split, "L": int(L), "rule": cell, "region": spec["region"],
                            "items": spec["items"], "k_range": k_range})
    return out


_COUNTS = ("n", "correct", "lenient", "answered", "agree", "labelled", "n_right_count")


def _pack(groups: list[tuple], batch_max: int) -> list[list[tuple]]:
    groups = sorted(groups, key=lambda g: g[2].T)
    packs, pack, size = [], [], 0
    for g in groups:
        if size + g[2].B > batch_max and pack:
            packs.append(pack)
            pack, size = [], 0
        pack.append(g)
        size += g[2].B
    if pack:
        packs.append(pack)
    return packs


def run_eval(model, pfc, c: GridTrainConfig, conds: list[dict], counts: list[int], rng: np.random.Generator,
             noise_seed: int, keep_episodes: bool = False, breakdown: bool = False) -> list[dict]:
    """PFC's own run on fresh episodes of each condition, counts[i] per (condition, delay index i), drawn and run
    c.chunk conditions at a time (module docstring). One row per (split, L, cell, delay). keep_episodes: per episode
    "ok" (strict), "lenient_ok" (replay), "k" (k column), "x" (X rows). breakdown: the trajectory counts of the module
    docstring ("follow_wrong", "follow_all": {cell: count}; "start_wrong", "direction_wrong", "hops_wrong":
    {value: count})."""
    rp, ep = c.route, c.eval
    E_fixed = model.cortex.E.detach().cpu().numpy()
    acc = {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(noise_seed))
        for lo, part in cond_chunks(conds, c.chunk):
            groups = []
            for ci, cond in enumerate(part):
                for di, n in enumerate(counts):
                    left = int(n)
                    while left > 0:
                        b = make_grid_batch(cond["rule"], cond["L"], rp.delays[di], min(left, ep.batch_max), rng,
                                            model.cfg.n_items, rp, c.grid, cond["region"], cond["items"], E_fixed,
                                            cond["k_range"])
                        groups.append((lo + ci, di, b))
                        left -= b.B
            for pack in _pack(groups, ep.batch_max):
                mb = merge_routes([g[2] for g in pack], E_fixed)
                ro = rollout(model, pfc, mb, labels=True, cp=c.controller)
                sc = score(ro, mb)
                m = loss_masks(ro, mb)["cmd"]
                agree = ((ro.cmd == ro.lab_cmd) & m).sum(axis=0)
                labelled = m.sum(axis=0)
                for (ci, di, b), sl in zip(pack, mb.slices):
                    row = acc.setdefault((ci, di), {**{k: 0 for k in _COUNTS}, "ok": [], "lenient_ok": [], "k": [],
                                                    "x": [], "follow_wrong": Counter(), "follow_all": Counter(),
                                                    "start_wrong": Counter(), "direction_wrong": Counter(),
                                                    "hops_wrong": Counter()})
                    ok, len_ok = sc["episode_correct"][sl], sc["lenient_correct"][sl]
                    row["n"] += b.B
                    row["correct"] += int(ok.sum())
                    row["lenient"] += int(len_ok.sum())
                    row["answered"] += int((sc["answer_step"][sl] >= 0).sum())
                    row["agree"] += int(agree[sl].sum())
                    row["labelled"] += int(labelled[sl].sum())
                    if b.replay:
                        row["n_right_count"] += int((sc["n_given"][sl] == b.n_ans).sum())
                        row["lenient_ok"] += len_ok.astype(int).tolist()
                    if b.cell.dist == "k":
                        row["k"] += b.k.tolist()
                    if b.cell.shown:
                        row["x"] += b.x_slot.tolist()
                    row["ok"] += ok.astype(int).tolist()
                    if breakdown:
                        tr = trajectory(b, ro.cmd[:b.T, sl], ro.cue[:b.T, sl])
                        wrong = ~ok
                        fol = follows(b, tr)
                        for name, hit in fol.items():
                            row["follow_all"][name] += int(hit.sum())
                            row["follow_wrong"][name] += int(hit[wrong].sum())
                        any_cell = np.any(np.stack(list(fol.values())), axis=0)
                        row["follow_all"]["none"] += int((~any_cell).sum())
                        row["follow_wrong"]["none"] += int((wrong & ~any_cell).sum())
                        for key, vals in field_use(b, tr).items():
                            row[f"{key}_wrong"].update(v for v, w in zip(vals, wrong) if w)
    rows = []
    for (ci, di), r in sorted(acc.items()):
        cond = conds[ci]
        cell = cond["rule"]
        out = {"split": cond["split"], "L": cond["L"], "rule": cell, "region": cond["region"], "items": cond["items"],
               "delay": int(rp.delays[di]), "delay_index": di, "n": r["n"], "correct": r["correct"],
               "lenient": r["lenient"], "answered": r["answered"], "acc": r["correct"] / r["n"],
               "lenient_acc": r["lenient"] / r["n"], "cmd_agree": r["agree"] / r["labelled"] if r["labelled"] else None,
               "held_out": cell in held_out(c.split)}
        if cell_of(cell).replay:
            out["n_right_count"] = r["n_right_count"]
        if keep_episodes:
            out["ok"] = r["ok"]
            for k, want in (("lenient_ok", cell_of(cell).replay), ("k", cell_of(cell).dist == "k"),
                            ("x", cell_of(cell).shown)):
                if want:
                    out[k] = r[k]
        if breakdown:
            for k in ("follow_wrong", "follow_all", "start_wrong", "direction_wrong", "hops_wrong"):
                out[k] = {name: int(v) for name, v in r[k].items() if v}
        rows.append(out)
    return rows


def periodic_eval(model, pfc, c: GridTrainConfig, seed: int, step: int) -> dict:
    t0 = time.perf_counter()
    conds = eval_conditions(c.eval, c.route, c.train.k_max, c.eval.periodic_splits)
    rows = run_eval(model, pfc, c, conds, spread(c.eval.n, c.route.delays),
                    make_rng(seed, EVAL_KEY, step, 0, STREAM), _noise_seed(seed, EVAL_KEY, step, 1, STREAM))
    return {"step": int(step), "rows": rows, "seconds": time.perf_counter() - t0}


def final_eval(model, pfc, c: GridTrainConfig, seed: int, final_n: int | None = None) -> dict:
    t0 = time.perf_counter()
    n = c.eval.final_n if final_n is None else int(final_n)
    rows = run_eval(model, pfc, c, eval_conditions(c.eval, c.route, c.train.k_max), [n] * len(c.route.delays),
                    make_rng(seed, FINAL_KEY, 0, STREAM), _noise_seed(seed, FINAL_KEY, 1, STREAM), keep_episodes=True,
                    breakdown=True)
    return {"rows": rows, "seconds": time.perf_counter() - t0}


def format_eval(ev: dict, c: GridTrainConfig) -> list[str]:
    """Accuracy table: a line per (split, cell) (held-out cells marked *), a column per L (strict accuracy pooled over
    the delays); replay cells also the lenient line."""
    rows, ep = ev["rows"], c.eval
    strict, lenient = pooled(rows), pooled(rows, "lenient")
    held = set(held_out(c.split))
    cell_fmt = lambda v: f"{v:7.3f}" if v is not None else f"{'-':>7s}"
    lines = [f"{'':>24s}" + "".join(f"{'L' + str(L):>7s}" for L in ep.lengths)]
    for split in ep.splits:
        for cell in CELL_NAMES:
            vals = [strict.get((split, cell, L)) for L in ep.lengths]
            if all(v is None for v in vals):
                continue
            name = f"{split} {cell}{'*' if cell in held else ''}"
            lines.append(f"{name:>24s}" + "".join(cell_fmt(v) for v in vals))
            if cell_of(cell).replay:
                lines.append(f"{name + ' lenient':>24s}"
                             + "".join(cell_fmt(lenient.get((split, cell, L))) for L in ep.lengths))
    return lines


def final_report(fe: dict, c: GridTrainConfig, raw: dict, seed: int, res: dict) -> tuple[dict, list[str]]:
    """The "learned" verdict over the trained cells (config block "learned": lengths, criterion, splits; default: the
    training lengths, 0.98, the curriculum split), the zero-shot accuracy of the held-out cells and the lines of
    final_report.txt."""
    learned = raw.get("learned", {})
    lengths = learned.get("lengths", list(c.train.lengths))
    splits = learned.get("splits", [c.eval.curriculum_split])
    trained_rows = [r for r in fe["rows"] if not r["held_out"]]
    verdict = learned_verdict(trained_rows, lengths, float(learned.get("criterion", 0.98)), splits)
    zero = {}
    for cell in held_out(c.split):
        rs = [r for r in fe["rows"] if r["rule"] == cell and r["L"] in lengths and r["split"] in splits]
        zero[cell] = sum(r["correct"] for r in rs) / max(sum(r["n"] for r in rs), 1)
    lines = [f"final evaluation of seed {seed} at step {res['step']} (stop: {res['stop']}); split {c.split} (held out: "
             f"{list(held_out(c.split))}, marked *), token {c.grid.token}; strict episode accuracy per (split, cell) "
             f"and L; {c.eval.final_n} episodes per (cell, L, delay, split)"]
    lines += format_eval(fe, c)
    low = "-" if verdict["min"] is None else f"{verdict['min']:.3f}"
    lines.append(f"learned (every trained (cell, L) of L {lengths} >= {verdict['criterion']} on {splits}): "
                 f"{'YES' if verdict['pass'] else 'NO'}; lowest cell {low} of {verdict['n_cells']}")
    for split, cell, L, _, a in verdict["failed"][:40]:
        lines.append(f"  below the criterion: {split} {cell} L{L} {a:.3f}")
    for cell, a in zero.items():
        lines.append(f"zero-shot {cell} (L {lengths}, {splits}): {a:.3f}")
        rs = [r for r in fe["rows"] if r["rule"] == cell and r["L"] in lengths and r["split"] in splits]
        tot = Counter()
        for r in rs:
            tot.update(r.get("follow_wrong", {}))
        n_wrong = sum(r["n"] - r["correct"] for r in rs)
        if n_wrong:
            lines.append(f"  its {n_wrong} wrong episodes follow: "
                         + ", ".join(f"{k} {v}" for k, v in tot.most_common(8)))
    return {**verdict, "zero_shot": zero}, lines


# ---- the training loop ----------------------------------------------------------------------------------------------

def train(model, pfc, c: GridTrainConfig, seed: int, run_dir: Path, resume: bool = False, log=print,
          hours: float | None = None) -> dict:
    """Train until the stop rule says so, then c.anneal.steps more steps at lr x c.anneal.lr_scale (module
    docstring). Writes checkpoints/latest.pt every run.checkpoint_every steps, a kept step<N>.pt every
    run.keep_every steps, final.pt at the end, history.json and evals.json. resume: continue from latest.pt. hours:
    pause at the first step boundary after this much time (the result then has "paused": True and no final.pt).
    Returns {"step", "stop", "anneal_from", "curriculum", "paused"}."""
    tp, cp, ep, rp, ap = c.train, c.curriculum, c.eval, c.run, c.anneal
    if tuple(sorted(cp.lengths(cp.last))) != tuple(sorted(tp.lengths)):
        raise ValueError(f"the curriculum's lengths {cp.lengths(cp.last)} are not the training lengths {tp.lengths}")
    t_start = time.time()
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
        log(f"resumed from step {step}" + ("" if anneal_from is None else f" (annealing since step {anneal_from})"))

    def dump():
        (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
        (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))

    def state_extra(final: bool = False) -> dict:
        out = {"stop_rule": stop_rule, "anneal_from": anneal_from}
        if final:
            out["stop"] = stop
        return out

    stop, paused = None, False
    while True:
        if rp.keep_every and step % rp.keep_every == 0 and not (ck_dir / f"step{step:06d}.pt").exists():
            save_checkpoint(ck_dir / f"step{step:06d}.pt", step, model, pfc, opt, rng, cstate, extra=state_extra())
        if step % ep.every == 0 and (not evals or evals[-1]["step"] != step):
            ev = periodic_eval(model, pfc, c, seed, step)
            acc = pooled(ev["rows"])
            train_acc = {(r, L): a for (s, r, L), a in acc.items() if s == ep.curriculum_split}
            chk = cur.check(cp, cstate, step, train_acc, c.cells)
            ev["curriculum"] = chk
            evals.append(ev)
            log(f"eval step {step}: {ep.curriculum_split} split min {chk['min_acc']:.3f} over the trained cells, L "
                f"{list(tp.lengths)}, pass {cstate.streak if chk['pass'] else 0}/{cp.patience}"
                f"{', ' + chk['event'] if chk['event'] else ''} ({ev['seconds']:.1f} s)")
            for line in format_eval(ev, c):
                log("  " + line)
            if chk["event"] == "last_passed":
                log(f"stop rule: passed at step {step}; stop at step {step + cp.consolidate_steps}"
                    f"{' (if the evaluation then passes)' if cp.require_pass_at_stop else ''}")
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
        r = train_step(model, pfc, opt, mb, tp, c.controller)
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
            save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals, state_extra())
            dump()
    save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals,
                    state_extra(final=not paused))
    dump()
    if paused:
        log(f"paused at step {step}: {hours:g} h are up (resume from checkpoints/latest.pt)")
    else:
        save_checkpoint(ck_dir / "final.pt", step, model, pfc, opt, None, None, extra=state_extra(final=True))
        log(f"stopped at step {step}: {stop}")
    return {"step": step, "stop": stop, "anneal_from": anneal_from, "curriculum": cstate.to_dict(), "paused": paused}


def config_summary(c: GridTrainConfig) -> str:
    tp, cp, ep = c.train, c.curriculum, c.eval
    return (f"split {c.split} (trained {list(c.cells)}; held out {list(held_out(c.split))}), token {c.grid.token} "
            f"(code_seed {c.grid.code_seed}); L {list(tp.lengths)}, delays {list(c.route.delays)}, k_max {tp.k_max}, "
            f"batch {tp.batch}, lr {tp.lr} (warm-up {tp.lr_warmup}), clip {tp.grad_clip}, lambda_aux {tp.lambda_aux}, "
            f"hpc_grad {tp.hpc_grad}, rejoin {c.controller.rejoin}; stop: criterion {cp.criterion} x {cp.patience} on "
            f"'{ep.curriculum_split}', then {cp.consolidate_steps} steps, max {cp.max_steps}; anneal {c.anneal.steps} "
            f"steps at lr x {c.anneal.lr_scale}; evaluation every {ep.every} steps ({ep.periodic_splits or 'all'} "
            f"splits), final splits {list(ep.splits)}, chunk {c.chunk}; sigma {c.model.noise_sigma}, lambda_z "
            f"{c.model.activity_cost}, N_a {c.model.n_a}; exit 1: {c.exit1}")
