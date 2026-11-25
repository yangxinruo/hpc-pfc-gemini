"""M3 training: stage B (rooms, B0-B4) on top of stage A, from a trained stage-A PFC (docs/PLAN.md M3; user
2026-11-06: start from seed 2's M2e-cue checkpoint, BLANK on, D_walk = 0 in training, K = 24 for testing only, B3 on
A4's two answer classes).

Start. The HPC (scaffold, E) is the source run's (init.model_seed); the PFC is the source run's trained PFC, extended
(load_extended): the GRU gets input columns for the new token entries (room rules, B2's direction; tasks.mixed
TOKEN_DIM_AB) and the answer head W_y rows for the new classes (directions, dx, dy; tasks.room), both freshly
initialized from the run's own seed; every other weight is copied. Stage-A episodes leave the new token entries at
zero, so the extended PFC runs them as the source did (apart from BLANK, a change of the HPC). A fresh Adam with the
learning-rate warmup (M2e). The run's seed sets everything else: the new weights, the batches, PFC's noise.

Training. Every step: tp.batch episodes of the stage-A rules other than A4 and tp.rl_batch A4 episodes (as M2e-cue,
A4 by REINFORCE with the cue label), then rt.batch room episodes, each with (rule, n, K, D_walk) uniform over
RoomTrainParams.combos(); one mixed batch (tasks.mixed.merge), object embeddings resampled per episode. The rooms are
fully supervised (answer cross-entropy, B1 on both heads, + lambda_aux times the oracle's command and cue labels,
DAgger; tasks.rollout).

Evaluation. Every eval.every steps: stage A on eval.periodic_splits (tasks.m2_train.run_eval) and the rooms on
rooms_eval.periodic_splits, n episodes per condition spread over the delays / walks. Final: every split, final_n per
(condition, delay). Room splits fix the region and the object set; a split whose object set is smaller than K skips
that K (the 20 test objects: object generalization only at K <= 16). K beyond training (24) is in the evaluated K.
Room rows also record how often PFC's MEC left the room in the query and what PFC did (moves, jumps).

Stop (agent's choice, as M2c-M2e): every stage-A (rule, L) of the curriculum's level and every room (rule, n, K) of
training on the training split >= criterion at `patience` evaluations in a row, then consolidate_steps more steps,
stopping only after an evaluation that passes; max_steps at the latest. fail_check conditions name a rule (A or B)
and average its training-split accuracy over its conditions.

Random streams: training batches make_rng(seed, TRAIN_KEY); stage-A evaluations as M2 (EVAL_KEY, FINAL_KEY), rooms
ROOM_EVAL_KEY, ROOM_FINAL_KEY. A run resumed from latest.pt repeats the uninterrupted run (same CPU type).
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.config import ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.exit1_decode import h_features
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.paths import runs_root
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.curriculum import CurriculumParams, CurriculumState
from hpcpfc_lab.tasks.m2_train import (HISTORY_KEYS, EvalParams, RunParams, _noise_seed, _strip_docs, by_condition,
                                       eval_conditions, format_eval, load_params, new_history, run_eval,
                                       save_checkpoint, spread)
from hpcpfc_lab.tasks.mixed import (TOKEN_DIM, TOKEN_DIM_AB, MixedBatch, a4_strategies, episode_embeddings, mark_rl,
                                    merge, resample_items, sample_groups, sample_room_groups)
from hpcpfc_lab.tasks.reinforce import Baseline
from hpcpfc_lab.tasks.room import ROOM_RULES, RoomBatch, RoomParams, make_room_batch
from hpcpfc_lab.tasks.room import n_answers as room_n_answers
from hpcpfc_lab.tasks.rollout import rollout, score
from hpcpfc_lab.tasks.seq import BINARY, SeqParams, make_rng
from hpcpfc_lab.tasks.train import TrainParams, make_optimizer, train_step, trainable

TRAIN_KEY = 40
EVAL_KEY = 41
FINAL_KEY = 42
ROOM_EVAL_KEY = 43
ROOM_FINAL_KEY = 44


@dataclass(frozen=True)
class RoomTrainParams:
    """The room episodes of a training batch: `batch` episodes, (rule, n, K, D_walk) uniform over combos()."""

    rules: tuple = ROOM_RULES
    sides: tuple = (5, 7, 9)
    n_objects: tuple = (2, 4, 8, 16)
    walks: tuple = (0, 5, 20)
    batch: int = 64
    region: str = "train"
    items: str = "all"

    @classmethod
    def from_dict(cls, d: dict) -> RoomTrainParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("rules", "sides", "n_objects", "walks"):
            if k in kw:
                kw[k] = tuple(kw[k])
        return cls(**kw)

    def combos(self) -> list[tuple]:
        return [(r, int(n), int(K), int(D)) for r in self.rules for n in self.sides for K in self.n_objects
                for D in self.walks if K <= n * n]

    def conditions(self) -> list[tuple]:
        """The (rule, n, K) the stop rule needs on the training split."""
        return sorted({c[:3] for c in self.combos()})


@dataclass(frozen=True)
class RoomEvalParams:
    """Room evaluation: K values evaluated, splits (region, items, embeddings "episode" / "fixed"), the splits of
    the periodic evaluation, episodes per (rule, n, K, split) at a periodic evaluation (spread over the walks) and per
    (rule, n, K, D_walk, split) at the final one."""

    n_objects: tuple = (2, 4, 8, 16, 24)
    splits: dict = field(default_factory=lambda: {
        "train": {"region": "train", "items": "all", "embeddings": "episode"},
        "test_region": {"region": "test", "items": "all", "embeddings": "episode"},
        "test_items": {"region": "train", "items": "test", "embeddings": "fixed"},
        "test_both": {"region": "test", "items": "test", "embeddings": "fixed"},
    })
    periodic_splits: tuple = ("train",)
    n: int = 32
    final_n: int = 200

    @classmethod
    def from_dict(cls, d: dict) -> RoomEvalParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "n_objects" in kw:
            kw["n_objects"] = tuple(int(K) for K in kw["n_objects"])
        if "splits" in kw:
            kw["splits"] = {k: dict(v) for k, v in kw["splits"].items() if not k.startswith("_")}
        if "periodic_splits" in kw:
            kw["periodic_splits"] = tuple(kw["periodic_splits"])
        return cls(**kw)


@dataclass
class M3Config:
    model: ModelConfig
    seq: SeqParams
    rooms: RoomParams
    train: TrainParams
    rooms_train: RoomTrainParams
    curriculum: CurriculumParams
    eval: EvalParams
    rooms_eval: RoomEvalParams
    run: RunParams
    seeds: list
    raw: dict
    periodic_splits: tuple = ("train",)     # stage-A splits of the periodic evaluation
    exit1: dict = field(default_factory=dict)   # pretrained exit 1 (load_pretrained_exit1, freeze_exit1)


def load_m3_train_config(path_or_raw) -> M3Config:
    raw = load_json(path_or_raw) if isinstance(path_or_raw, (str, Path)) else path_or_raw
    ev = raw.get("eval", {})
    return M3Config(model=model_config_from_dict(raw["model"], "m3_train"), seq=SeqParams.from_dict(raw.get("seq", {})),
                    rooms=RoomParams.from_dict(raw.get("rooms", {})), train=TrainParams.from_dict(raw.get("train", {})),
                    rooms_train=RoomTrainParams.from_dict(raw.get("rooms_train", {})),
                    curriculum=CurriculumParams.from_dict(raw.get("curriculum", {})),
                    eval=EvalParams.from_dict({k: v for k, v in ev.items() if k != "periodic_splits"}),
                    rooms_eval=RoomEvalParams.from_dict(raw.get("rooms_eval", {})),
                    run=RunParams.from_dict(raw.get("run", {})), seeds=[int(s) for s in raw["seeds"]], raw=raw,
                    periodic_splits=tuple(ev.get("periodic_splits", ("train",))),
                    exit1=_strip_docs(raw.get("exit1", {})))


def n_answers_ab(cfg: ModelConfig, rp: RoomParams) -> int:
    return room_n_answers(cfg.n_items, rp.disp_max)


def make_pfc_ab(model, rp: RoomParams, init_seed: int) -> GRUPFC:
    """A GRU PFC with the stage-B token and answer classes, initialized from torch.manual_seed(init_seed)."""
    torch.manual_seed(int(init_seed))
    return GRUPFC(model.cfg, model.cortex.E, TOKEN_DIM_AB, n_answers_ab(model.cfg, rp) - model.cfg.n_vocab)


# --- the start: a stage-A checkpoint, extended ------------------------------------------------------------------

def init_source_m3(raw: dict, override: str | Path | None = None) -> dict:
    """The stage-A run the new run starts from (config block "init": model_seed, run, checkpoint), checked against
    this config: the same seq block and the same model block apart from blank_tau. override: the source run's
    directory (e.g. a copy on the cluster) instead of $HPC_PFC_RUNS / init.run."""
    init = raw["init"]
    src = Path(override) if override is not None else runs_root() / init["run"]
    src_meta = json.loads((src / "run_meta.json").read_text())
    if int(src_meta["seed"]) != int(init["model_seed"]):
        raise ValueError(f"source run {src} has seed {src_meta['seed']}, not model_seed {init['model_seed']}")
    model_src = {k: v for k, v in _strip_docs(src_meta["config"]["model"]).items() if k != "blank_tau"}
    model_new = {k: v for k, v in _strip_docs(raw["model"]).items() if k != "blank_tau"}
    if model_src != model_new:
        raise ValueError(f"source run {src} differs from this config in the model block (beyond blank_tau)")
    if _strip_docs(src_meta["config"]["seq"]) != _strip_docs(raw["seq"]):
        raise ValueError(f"source run {src} differs from this config in block 'seq'")
    path = src / "checkpoints" / init.get("checkpoint", "final.pt")
    ck = torch.load(path, weights_only=False)
    return {"checkpoint": str(path), "source_run": src.name, "source_step": int(ck["step"]),
            "source_stop": ck.get("stop"), "source_commit": src_meta["commit"], "model_seed": int(init["model_seed"])}


def load_extended(path: Path, model, pfc, old_token_dim: int = TOKEN_DIM, old_n_binary: int = len(BINARY)) -> dict:
    """Copy a stage-A checkpoint's parameters into a PFC extended to stage B (make_pfc_ab), in place. The GRU's input
    weights keep their fresh columns for the new token entries (inserted after the old token's); W_y keeps its fresh
    rows for the new answer classes (after the old ones). Every other parameter must match in shape. Returns the
    checkpoint."""
    ck = torch.load(path, weights_only=False)
    params = dict(trainable(model, pfc))
    if set(params) != set(ck["params"]):
        raise KeyError(f"checkpoint parameters {sorted(ck['params'])} differ from the model's {sorted(params)}")
    new_tok = pfc.token_dim - old_token_dim
    with torch.no_grad():
        for name, v in ck["params"].items():
            p = params[name]
            if p.shape == v.shape:
                p.copy_(v)
            elif name == "pfc.gru.weight_ih" and p.shape[1] == v.shape[1] + new_tok:
                p[:, :old_token_dim] = v[:, :old_token_dim]
                p[:, old_token_dim + new_tok:] = v[:, old_token_dim:]
            elif name in ("pfc.W_y.weight", "pfc.W_y.bias") and v.shape[0] == old_n_binary:
                p[:old_n_binary] = v
            else:
                raise ValueError(f"cannot extend {name} from {tuple(v.shape)} to {tuple(p.shape)}")
    return ck


def load_pretrained_exit1(model, c: M3Config, path: str | Path | None = None) -> dict | None:
    """Config block "exit1" with "pretrained" (an exit1.pt of scripts/v11_exit1_pretrain.py, relative to
    $HPC_PFC_RUNS; `path` overrides it, e.g. a copy on the cluster): copy its weight into exit 1's P_r. With
    "match_rms" (default true) the weight is rescaled so that the RMS of r over all torus positions equals the current
    exit 1's (the source checkpoint's), which keeps the scale of PFC's input. Returns what was done; None without a
    pretrained exit 1."""
    if path is None and not c.exit1.get("pretrained"):
        return None
    path = Path(path) if path is not None else runs_root() / c.exit1["pretrained"]
    ck = torch.load(path, weights_only=False)
    seed = c.raw.get("init", {}).get("model_seed")
    if seed is not None and int(ck["model_seed"]) != int(seed):
        raise ValueError(f"{path} was pretrained on model seed {ck['model_seed']}, this run's HPC is seed {seed}")
    W = ck["weight"].to(model.exit1.weight.dtype)
    if W.shape != model.exit1.weight.shape:
        raise ValueError(f"{path}: weight {tuple(W.shape)}, exit 1 is {tuple(model.exit1.weight.shape)}")
    h = torch.as_tensor(h_features(model), dtype=W.dtype)
    with torch.no_grad():
        rms_before = float(model.exit1(h).pow(2).mean().sqrt())
        rms_new = float((h @ W.T).pow(2).mean().sqrt())
        scale = rms_before / rms_new if c.exit1.get("match_rms", True) else 1.0
        model.exit1.weight.copy_(W * scale)
    return {"path": str(path), "scale": scale, "rms_r_before": rms_before, "rms_r_pretrained": rms_new,
            "probe": ck.get("probe")}


def freeze_exit1(model, c: M3Config) -> bool:
    """Config block "exit1" with "freeze": exit 1's P_r gets no gradient (user 2026-11-07). It stays in trainable(),
    so checkpoints keep it; Adam and gradient clipping skip a parameter without a gradient."""
    frozen = bool(c.exit1.get("freeze", False))
    model.exit1.weight.requires_grad_(not frozen)
    return frozen


# --- batches -----------------------------------------------------------------------------------------------------

def draw_batch_ab(model, sp: SeqParams, rp: RoomParams, tp: TrainParams, rt: RoomTrainParams,
                  rng: np.random.Generator) -> MixedBatch:
    """One training batch: the stage-A part as tasks.train.draw_batch (A4 as rl_batch on top), then the rooms, merged;
    REINFORCE rows marked; object embeddings resampled per episode (tp.resample_items) after the episodes."""
    n_items, side = model.cfg.n_items, model.mec.grid.side
    k_range = None if tp.k_max is None else (1, tp.k_max)
    combos, parts = tp.combos(), None
    if tp.rl_rules and tp.rl_batch > 0:
        parts = [([c for c in combos if c[0] in tp.rl_rules], tp.rl_batch)]
        combos = [c for c in combos if c[0] not in tp.rl_rules]
    groups = sample_groups(rng, combos, tp.batch, n_items, side, sp, tp.region, tp.items, k_range, parts)
    groups += sample_room_groups(rng, rt.combos(), rt.batch, n_items, side, rp, rt.region, rt.items)
    mb = merge(groups, a4_strategies(groups), sp.k_scale, TOKEN_DIM_AB, n_answers_ab(model.cfg, rp))
    if tp.rl_rules:
        mark_rl(mb, tp.rl_rules)
    if tp.resample_items:
        resample_items(mb, model.cortex.E.detach().cpu().numpy(), rng)
    return mb


# --- room evaluation ---------------------------------------------------------------------------------------------

def room_eval_conditions(rep: RoomEvalParams, rp: RoomParams, rules, splits=None) -> list[dict]:
    """Every evaluated (split, rule, n, K) with its region, object set and embeddings."""
    out = []
    for split, spec in rep.splits.items():
        if splits is not None and split not in splits:
            continue
        lo, hi = rp.item_sets[spec["items"]]
        emb = spec.get("embeddings", "fixed")
        if emb not in ("fixed", "episode"):
            raise ValueError(f"unknown embeddings setting {emb!r} in room split {split!r}")
        for n in rp.sides:
            for K in rep.n_objects:
                if K > n * n or hi - lo < K:
                    continue
                for rule in rules:
                    out.append({"split": split, "rule": rule, "n": int(n), "K": int(K), "region": spec["region"],
                                "items": spec["items"], "embeddings": emb})
    return out


def episode_features(b: RoomBatch) -> dict:
    """Per-episode quantities of a room batch for later analysis (final evaluation): B1 the displacement X - me,
    B2 (d, k), B3 the gap |d_X - d_Y| of the Manhattan distances from me, B4 the gap ||dx| - |dy|| of X - Y."""
    me = b.me
    if b.rule == "B1":
        d = b.local(b.x_cell) - me
        return {"dx": d[:, 0].tolist(), "dy": d[:, 1].tolist()}
    if b.rule == "B2":
        return {"d": b.d.tolist(), "k": b.k.tolist()}
    if b.rule == "B3":
        dx = np.abs(b.local(b.x_cell) - me).sum(axis=1)
        dy = np.abs(b.local(b.y_cell) - me).sum(axis=1)
        return {"gap": np.abs(dx - dy).tolist()}
    if b.rule == "B4":
        d = np.abs(b.local(b.x_cell) - b.local(b.y_cell))
        return {"gap": np.abs(d[:, 0] - d[:, 1]).tolist()}
    return {}


def run_room_eval(model, pfc, rp: RoomParams, conds: list[dict], counts: dict, rng: np.random.Generator,
                  noise_seed: int, batch_max: int, keep_episodes: bool = False, k_scale: float = 24) -> list[dict]:
    """PFC's own run on fresh room episodes of each condition, counts[D_walk] episodes per (condition, D_walk).

    One row per (split, rule, n, K, D): n, correct, acc, cmd_agree (labelled query steps whose executed command is the
    oracle's), left (fraction of episodes whose MEC left the room during the query), left_correct (of those, the
    fraction answered right), moves / jumps (mean query steps with a move / a jump), out_steps (mean query steps
    outside the room). With keep_episodes also per episode: ok, left, and episode_features."""
    n_ans = n_answers_ab(model.cfg, rp)
    E_fixed = model.cortex.E.detach().cpu().numpy()
    groups = []
    for ci, c in enumerate(conds):
        for D, n in counts.items():
            left = int(n)
            while left > 0:
                b = make_room_batch(c["rule"], c["n"], c["K"], int(D), min(left, batch_max), rng, model.cfg.n_items,
                                    model.mec.grid.side, rp.regions[c["region"]], rp.item_sets[c["items"]],
                                    rp.query_slack, rp.disp_max)
                E = (episode_embeddings(E_fixed, model.cfg.n_items, b.B, rng)
                     if c["embeddings"] == "episode" else None)
                groups.append((ci, int(D), b, E))
                left -= b.B
    groups.sort(key=lambda g: g[2].T)
    packs, cur, size = [], [], 0
    for g in groups:
        if size + g[2].B > batch_max and cur:
            packs.append(cur)
            cur, size = [], 0
        cur.append(g)
        size += g[2].B
    if cur:
        packs.append(cur)

    acc = {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(noise_seed))
        for pack in packs:
            mb = merge([g[2] for g in pack], None, k_scale, TOKEN_DIM_AB, n_ans)
            if any(g[3] is not None for g in pack):
                mb.E = np.concatenate([np.broadcast_to(E_fixed, (g[2].B,) + E_fixed.shape) if g[3] is None else g[3]
                                       for g in pack])
            ro = rollout(model, pfc, mb, labels=True)
            correct = score(ro, mb)["episode_correct"]
            q = mb.query & mb.valid & mb.aux[None, :]
            agree = ((ro.cmd == ro.lab_cmd) & q).sum(axis=0)
            labelled = q.sum(axis=0)
            for (ci, D, b, _), sl in zip(pack, mb.slices):
                qs = slice(b.t_query, b.T)
                inside = np.stack([b.in_room(ro.pos[t, sl]) for t in range(b.t_query, b.T)])   # (T_q, B)
                cmd = ro.cmd[qs, sl]
                left = ~inside.all(axis=0)
                row = acc.setdefault((ci, D), {**conds[ci], "D": D, "n_ep": 0, "correct": 0, "agree": 0,
                                               "labelled": 0, "left": 0, "left_correct": 0, "moves": 0, "jumps": 0,
                                               "out_steps": 0, "ep": {"ok": [], "left": []}})
                ok = correct[sl]
                row["n_ep"] += b.B
                row["correct"] += int(ok.sum())
                row["agree"] += int(agree[sl].sum())
                row["labelled"] += int(labelled[sl].sum())
                row["left"] += int(left.sum())
                row["left_correct"] += int((left & ok).sum())
                row["moves"] += int(((cmd != STAY) & (cmd != JUMP)).sum())
                row["jumps"] += int((cmd == JUMP).sum())
                row["out_steps"] += int((~inside).sum())
                if keep_episodes:
                    row["ep"]["ok"] += ok.astype(int).tolist()
                    row["ep"]["left"] += left.astype(int).tolist()
                    for k, v in episode_features(b).items():
                        row["ep"].setdefault(k, []).extend(v)
    rows = []
    for (ci, D), r in sorted(acc.items()):
        n = r["n_ep"]
        out = {k: r[k] for k in ("split", "rule", "n", "K", "region", "items", "D")}
        out.update(n_episodes=n, correct=r["correct"], acc=r["correct"] / n,
                   cmd_agree=r["agree"] / r["labelled"] if r["labelled"] else None, left=r["left"] / n,
                   left_correct=r["left_correct"] / r["left"] if r["left"] else None, moves=r["moves"] / n,
                   jumps=r["jumps"] / n, out_steps=r["out_steps"] / n)
        if keep_episodes:
            out["episodes"] = r["ep"]
        rows.append(out)
    return rows


def by_room_condition(rows: list[dict]) -> dict:
    """Episode accuracy per (split, rule, n, K), pooled over the walks."""
    tot = {}
    for r in rows:
        t = tot.setdefault((r["split"], r["rule"], r["n"], r["K"]), [0, 0])
        t[0] += r["correct"]
        t[1] += r["n_episodes"]
    return {k: c / n for k, (c, n) in tot.items()}


def format_room_eval(rows: list[dict], rep: RoomEvalParams, rp: RoomParams, rules) -> list[str]:
    """Accuracy table: a line per (split, rule, n), a column per K; then the fraction of episodes leaving the room
    per (split, rule)."""
    accs = by_room_condition(rows)
    head = f"{'':>22s}" + "".join(f"{'K' + str(K):>7s}" for K in rep.n_objects)
    lines = [head]
    splits = list(dict.fromkeys(r["split"] for r in rows))
    for split in splits:
        for rule in rules:
            for n in rp.sides:
                cells = [accs.get((split, rule, n, K)) for K in rep.n_objects]
                if all(c is None for c in cells):
                    continue
                lines.append(f"{split + ' ' + rule + ' n' + str(n):>22s}" + "".join(
                    f"{c:7.3f}" if c is not None else f"{'-':>7s}" for c in cells))
    left = {}
    for r in rows:
        t = left.setdefault((r["split"], r["rule"]), [0.0, 0])
        t[0] += r["left"] * r["n_episodes"]
        t[1] += r["n_episodes"]
    lines.append("left the room: " + "  ".join(f"{s} {ru} {a / n:.3f}" for (s, ru), (a, n) in left.items()))
    return lines


# --- evaluations -------------------------------------------------------------------------------------------------

def _splits_only(ep: EvalParams, splits) -> EvalParams:
    return dataclasses.replace(ep, splits={k: v for k, v in ep.splits.items() if k in splits})


def periodic_eval_ab(model, pfc, c: M3Config, seed: int, step: int) -> dict:
    t0 = time.perf_counter()
    tp, rt, rep = c.train, c.rooms_train, c.rooms_eval
    n_ans = n_answers_ab(c.model, c.rooms)
    conds = eval_conditions(_splits_only(c.eval, c.periodic_splits), c.seq, tp.rules, tp.k_max)
    counts = dict(zip(tp.delays, spread(c.eval.n, tp.delays)))
    rows = run_eval(model, pfc, c.seq, conds, counts, make_rng(seed, EVAL_KEY, step, 0),
                    _noise_seed(seed, EVAL_KEY, step, 1), c.eval.batch_max, token_dim=TOKEN_DIM_AB, n_answers=n_ans)
    t1 = time.perf_counter()
    rconds = room_eval_conditions(rep, c.rooms, rt.rules, rep.periodic_splits)
    rcounts = dict(zip(rt.walks, spread(rep.n, rt.walks)))
    room_rows = run_room_eval(model, pfc, c.rooms, rconds, rcounts, make_rng(seed, ROOM_EVAL_KEY, step, 0),
                              _noise_seed(seed, ROOM_EVAL_KEY, step, 1), c.eval.batch_max, k_scale=c.seq.k_scale)
    t2 = time.perf_counter()
    return {"step": int(step), "rows": rows, "room_rows": room_rows, "seconds": t2 - t0, "seconds_a": t1 - t0,
            "seconds_b": t2 - t1}


def final_eval_ab(model, pfc, c: M3Config, seed: int) -> dict:
    t0 = time.perf_counter()
    tp, rt, rep = c.train, c.rooms_train, c.rooms_eval
    n_ans = n_answers_ab(c.model, c.rooms)
    conds = eval_conditions(c.eval, c.seq, tp.rules, tp.k_max)
    rows = run_eval(model, pfc, c.seq, conds, {D: c.eval.final_n for D in tp.delays}, make_rng(seed, FINAL_KEY, 0),
                    _noise_seed(seed, FINAL_KEY, 1), c.eval.batch_max, keep_episodes=True, token_dim=TOKEN_DIM_AB,
                    n_answers=n_ans)
    t1 = time.perf_counter()
    rconds = room_eval_conditions(rep, c.rooms, rt.rules)
    room_rows = run_room_eval(model, pfc, c.rooms, rconds, {D: rep.final_n for D in rt.walks},
                              make_rng(seed, ROOM_FINAL_KEY, 0), _noise_seed(seed, ROOM_FINAL_KEY, 1),
                              c.eval.batch_max, keep_episodes=True, k_scale=c.seq.k_scale)
    t2 = time.perf_counter()
    return {"rows": rows, "room_rows": room_rows, "seconds": t2 - t0, "seconds_a": t1 - t0, "seconds_b": t2 - t1}


def format_eval_ab(ev: dict, c: M3Config, a_splits=None) -> list[str]:
    ep = c.eval if a_splits is None else _splits_only(c.eval, a_splits)
    return format_eval(ev, ep, c.train.rules) + format_room_eval(ev["room_rows"], c.rooms_eval, c.rooms,
                                                                  c.rooms_train.rules)


# --- the stop rule -----------------------------------------------------------------------------------------------

def check_stop(cp: CurriculumParams, st: CurriculumState, step: int, acc_a: dict, acc_b: dict, a_rules,
               b_conditions) -> dict:
    """Update st with one evaluation (a single curriculum level: cp.lengths(0)). acc_a: (rule, L) -> training-split
    accuracy; acc_b: (rule, n, K) -> training-split accuracy. Returns {"pass", "min_acc", "min_a", "min_b", "event"}
    (event "last_passed", "failed" or None; at a fail_check also "fail_checks")."""
    need_a = [(r, L) for r in a_rules for L in cp.lengths(0)]
    missing = [k for k in need_a if k not in acc_a] + [k for k in b_conditions if k not in acc_b]
    if missing:
        raise KeyError(f"no training-split accuracy for {missing}")
    min_a = min(acc_a[k] for k in need_a) if need_a else 1.0
    min_b = min(acc_b[k] for k in b_conditions) if b_conditions else 1.0
    ok = min(min_a, min_b) >= cp.criterion
    st.last_pass = bool(ok)
    st.streak = st.streak + 1 if ok else 0
    event = None
    if st.streak >= cp.patience and st.passed_last_at is None:
        st.passed_last_at = int(step)
        event = "last_passed"
        st.events.append({"step": int(step), "event": event, "level": 0, "lengths": list(cp.lengths(0))})
    out = {"pass": ok, "min_acc": float(min(min_a, min_b)), "min_a": float(min_a), "min_b": float(min_b),
           "event": event}
    for i, fc in enumerate(cp.fail_check or ()):
        if i in st.fail_checked or step < int(fc["step"]):
            continue
        st.fail_checked.append(i)
        vals = ([acc_a[k] for k in need_a if k[0] == fc["rule"]] + [acc_b[k] for k in b_conditions
                                                                    if k[0] == fc["rule"]])
        mean = float(np.mean(vals))
        bad = mean < float(fc["below"])
        out.setdefault("fail_checks", []).append({"rule": fc["rule"], "mean": mean, "below": float(fc["below"]),
                                                  "failed": bad})
        if bad:
            st.failed = True
            out["event"] = "failed"
            st.events.append({"step": int(step), "event": "failed", "rule": fc["rule"], "mean": mean})
    return out


# --- the training loop -------------------------------------------------------------------------------------------

def train(model, pfc, c: M3Config, seed: int, run_dir: Path, resume: bool = False, log=print,
          init: Path | None = None, deadline: float | None = None, exit1_path: str | Path | None = None,
          clear_failed: bool = False, pause_at: int | None = None) -> dict:
    """Train until the stop rule (tasks.curriculum.done) or, if `deadline` (time.time()) passes or step `pause_at` is
    reached (after its evaluation), until the next step boundary: then latest.pt is written and the run can be
    resumed ({"paused": True}). Checkpoints as tasks.m2_train.train. init: the stage-A checkpoint a new run starts
    from (load_extended); a new run then loads the pretrained exit 1 if the config has one (exit1_path overrides its
    file); exit 1 is frozen if the config says so (new runs and resumes alike). clear_failed (resume of a run a
    fail_check stopped): go on as if it had not stopped; the checks already made are not made again."""
    from hpcpfc_lab.tasks import curriculum as cur

    tp, rt, cp, rp_run = c.train, c.rooms_train, c.curriculum, c.run
    run_dir = Path(run_dir)
    ck_dir = run_dir / "checkpoints"
    if freeze_exit1(model, c):
        log("exit 1's P_r is frozen")
    opt = make_optimizer(model, pfc, tp)
    rng = make_rng(seed, TRAIN_KEY)
    cstate, history, evals, step = CurriculumState(), new_history(), [], 0
    baseline = Baseline(tp.rl_baseline_decay, tp.rl_baseline_init) if tp.rl_rules else None
    if init is not None and not resume:
        ck = load_extended(Path(init), model, pfc)
        log(f"initialized from {init} (its step {ck['step']}), extended to stage B; fresh optimizer")
    if not resume:
        info = load_pretrained_exit1(model, c, exit1_path)
        if info is not None:
            log(f"exit 1's P_r from {info['path']} (scaled by {info['scale']:.4f}: RMS of r over positions "
                f"{info['rms_r_pretrained']:.4f} -> {info['rms_r_before']:.4f})")
    if resume:
        ck = load_params(ck_dir / "latest.pt", model, pfc, opt)
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        cstate = CurriculumState.from_dict(ck["curriculum"])
        history, evals, step = ck["history"], ck["evals"], ck["step"]
        if baseline is not None:
            baseline = Baseline.from_dict(ck["rl_baseline"])
        log(f"resumed from step {step}")
    if clear_failed:
        if not (resume and cstate.failed):
            raise ValueError("clear_failed: only for resuming a run that a fail_check stopped")
        cstate.failed = False
        log(f"fail check cleared (checked: {cstate.fail_checked}); going on")

    def extra() -> dict:
        return {} if baseline is None else {"rl_baseline": baseline.to_dict()}

    def dump():
        (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
        (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))

    stop = None
    while True:
        if rp_run.keep_every and step % rp_run.keep_every == 0 and not (ck_dir / f"step{step:06d}.pt").exists():
            save_checkpoint(ck_dir / f"step{step:06d}.pt", step, model, pfc, opt, None, None)
        if step % c.eval.every == 0 and (not evals or evals[-1]["step"] != step):
            ev = periodic_eval_ab(model, pfc, c, seed, step)
            acc_a = {(r, L): a for (s, r, L), a in by_condition(ev["rows"]).items() if s == c.eval.curriculum_split}
            acc_b = {(r, n, K): a for (s, r, n, K), a in by_room_condition(ev["room_rows"]).items()
                     if s == c.eval.curriculum_split}
            chk = check_stop(cp, cstate, step, acc_a, acc_b, tp.rules, rt.conditions())
            ev.update(curriculum=chk)
            evals.append(ev)
            log(f"eval step {step}: training-split min A {chk['min_a']:.3f} B {chk['min_b']:.3f}, pass "
                f"{cstate.streak if chk['pass'] else 0}/{cp.patience}{', ' + chk['event'] if chk['event'] else ''} "
                f"({ev['seconds_a']:.0f} + {ev['seconds_b']:.0f} s)")
            for line in format_eval_ab(ev, c, c.periodic_splits):
                log("  " + line)
            if chk["event"] == "last_passed":
                log(f"stop rule passed at step {step}; stop at step {step + cp.consolidate_steps}")
            for fc in chk.get("fail_checks", []):
                log(f"fail check at step {step}: {fc['rule']} training-split mean {fc['mean']:.3f} "
                    f"({'below' if fc['failed'] else 'not below'} {fc['below']})")
        stop = cur.done(cp, cstate, step)
        if stop is not None:
            break
        why = ("deadline" if deadline is not None and time.time() > deadline
               else "pause_at" if pause_at is not None and step >= pause_at else None)
        if why is not None:
            save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals, extra())
            dump()
            log(f"paused at step {step} ({why}); resume from latest.pt")
            return {"step": step, "stop": None, "paused": True}
        tpl = dataclasses.replace(tp, lengths=cp.lengths(0))
        mb = draw_batch_ab(model, c.seq, c.rooms, tpl, rt, rng)
        t0 = time.perf_counter()
        if tp.lr_warmup > 0:
            for group in opt.param_groups:
                group["lr"] = tp.lr * min(1.0, (step + 1) / tp.lr_warmup)
        r = train_step(model, pfc, opt, mb, tpl, baseline)
        sec = time.perf_counter() - t0
        rec = {**r, "step": step, "level": 0, "sec": sec, "T": mb.T}
        for k in HISTORY_KEYS:
            v = rec.get(k)
            history[k].append(float("nan") if v is None else v)
        step += 1
        if step % rp_run.log_every == 0:
            w = slice(-rp_run.log_every, None)
            m = {k: float(np.nanmean(history[k][w])) for k in ("total", "answer", "cmd", "cue", "episode_acc",
                                                                 "cmd_agree", "grad_norm", "sec", "rl_reward",
                                                                 "cue_label_agree")}
            log(f"step {step:6d}  total {m['total']:.4f}  answer {m['answer']:.4f}  cmd {m['cmd']:.4f}  "
                f"cue {m['cue']:.4f}  batch episode acc {m['episode_acc']:.3f}  cmd agree {m['cmd_agree']:.3f}  "
                f"|grad| {m['grad_norm']:.3g}  {m['sec']:.2f} s/step  A4 reward {m['rl_reward']:.3f}  "
                f"cue on Y {m['cue_label_agree']:.3f}")
        if step % rp_run.checkpoint_every == 0:
            save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals, extra())
            dump()
    save_checkpoint(ck_dir / "latest.pt", step, model, pfc, opt, rng, cstate, history, evals,
                    {"stop": stop, **extra()})
    save_checkpoint(ck_dir / "final.pt", step, model, pfc, opt, None, None, extra={"stop": stop})
    dump()
    log(f"stopped at step {step}: {stop}")
    return {"step": step, "stop": stop, "curriculum": cstate.to_dict()}


def config_summary(c: M3Config) -> str:
    tp, rt, cp = c.train, c.rooms_train, c.curriculum
    return (f"stage A: rules {tp.rules} x {tp.batch} (+ {tp.rl_rules} x {tp.rl_batch} by REINFORCE, cue label "
            f"{tp.rl_cue_label}), L {cp.lengths(0)}, delays {tp.delays}; rooms: rules {rt.rules}, n {rt.sides}, K "
            f"{rt.n_objects}, walks {rt.walks} x {rt.batch}; lr {tp.lr} (warmup {tp.lr_warmup}), lambda_aux "
            f"{tp.lambda_aux}, sigma {c.model.noise_sigma}, lambda_z {c.model.activity_cost}, blank_tau "
            f"{c.model.blank_tau}; stop: criterion {cp.criterion} x {cp.patience}, consolidate {cp.consolidate_steps}, "
            f"max {cp.max_steps}, fail check {cp.fail_check}; eval every {c.eval.every} (A splits "
            f"{c.periodic_splits} n {c.eval.n}, rooms {c.rooms_eval.periodic_splits} n {c.rooms_eval.n})"
            + (f"; exit 1: {c.exit1}" if c.exit1 else ""))
