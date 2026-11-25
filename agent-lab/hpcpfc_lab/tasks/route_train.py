"""v3-M3: training a GRU PFC from scratch on the six route tasks (A1, A2, A3, A5, B0, B2) of task spec v2.0, on the
model of preset_config("v3.3"), by imitation of the scripted controllers (docs/PLAN.md "v3.x 探索线", decisions
2026-11-14).

What is trained: the GRU PFC (GRU, R_p, R_r, command head, U_c, U_y), from scratch. Its input is
[token 14, R_p x_perc, R_r x_rec, r, n, a_0, v_in, v_out]; its answers are the V + 3 item classes (no binary head).
Not trained: every buffer of the model, and exit 1's P_r, which is the one pretrained on the whole square in v3-M0
(setup_exit1), rescaled by one constant to a given RMS of r and frozen.

Training: every step draws a fresh mixed batch (tasks.route_mixed: each episode a (rule, L, delay) drawn uniformly;
training region, training objects with fresh embeddings per episode, A3 with k <= k_max) and takes one optimizer step
on the loss of tasks.route_rollout (PFC's own choices in the forward pass, the controllers' DAgger labels; the answer
term reaches the earlier commands and cues through HPC, open loop, the imitation terms go through PFC alone
(RouteTrainParams.hpc_grad); Adam with global gradient-norm clipping).

Evaluation: PFC's own run, no labels used for the score. A split fixes the region, the object set and A3's range of k:

    train         training region, training objects (fresh embeddings per episode), k <= k_max
    test_region   test region, otherwise as train
    test_items    the fixed test objects, otherwise as train
    test_both     test region and test objects
    k_extrap      A3 only, L > k_max: k in (k_max, L], otherwise as train

Each (split, L, rule) is run on every delay (index i: RouteParams.delays[i], for B0 b0_segments[i]). A row holds, per
(split, L, rule, delay): the strict episode accuracy (the spec's scoring; "learned" is judged on it), the lenient one
(immediate repeats of a replay dropped), and what decisions 2026-11-14 ask to report apart: B0's episodes whose stop
site holds an item / is empty, B2's episodes whose answer is not X's neighbour on the route.

The stop rule is tasks.curriculum with a single level (every training length from the first step): pass = every
(rule, L) of the training lengths at or above `criterion` on the split `curriculum_split`, `patience` evaluations in
a row; then `consolidate_steps` more steps; `max_steps` at the latest; fail_check stops a run that is stuck.

Annealing phase (user 2026-11-15, after the first two seeds missed the 0.98 criterion by a few cells): a second run
continues a finished one from its last checkpoint for a fixed number of steps with a lower learning rate (train()'s
`start` and `end_step`; scripts/v3_m3_train.py --anneal-from), everything else unchanged, and is evaluated by the same
final evaluation (the same episodes: FINAL_KEY does not depend on the step). Both results are reported.

Test objects drawn afresh (user 2026-11-15, after one seed's failures on the test objects came from a single one of
the 20 fixed vectors): scripts/v3_m3_reeval.py repeats the final evaluation of a finished run's checkpoint with "test"
added to RouteParams.resample_sets, i.e. the test objects get fresh embeddings per episode like the training objects.
The training objects are already fresh vectors of the same distribution in every episode, so the splits test_items and
test_both then measure the same thing as train and test_region, on other episodes (object indices 80 .. 99 only).

Random streams (all from the run's seed): training batches make_rng(seed, TRAIN_KEY); evaluation episodes
make_rng(seed, EVAL_KEY, step); the final evaluation make_rng(seed, FINAL_KEY). PFC's noise during an evaluation
comes from a forked torch generator, so evaluating does not change the training run, and a run resumed from
checkpoints/latest.pt repeats the uninterrupted run exactly.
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
from hpcpfc_lab.tasks.route import REPLAY_RULES, RULES, TOKEN_DIM, RouteParams, make_route_batch
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch, merge_routes, route_combos, sample_route_mixed
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_rollout import HPC_GRADS, gradient_pfc, loss_masks, losses, rollout, score
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.train import trainable

TRAIN_KEY = 40
EVAL_KEY = 41
FINAL_KEY = 42

HISTORY_KEYS = ("step", "total", "answer", "cmd", "cue", "activity", "episode_acc", "lenient_acc", "cmd_agree",
                "cue_agree", "answer_agree", "grad_norm", "sec", "T", "n_groups", "force_frac", "own_episode_acc")


# ---- parameters -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RouteTrainParams:
    """rules, lengths: the (rule, L, delay) combinations a training batch draws from, uniformly per episode (the
    delays are RouteParams.delays, for B0 b0_segments). region, items: names in RouteParams.regions / item_sets.
    lambda_aux: weight of the imitation terms (commands and cues). k_max: A3's k is drawn from [1, min(L, k_max)] in
    training (task spec v2.0: k <= 6); None = [1, L]. lr_warmup: the learning rate rises linearly over the first
    lr_warmup steps (0: none). hpc_grad: which losses go back through HPC to the earlier commands and cues
    (tasks.route_rollout.HPC_GRADS): "answer_open" (v3-M3): the answer term, open loop, the imitation terms through
    PFC alone; "answer_closed": the answer term around the closed loop PFC -> HPC -> PFC (explodes); "all": every
    term, as v1.2 (the overfit check does not converge); "none": a control.
    force_start, force_steps: teacher forcing (tasks.route_rollout "Teacher forcing"): at step s each episode of the
    batch executes the controller's labels with probability force_start * max(0, 1 - s / force_steps), drawn from
    the training batch's random stream after the batch; force_steps 0: never (every episode is PFC's own run)."""

    rules: tuple = RULES
    lengths: tuple = (2, 3, 4, 6, 8)
    region: str = "train"
    items: str = "train"
    batch: int = 64
    lr: float = 1e-3
    grad_clip: float = 1.0
    lambda_aux: float = 1.0
    k_max: int | None = 6
    lr_warmup: int = 0
    hpc_grad: str = "answer_open"
    force_start: float = 1.0
    force_steps: int = 0

    def __post_init__(self):
        if self.hpc_grad not in HPC_GRADS:
            raise ValueError(f"unknown hpc_grad {self.hpc_grad!r}; expected one of {HPC_GRADS}")
        if not 0.0 <= self.force_start <= 1.0 or self.force_steps < 0:
            raise ValueError("need 0 <= force_start <= 1 and force_steps >= 0")

    def force_prob(self, step: int) -> float:
        """Probability that an episode of the batch of `step` executes the controller's labels."""
        if self.force_steps <= 0:
            return 0.0
        return float(self.force_start * max(0.0, 1.0 - step / self.force_steps))

    @classmethod
    def from_dict(cls, d: dict) -> RouteTrainParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("rules", "lengths"):
            if k in kw:
                kw[k] = tuple(kw[k])
        return cls(**kw)

    @property
    def k_range(self) -> tuple | None:
        return None if self.k_max is None else (1, int(self.k_max))


DEFAULT_SPLITS = {
    "train": {"region": "train", "items": "train", "k": "train"},
    "test_region": {"region": "test", "items": "train", "k": "train"},
    "test_items": {"region": "train", "items": "test", "k": "train"},
    "test_both": {"region": "test", "items": "test", "k": "train"},
    "k_extrap": {"region": "train", "items": "train", "k": "extrap"},
}


@dataclass(frozen=True)
class RouteEvalParams:
    """lengths: every evaluated L (12 is not trained: the length test). splits: module docstring.
    periodic_splits: the splits of a periodic evaluation (None: all); the final evaluation runs every split.
    curriculum_split: the split the stop rule looks at. every: steps between periodic evaluations. n: episodes per
    (rule, L, split) at a periodic evaluation, spread over the delays. final_n: episodes per (rule, L, delay, split)
    in the final evaluation. batch_max: episodes per rollout."""

    lengths: tuple = (2, 3, 4, 6, 8, 12)
    splits: dict = field(default_factory=lambda: {k: dict(v) for k, v in DEFAULT_SPLITS.items()})
    periodic_splits: tuple | None = None
    curriculum_split: str = "train"
    every: int = 250
    n: int = 64
    final_n: int = 200
    batch_max: int = 128

    @classmethod
    def from_dict(cls, d: dict) -> RouteEvalParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "lengths" in kw:
            kw["lengths"] = tuple(int(L) for L in kw["lengths"])
        if "splits" in kw:
            kw["splits"] = {k: dict(v) for k, v in kw["splits"].items() if not k.startswith("_")}
        if kw.get("periodic_splits") is not None:
            kw["periodic_splits"] = tuple(kw["periodic_splits"])
        return cls(**kw)


@dataclass(frozen=True)
class RouteRunParams:
    """checkpoint_every: steps between checkpoints/latest.pt (everything a resume needs). keep_every: a kept backup
    checkpoints/step<N>.pt every this many steps (parameters, optimizer, random states, stop-rule state; None: none).
    log_every: steps between log lines."""

    checkpoint_every: int = 250
    log_every: int = 50
    keep_every: int | None = 1000

    @classmethod
    def from_dict(cls, d: dict) -> RouteRunParams:
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})


@dataclass(frozen=True)
class RouteTrainConfig:
    model: ModelConfig
    route: RouteParams
    controller: ControllerParams
    train: RouteTrainParams
    curriculum: CurriculumParams
    eval: RouteEvalParams
    run: RouteRunParams
    exit1: dict
    seeds: list
    raw: dict


def _strip_docs(d):
    if isinstance(d, dict):
        return {k: _strip_docs(v) for k, v in d.items() if not k.startswith("_")}
    return d


def load_route_train_config(path_or_raw) -> RouteTrainConfig:
    """From a JSON file or an already loaded dict (run_meta.json's config, when resuming). The model is a preset of
    model.config.PRESETS ("preset") plus the changes in "model"."""
    raw = load_json(path_or_raw) if isinstance(path_or_raw, (str, Path)) else path_or_raw
    preset = raw.get("preset", "v3.3")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    cfg = model_config_from_dict({**PRESETS[preset], **_strip_docs(raw.get("model", {}))}, "route_train")
    return RouteTrainConfig(
        model=cfg, route=RouteParams.from_dict(raw.get("route", {})),
        controller=ControllerParams.from_dict(raw.get("controller", {})),
        train=RouteTrainParams.from_dict(raw.get("train", {})),
        curriculum=CurriculumParams.from_dict(raw.get("curriculum", {})),
        eval=RouteEvalParams.from_dict(raw.get("eval", {})), run=RouteRunParams.from_dict(raw.get("run", {})),
        exit1=_strip_docs(raw.get("exit1", {})), seeds=[int(s) for s in raw.get("seeds", [0])], raw=raw)


# ---- the model's trained parts --------------------------------------------------------------------------------------

def make_route_pfc(model, init_seed: int) -> GRUPFC:
    """A GRU PFC for the route tasks (token of TOKEN_DIM numbers, answers = the V + 3 items), initialized from
    torch.manual_seed(init_seed) with PyTorch's defaults."""
    torch.manual_seed(int(init_seed))
    return GRUPFC(model.cfg, model.cortex.E, TOKEN_DIM, 0)


def lattice_h(model) -> torch.Tensor:
    """h at every lattice point of the square, (n_pos, N_h)."""
    with torch.no_grad():
        return model.ca3.address(model.mec.encode(model.mec.lattice.all_positions()))


def setup_exit1(model, spec: dict, seed: int, load: bool = True) -> dict:
    """Exit 1's P_r as the config block "exit1" says:

        pretrained   a saved P_r of scripts/v3_m0_exit1.py or v3_m2_exit1.py ({"weight": (d_r, N_h) acting on h}),
                     relative to $HPC_PFC_RUNS; "{seed}" is replaced by the run's seed (the P_r was pretrained on
                     the model of that seed). Without it the model's random P_r stays
        rms          the loaded weight is multiplied by one constant so that the RMS of r over all lattice points and
                     components is this number (the pretrained one's is about 10, every other input of PFC is of
                     order 1); None: as saved
        freeze       P_r gets no gradient

    load False (a resume: the checkpoint holds the weight) only applies `freeze`. Returns what was done."""
    info = {"pretrained": None, "freeze": bool(spec.get("freeze", False))}
    if load and spec.get("pretrained"):
        path = runs_root() / str(spec["pretrained"]).format(seed=seed)
        ck = torch.load(path, weights_only=False)
        if "p_seed" in ck and int(ck["p_seed"]) != int(seed):
            raise ValueError(f"{path} was pretrained with seed {ck['p_seed']}, this run's model is seed {seed}")
        W = ck["weight"].to(model.exit1.weight.dtype)
        if W.shape != model.exit1.weight.shape:
            raise ValueError(f"{path}: weight {tuple(W.shape)}, exit 1 is {tuple(model.exit1.weight.shape)}")
        rms_saved = float((lattice_h(model) @ W.T).pow(2).mean().sqrt())
        target = spec.get("rms")
        scale = 1.0 if target is None else float(target) / rms_saved
        with torch.no_grad():
            model.exit1.weight.copy_(W * scale)
        info.update(pretrained=str(path), code=ck.get("code"), p_seed=ck.get("p_seed"), rms_saved=rms_saved,
                    scale=scale)
    with torch.no_grad():
        info["rms_r"] = float(model.exit1(lattice_h(model)).pow(2).mean().sqrt())
    model.exit1.weight.requires_grad_(not info["freeze"])
    return info


def trained_params(model, pfc) -> list[torch.nn.Parameter]:
    """The parameters the optimizer updates (a frozen exit 1 is left out)."""
    return [p for _, p in trainable(model, pfc) if p.requires_grad]


def make_optimizer(model, pfc, tp: RouteTrainParams) -> torch.optim.Optimizer:
    return torch.optim.Adam(trained_params(model, pfc), lr=tp.lr)


# ---- one step -------------------------------------------------------------------------------------------------------

def draw_batch(model, rp: RouteParams, tp: RouteTrainParams, rng: np.random.Generator,
               lengths: tuple | None = None) -> RouteMixedBatch:
    """A fresh training batch (lengths: tp.lengths unless given)."""
    combos = route_combos(tp.rules, tp.lengths if lengths is None else lengths, rp)
    return sample_route_mixed(rng, combos, tp.batch, model.cfg.n_items, rp, tp.region, tp.items,
                              model.cortex.E.detach().cpu().numpy(), tp.k_range)


def train_step(model, pfc, opt: torch.optim.Optimizer, mb: RouteMixedBatch, tp: RouteTrainParams,
               cp: ControllerParams = ControllerParams(), force: np.ndarray | None = None) -> dict:
    """One optimizer step on mb. Returns the loss terms, the batch's strict and lenient episode accuracy, the
    agreement of PFC's own choices with the labels, the gradient norm before clipping and timings.
    force: (B,) bool, the episodes that execute the controller's labels (teacher forcing); the result then also has
    force_frac and own_episode_acc (the strict accuracy of the episodes PFC drove itself)."""
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    ro = rollout(model, gradient_pfc(pfc, tp.hpc_grad), mb, labels=True, cp=cp, hard=tp.hpc_grad == "none",
                 force=force)
    t1 = time.perf_counter()
    loss = losses(ro, mb, tp.lambda_aux, model.cfg.activity_cost)
    sc = score(ro, mb)
    if not bool(torch.isfinite(loss["total"])):
        raise FloatingPointError(f"non-finite loss: { {k: float(v.detach()) for k, v in loss.items()} }")
    loss["total"].backward()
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


# ---- evaluation -----------------------------------------------------------------------------------------------------

def eval_conditions(ep: RouteEvalParams, rp: RouteParams, rules, k_max: int | None, splits=None) -> list[dict]:
    """Every evaluated (split, L, rule) with its region, object set and A3's k range. splits: names (None: all)."""
    out = []
    for split, spec in ep.splits.items():
        if splits is not None and split not in splits:
            continue
        lo, hi = rp.item_sets[spec["items"]]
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
                            "items": spec["items"], "k_range": k_range})
    return out


def delay_of(rp: RouteParams, rule: str, index: int) -> int:
    """The delay of index `index`: RouteParams.delays[index], for B0 the carried segments b0_segments[index]."""
    return int((rp.b0_segments if rule == "B0" else rp.delays)[index])


def n_delays(rp: RouteParams) -> int:
    if len(rp.delays) != len(rp.b0_segments):
        raise ValueError("delays and b0_segments need the same number of entries (they share the delay index)")
    return len(rp.delays)


_COUNTS = ("n", "correct", "lenient", "answered", "agree", "labelled", "n_item", "correct_item", "n_none",
           "correct_none", "n_far", "correct_far", "n_right_count")


def eval_groups(model, rp: RouteParams, conds: list[dict], counts: list[int], rng: np.random.Generator,
                batch_max: int) -> list[tuple]:
    """Fresh episodes of each condition, counts[i] per (condition, delay index i), in groups of at most batch_max:
    [(condition index, delay index, RouteBatch)] in the order they are drawn from rng."""
    E_fixed = model.cortex.E.detach().cpu().numpy()
    groups = []
    for ci, c in enumerate(conds):
        for di, n in enumerate(counts):
            left = int(n)
            while left > 0:
                b = make_route_batch(c["rule"], c["L"], delay_of(rp, c["rule"], di), min(left, batch_max), rng,
                                     model.cfg.n_items, rp, c["region"], c["items"], E_fixed, c["k_range"])
                groups.append((ci, di, b))
                left -= b.B
    return groups


def pack_groups(groups: list[tuple], batch_max: int) -> list[list[tuple]]:
    """The groups of eval_groups sorted by length (less padding) and packed into rollouts of at most batch_max
    episodes."""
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


def cond_chunks(conds: list[dict], chunk: int | None) -> list[tuple[int, list[dict]]]:
    """conds cut into runs of `chunk` conditions: [(index of the first, the conditions)]; None: one run of all."""
    step = max(len(conds), 1) if chunk is None else int(chunk)
    if step < 1:
        raise ValueError("chunk must be at least 1")
    return [(lo, conds[lo:lo + step]) for lo in range(0, len(conds), step)]


def run_eval(model, pfc, rp: RouteParams, cp: ControllerParams, conds: list[dict], counts: list[int],
             rng: np.random.Generator, noise_seed: int, batch_max: int, keep_episodes: bool = False,
             chunk: int | None = None) -> list[dict]:
    """PFC's own run on fresh episodes of each condition, counts[i] episodes per (condition, delay index i).

    chunk: the episodes of this many conditions are drawn and run at a time (None: all drawn first, then run). The
    episodes are the same either way: they are drawn from rng in the order of conds. A chunk only bounds the memory
    (every episode of a resampled item set holds its own embedding, about 0.1 MB) and changes which episodes share a
    rollout, hence which of PFC's noise draws an episode gets.

    One row per (split, L, rule, delay): n, correct (strict), lenient, answered (episodes with a scored answer),
    acc, lenient_acc, cmd_agree (fraction of labelled steps whose executed command equals the controller's);
    B0: n_item / correct_item (the stop site holds an item) and n_none / correct_none (it is empty);
    B2: n_far / correct_far (the answer is not X's neighbour on the route);
    replay rules: n_right_count (episodes that reported exactly as many items as the route has).
    keep_episodes: also per episode "ok" (strict), and "lenient_ok" (replay), "k" (A3), "far" (B2), "has_item" (B0)."""
    E_fixed = model.cortex.E.detach().cpu().numpy()
    acc = {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(noise_seed))
        packs = ((lo, pack) for lo, part in cond_chunks(conds, chunk)
                 for pack in pack_groups(eval_groups(model, rp, part, counts, rng, batch_max), batch_max))
        for lo, pack in packs:
            mb = merge_routes([g[2] for g in pack], E_fixed)
            ro = rollout(model, pfc, mb, labels=True, cp=cp)
            sc = score(ro, mb)
            m = loss_masks(ro, mb)["cmd"]
            agree = ((ro.cmd == ro.lab_cmd) & m).sum(axis=0)
            labelled = m.sum(axis=0)
            for (ci, di, b), sl in zip(pack, mb.slices):
                row = acc.setdefault((lo + ci, di), {**{k: 0 for k in _COUNTS}, "ok": [], "lenient_ok": [], "k": [],
                                                      "far": [], "has_item": []})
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
                row["ok"] += ok.astype(int).tolist()
    rows = []
    for (ci, di), r in sorted(acc.items()):
        c = conds[ci]
        rule = c["rule"]
        out = {"split": c["split"], "L": c["L"], "rule": rule, "region": c["region"], "items": c["items"],
               "delay": delay_of(rp, rule, di), "delay_index": di, "n": r["n"], "correct": r["correct"],
               "lenient": r["lenient"], "answered": r["answered"], "acc": r["correct"] / r["n"],
               "lenient_acc": r["lenient"] / r["n"],
               "cmd_agree": r["agree"] / r["labelled"] if r["labelled"] else None}
        if rule == "B0":
            out.update({k: r[k] for k in ("n_item", "correct_item", "n_none", "correct_none")})
        if rule == "B2":
            out.update({k: r[k] for k in ("n_far", "correct_far")})
        if rule in REPLAY_RULES:
            out["n_right_count"] = r["n_right_count"]
        if keep_episodes:
            out["ok"] = r["ok"]
            for k, rules_k in (("lenient_ok", REPLAY_RULES), ("k", ("A3",)), ("far", ("B2",)), ("has_item", ("B0",))):
                if rule in rules_k:
                    out[k] = r[k]
        rows.append(out)
    return rows


def pooled(rows: list[dict], num: str = "correct", den: str = "n") -> dict:
    """rows' sum of `num` over their sum of `den` per (split, rule, L), pooled over the delays; cells whose
    denominator is 0 (or absent) are left out."""
    tot = {}
    for r in rows:
        if r.get(den) is None or r.get(num) is None:
            continue
        t = tot.setdefault((r["split"], r["rule"], r["L"]), [0, 0])
        t[0] += r[num]
        t[1] += r[den]
    return {k: c / n for k, (c, n) in tot.items() if n > 0}


def _noise_seed(seed: int, *key: int) -> int:
    return int(make_rng(seed, *key).integers(2 ** 62))


def periodic_eval(model, pfc, c: RouteTrainConfig, seed: int, step: int) -> dict:
    t0 = time.perf_counter()
    conds = eval_conditions(c.eval, c.route, c.train.rules, c.train.k_max, c.eval.periodic_splits)
    rows = run_eval(model, pfc, c.route, c.controller, conds, spread(c.eval.n, range(n_delays(c.route))),
                    make_rng(seed, EVAL_KEY, step, 0), _noise_seed(seed, EVAL_KEY, step, 1), c.eval.batch_max)
    return {"step": int(step), "rows": rows, "seconds": time.perf_counter() - t0}


def final_eval(model, pfc, c: RouteTrainConfig, seed: int, final_n: int | None = None,
               chunk: int | None = None) -> dict:
    """chunk: run_eval's (conditions drawn and run at a time; None: all at once)."""
    t0 = time.perf_counter()
    conds = eval_conditions(c.eval, c.route, c.train.rules, c.train.k_max)
    n = c.eval.final_n if final_n is None else int(final_n)
    rows = run_eval(model, pfc, c.route, c.controller, conds, [n] * n_delays(c.route), make_rng(seed, FINAL_KEY, 0),
                    _noise_seed(seed, FINAL_KEY, 1), c.eval.batch_max, keep_episodes=True, chunk=chunk)
    return {"rows": rows, "seconds": time.perf_counter() - t0}


def format_eval(ev: dict, ep: RouteEvalParams, rules) -> list[str]:
    """Accuracy table of one evaluation: a line per (split, rule), a column per L (strict episode accuracy); then,
    per split, the lines decisions 2026-11-14 ask for: the replay rules' lenient accuracy, B0 with an item / empty,
    B2 with an answer that is not X's route neighbour."""
    rows = ev["rows"]
    strict = pooled(rows)
    extra = [("lenient", pooled(rows, "lenient"), REPLAY_RULES),
             ("item", pooled(rows, "correct_item", "n_item"), ("B0",)),
             ("empty", pooled(rows, "correct_none", "n_none"), ("B0",)),
             ("far", pooled(rows, "correct_far", "n_far"), ("B2",))]
    cell = lambda v: f"{v:7.3f}" if v is not None else f"{'-':>7s}"
    lines = [f"{'':>22s}" + "".join(f"{'L' + str(L):>7s}" for L in ep.lengths)]
    for split in ep.splits:
        for rule in rules:
            vals = [strict.get((split, rule, L)) for L in ep.lengths]
            if all(v is None for v in vals):
                continue
            lines.append(f"{split + ' ' + rule:>22s}" + "".join(cell(v) for v in vals))
            for name, table, which in extra:
                if rule in which:
                    lines.append(f"{split + ' ' + rule + ' ' + name:>22s}"
                                 + "".join(cell(table.get((split, rule, L))) for L in ep.lengths))
    return lines


def learned_verdict(rows: list[dict], lengths, criterion: float = 0.98, splits=None) -> dict:
    """The "learned" criterion on one seed's final evaluation: every (rule, split, L) with L in `lengths` (the
    trained ones) and split in `splits` (default: every split whose k is the training range, i.e. all but k_extrap)
    at or above `criterion` on the strict episode accuracy; B0 judged on its two kinds of episodes apart (stop site
    with an item, empty), each at or above the criterion. Returns {"pass", "min", "failed": [(split, rule, L,
    which, acc)]} (which: "all", "item" or "empty")."""
    use = [r for r in rows if r["L"] in lengths and (splits is None or r["split"] in splits)
           and r["split"] != "k_extrap"]
    cells = {}
    for (split, rule, L), a in pooled(use).items():
        if rule != "B0":
            cells[(split, rule, L, "all")] = a
    for which, num, den in (("item", "correct_item", "n_item"), ("empty", "correct_none", "n_none")):
        for (split, rule, L), a in pooled([r for r in use if r["rule"] == "B0"], num, den).items():
            cells[(split, rule, L, which)] = a
    failed = sorted((*k, a) for k, a in cells.items() if a < criterion)
    return {"pass": bool(cells) and not failed, "min": min(cells.values()) if cells else None,
            "n_cells": len(cells), "failed": failed, "criterion": criterion}


def final_report(fe: dict, c: RouteTrainConfig, raw: dict, seed: int, res: dict) -> tuple[dict, list[str]]:
    """The "learned" verdict of a final evaluation `fe` (the config block "learned": lengths, criterion, splits;
    default: the training lengths, 0.98, every split of the training range of k) and the lines of final_report.txt.
    res: {"step", "stop"} of the evaluated checkpoint."""
    learned = raw.get("learned", {})
    lengths = learned.get("lengths", list(c.train.lengths))
    verdict = learned_verdict(fe["rows"], lengths, float(learned.get("criterion", 0.98)), learned.get("splits"))
    lines = [f"final evaluation of seed {seed} at step {res['step']} (stop: {res['stop']}); strict episode "
             f"accuracy per (split, rule) and L; {c.eval.final_n} episodes per (rule, L, delay, split)"]
    lines += format_eval(fe, c.eval, c.train.rules)
    lines.append(f"learned (every (rule, split, L) of L {lengths} >= {verdict['criterion']}; B0 with an item / empty "
                 f"apart): {'YES' if verdict['pass'] else 'NO'}; lowest cell {verdict['min']:.3f} of "
                 f"{verdict['n_cells']}")
    for split, rule, L, which, a in verdict["failed"][:40]:
        lines.append(f"  below the criterion: {split} {rule} L{L} ({which}) {a:.3f}")
    if len(verdict["failed"]) > 40:
        lines.append(f"  ... and {len(verdict['failed']) - 40} more cells (all in final_eval.json)")
    return verdict, lines


# ---- the training loop ----------------------------------------------------------------------------------------------

def new_history() -> dict:
    return {k: [] for k in HISTORY_KEYS}


def _nanmean(values) -> float:
    """Mean of the values that are not NaN; NaN if there is none (a window in which every episode was forced has no
    accuracy of PFC's own episodes)."""
    a = np.asarray(values, dtype=float)
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else float("nan")


def train(model, pfc, c: RouteTrainConfig, seed: int, run_dir: Path, resume: bool = False, log=print,
          start: Path | None = None, end_step: int | None = None, hours: float | None = None) -> dict:
    """Train until the stop rule says so (tasks.curriculum.done). Writes run_dir/checkpoints/latest.pt every
    run.checkpoint_every steps, a kept step<N>.pt every run.keep_every steps, final.pt at the end, and history.json /
    evals.json next to the checkpoints. resume: continue from latest.pt. Returns {"step", "stop", "curriculum"}.

    A second phase on top of a finished run (the learning-rate annealing of v3-M3):
    start:    another run's checkpoints/latest.pt. A new run continues from it: parameters, optimizer state, random
              streams, step count, stop-rule state, history and evaluations; only the learning rate becomes tp.lr.
              With the source run's own lr the continuation is that run's (as a resume). Ignored on resume.
    end_step: stop at this step (stop = "end_step") whatever the stop rule says; the stop rule is still updated and
              logged at every evaluation.
    hours:    (cluster jobs, stage C) pause at the first step boundary after this much time: latest.pt is written,
              no final.pt, and the result has "paused": True; a resume continues exactly. None (default): no pause.
    Returns {"step", "stop", "curriculum", "paused"}."""
    tp, cp, ep, rp = c.train, c.curriculum, c.eval, c.run
    if tuple(sorted(cp.lengths(cp.last))) != tuple(sorted(tp.lengths)):
        raise ValueError(f"the curriculum's lengths {cp.lengths(cp.last)} are not the training lengths {tp.lengths}")
    run_dir = Path(run_dir)
    ck_dir = run_dir / "checkpoints"
    opt = make_optimizer(model, pfc, tp)
    rng = make_rng(seed, TRAIN_KEY)
    cstate, history, evals, step = CurriculumState(), new_history(), [], 0
    if resume or start is not None:
        ck = load_params(ck_dir / "latest.pt" if resume else Path(start), model, pfc, opt)
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        cstate = CurriculumState.from_dict(ck["curriculum"])
        history, evals, step = ck["history"], ck["evals"], ck["step"]
        for k in HISTORY_KEYS:
            history.setdefault(k, [float("nan")] * len(history["step"]))
        if resume:
            log(f"resumed from step {step}")
        else:
            lr_before = [group["lr"] for group in opt.param_groups]
            for group in opt.param_groups:
                group["lr"] = tp.lr
            log(f"continuing {start} from step {step}: learning rate {lr_before} -> {tp.lr}"
                f"{'' if end_step is None else f', until step {end_step}'}")

    def dump():
        (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
        (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))

    stop, paused, t_start = None, False, time.time()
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
            for line in format_eval(ev, ep, tp.rules):
                log("  " + line)
            if chk["event"] == "last_passed":
                log(f"stop rule: passed at step {step}; stop at step {step + cp.consolidate_steps}"
                    f"{' (if the evaluation then passes)' if cp.require_pass_at_stop else ''}")
            for fc in chk.get("fail_checks", []):
                log(f"fail check at step {step}: {fc['rule']} {ep.curriculum_split}-split mean over L {fc['lengths']} "
                    f"{fc['mean']:.3f} ({'below' if fc['failed'] else 'not below'} {fc['below']})")
        if end_step is None:
            stop = cur.done(cp, cstate, step)
        else:
            stop = "end_step" if step >= end_step else None
        if stop is not None:
            break
        if hours is not None and time.time() - t_start >= hours * 3600:
            paused = True
            break
        mb = draw_batch(model, c.route, tp, rng)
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
            m = {k: _nanmean(history[k][w]) for k in ("total", "answer", "cmd", "cue", "episode_acc", "lenient_acc",
                                                       "cmd_agree", "cue_agree", "grad_norm", "sec", "force_frac",
                                                       "own_episode_acc")}
            forced = (f"  forced {m['force_frac']:.2f}, own episodes acc {m['own_episode_acc']:.3f}"
                      if m["force_frac"] > 0 else "")
            log(f"step {step:6d}  total {m['total']:.4f}  answer {m['answer']:.4f}  cmd {m['cmd']:.4f}  "
                f"cue {m['cue']:.4f}  batch acc {m['episode_acc']:.3f} (lenient {m['lenient_acc']:.3f})  "
                f"agree cmd {m['cmd_agree']:.3f} cue {m['cue_agree']:.3f}  |grad| {m['grad_norm']:.3g}  "
                f"{m['sec']:.2f} s/step{forced}")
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


def config_summary(c: RouteTrainConfig) -> str:
    tp, cp, ep = c.train, c.curriculum, c.eval
    return (f"rules {tp.rules}, L {tp.lengths}, delays {c.route.delays} (B0: {c.route.b0_segments} segments), "
            f"k_max {tp.k_max}, batch {tp.batch}, lr {tp.lr}, clip {tp.grad_clip}, lambda_aux {tp.lambda_aux}, "
            f"hpc_grad {tp.hpc_grad}, rejoin {c.controller.rejoin}, teacher forcing {tp.force_start} over "
            f"{tp.force_steps} steps, "
            f"sigma {c.model.noise_sigma}, lambda_z {c.model.activity_cost}, N_a {c.model.n_a}; stop rule: "
            f"criterion {cp.criterion} x {cp.patience}, consolidate {cp.consolidate_steps}, max {cp.max_steps}, "
            f"fail check {cp.fail_check}; eval every {ep.every}, n {ep.n}, lengths {ep.lengths}, splits "
            f"{list(ep.splits)} (periodic: {ep.periodic_splits or 'all'}); exit 1: {c.exit1}")
