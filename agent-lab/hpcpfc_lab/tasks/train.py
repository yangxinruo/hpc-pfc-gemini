"""Training PFC on stage A (model spec 8): what is trained, one optimizer step, evaluation.

Trained: the GRU PFC (GRU, R_p, R_r, command head, U_c, U_y, W_y) and exit 1's P_r (HPCModel.exit1). Not trained:
the buffers (W_hg, W_gh, E, the move permutations, the WTA scale); the fast weights are written within each episode.
Every step runs a fresh mixed batch (or a fixed one, for the overfit check) with PFC's own choices and the oracles'
labels (tasks.rollout). Optimizer: Adam with global gradient-norm clipping (spec 8's starting point).

The curriculum (widening L), periodic evaluation and checkpoints are in tasks.curriculum and tasks.m2_train (M2b).

M2e: rules in rl_rules (A4) are trained by REINFORCE (tasks.reinforce): rl_batch episodes of them are drawn on top of
the `batch` episodes of the other rules, their choices are sampled and carry no straight-through gradient.
M2e-cue: rl_cue_label > 0 trains their cue toward Y where CA1 compares it with the recall (no jump, nothing observed).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.tasks.mixed import TOKEN_DIM, MixedBatch, mark_rl, resample_items, restrict_items, sample_mixed
from hpcpfc_lab.tasks.reinforce import Baseline, cue_label_loss, episode_lengths, rl_losses
from hpcpfc_lab.tasks.rollout import losses, rollout, score
from hpcpfc_lab.tasks.seq import BINARY, SeqParams


@dataclass(frozen=True)
class TrainParams:
    """rules, lengths, delays: the (rule, L, D) combinations a batch draws from (uniformly per episode).
    region, items: names in SeqParams.regions / item_sets. lambda_aux: weight of the imitation terms.
    k_max: A3's k is drawn from [1, min(L, k_max)] in training batches (task spec 5: k <= 8); None = [1, L].
    mask_unseen_items: variant (M2b): objects outside the training set are not classes of the answer and cue losses in
    training batches (tasks.mixed.restrict_items); evaluation always scores over every class.
    resample_items: variant (M2b, user 2026-11-04): every training episode draws fresh object embeddings, the markers
    stay (tasks.mixed.resample_items); drawn from the batch's random stream after the episodes.

    REINFORCE (M2e, tasks.reinforce; no effect while rl_rules is empty):
    rl_rules: rules whose commands and cues are trained by REINFORCE (their choices are sampled in training and carry
    no straight-through gradient). rl_batch: episodes of rl_rules per batch, drawn uniformly over their (L, D) on top
    of the `batch` episodes of the other rules (0: every rule shares `batch`). rl_weight: weight of L_rl.
    rl_entropy_cmd, rl_entropy_cue: weights of the entropy bonuses. rl_baseline_decay, rl_baseline_init: the
    per-L moving-average baseline.
    lr_warmup (M2e): the learning rate rises linearly over the first lr_warmup steps of a run, lr * (step + 1) /
    lr_warmup, then stays at lr (0: none; set in tasks.m2_train.train from the step, so a resume repeats it).
    rl_cue_label (M2e-cue, user 2026-11-06): weight of the cross-entropy pulling the REINFORCE rows' cue toward Y on
    their query steps with nothing observed and no jump (tasks.reinforce.cue_label_loss); those cues leave L_rl
    (0: none, M2e)."""

    rules: tuple = ("A1", "A3")
    lengths: tuple = (2, 3, 4)
    delays: tuple = (0, 5, 20)
    region: str = "train"
    items: str = "train"
    batch: int = 64
    lr: float = 1e-3
    grad_clip: float = 1.0
    lambda_aux: float = 1.0
    k_max: int | None = None
    mask_unseen_items: bool = False
    resample_items: bool = False
    rl_rules: tuple = ()
    rl_batch: int = 0
    rl_weight: float = 1.0
    rl_entropy_cmd: float = 0.0
    rl_entropy_cue: float = 0.0
    rl_baseline_decay: float = 0.9
    rl_baseline_init: float = 0.5
    lr_warmup: int = 0
    rl_cue_label: float = 0.0

    @classmethod
    def from_dict(cls, d: dict) -> TrainParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("rules", "lengths", "delays", "rl_rules"):
            if k in kw:
                kw[k] = tuple(kw[k])
        return cls(**kw)

    def combos(self) -> list[tuple]:
        return [(r, int(L), int(D)) for r in self.rules for L in self.lengths for D in self.delays]


def make_pfc(model, init_seed: int) -> GRUPFC:
    """A GRU PFC for the model, initialized from torch.manual_seed(init_seed)."""
    torch.manual_seed(int(init_seed))
    return GRUPFC(model.cfg, model.cortex.E, TOKEN_DIM, len(BINARY))


def trainable(model, pfc) -> list[tuple[str, torch.nn.Parameter]]:
    """Named trained parameters: PFC's, then exit 1's P_r."""
    return [(f"pfc.{n}", p) for n, p in pfc.named_parameters()] + [(f"hpc.{n}", p) for n, p in model.named_parameters()]


def make_optimizer(model, pfc, prm: TrainParams) -> torch.optim.Optimizer:
    return torch.optim.Adam([p for _, p in trainable(model, pfc)], lr=prm.lr)


def draw_batch(model, sp: SeqParams, prm: TrainParams, rng: np.random.Generator) -> MixedBatch:
    k_range = None if prm.k_max is None else (1, prm.k_max)
    combos, parts = prm.combos(), None
    if prm.rl_rules and prm.rl_batch > 0:
        parts = [([c for c in combos if c[0] in prm.rl_rules], prm.rl_batch)]
        combos = [c for c in combos if c[0] not in prm.rl_rules]
    mb = sample_mixed(rng, combos, prm.batch, model.cfg.n_items, model.mec.grid.side, sp, prm.region,
                      prm.items, k_range, parts)
    if prm.rl_rules:
        mark_rl(mb, prm.rl_rules)
    if prm.mask_unseen_items:
        restrict_items(mb, sp.item_sets[prm.items])
    if prm.resample_items:
        resample_items(mb, model.cortex.E.detach().cpu().numpy(), rng)
    return mb


def train_step(model, pfc, opt: torch.optim.Optimizer, mb: MixedBatch, prm: TrainParams,
               baseline: Baseline | None = None) -> dict:
    """One optimizer step on mb. Returns the loss terms, accuracy, label agreement, gradient norm and timings.
    With REINFORCE rows (mb.rl), baseline (updated in place after the step) gives their advantages; the result
    then also has 'rl', 'entropy_cmd', 'entropy_cue', and 'rl_reward' (the rows' mean reward); with
    prm.rl_cue_label > 0 also 'cue_label' and 'cue_label_agree' (tasks.reinforce.cue_label_loss)."""
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    rl_rows = mb.rl is not None and bool(mb.rl.any())
    ro = rollout(model, pfc, mb, labels=True, sample=rl_rows)
    t1 = time.perf_counter()
    loss = losses(ro, mb, prm.lambda_aux, model.cfg.activity_cost)
    sc = score(ro, mb)
    extra = {}
    if rl_rows:
        if baseline is None:
            raise ValueError("a batch with REINFORCE rows needs a baseline")
        keys = episode_lengths(mb)
        reward = sc["episode_correct"].astype(float)
        adv = np.where(mb.rl, reward - baseline.get(keys), 0.0)
        cue_labelled = prm.rl_cue_label > 0
        rl = rl_losses(ro, mb, adv, cue_labelled)
        loss["total"] = (loss["total"] + prm.rl_weight * rl["rl"] - prm.rl_entropy_cmd * rl["entropy_cmd"]
                         - prm.rl_entropy_cue * rl["entropy_cue"])
        loss.update(rl)
        if cue_labelled:
            cl = cue_label_loss(ro, mb)
            loss["total"] = loss["total"] + prm.rl_cue_label * cl["cue_label"]
            loss["cue_label"] = cl["cue_label"]
            extra["cue_label_agree"] = cl["cue_label_agree"]
        extra["rl_reward"] = float(reward[mb.rl].mean())
    loss["total"].backward()
    params = [p for _, p in trainable(model, pfc)]
    gnorm = torch.nn.utils.clip_grad_norm_(params, prm.grad_clip)
    opt.step()
    if rl_rows:
        baseline.update(keys[mb.rl], reward[mb.rl])
    t2 = time.perf_counter()
    return {**{k: float(v.detach()) for k, v in loss.items()}, "episode_acc": sc["episode_acc"],
            "answer_acc": sc["answer_acc"], "cmd_agree": sc.get("cmd_agree"), "cue_agree": sc.get("cue_agree"),
            "grad_norm": float(gnorm), "t_forward": t1 - t0, "t_backward": t2 - t1, **extra}


@torch.no_grad()
def evaluate(model, pfc, mb: MixedBatch) -> dict:
    """PFC's own run on mb without gradients; scores and label agreement."""
    ro = rollout(model, pfc, mb, labels=True)
    return {**score(ro, mb), "rollout": ro}
