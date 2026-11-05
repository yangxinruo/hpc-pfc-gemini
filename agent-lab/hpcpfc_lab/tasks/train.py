"""Training PFC on stage A (model spec 8): what is trained, one optimizer step, evaluation.

Trained: the GRU PFC (GRU, R_p, R_r, command head, U_c, U_y, W_y) and exit 1's P_r (HPCModel.exit1). Not trained:
the buffers (W_hg, W_gh, E, the move permutations, the WTA scale); the fast weights are written within each episode.
Every step runs a fresh mixed batch (or a fixed one, for the overfit check) with PFC's own choices and the oracles'
labels (tasks.rollout). Optimizer: Adam with global gradient-norm clipping (spec 8's starting point).

The curriculum (widening L), periodic evaluation and checkpoints are in tasks.curriculum and tasks.m2_train (M2b).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.tasks.mixed import TOKEN_DIM, MixedBatch, resample_items, restrict_items, sample_mixed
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
    stay (tasks.mixed.resample_items); drawn from the batch's random stream after the episodes."""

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

    @classmethod
    def from_dict(cls, d: dict) -> TrainParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("rules", "lengths", "delays"):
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
    mb = sample_mixed(rng, prm.combos(), prm.batch, model.cfg.n_items, model.mec.grid.side, sp, prm.region,
                      prm.items, k_range)
    if prm.mask_unseen_items:
        restrict_items(mb, sp.item_sets[prm.items])
    if prm.resample_items:
        resample_items(mb, model.cortex.E.detach().cpu().numpy(), rng)
    return mb


def train_step(model, pfc, opt: torch.optim.Optimizer, mb: MixedBatch, prm: TrainParams) -> dict:
    """One optimizer step on mb. Returns the loss terms, accuracy, label agreement, gradient norm and timings."""
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    ro = rollout(model, pfc, mb, labels=True)
    t1 = time.perf_counter()
    loss = losses(ro, mb, prm.lambda_aux, model.cfg.activity_cost)
    loss["total"].backward()
    params = [p for _, p in trainable(model, pfc)]
    gnorm = torch.nn.utils.clip_grad_norm_(params, prm.grad_clip)
    opt.step()
    t2 = time.perf_counter()
    sc = score(ro, mb)
    return {**{k: float(v.detach()) for k, v in loss.items()}, "episode_acc": sc["episode_acc"],
            "answer_acc": sc["answer_acc"], "cmd_agree": sc.get("cmd_agree"), "cue_agree": sc.get("cue_agree"),
            "grad_norm": float(gnorm), "t_forward": t1 - t0, "t_backward": t2 - t1}


@torch.no_grad()
def evaluate(model, pfc, mb: MixedBatch) -> dict:
    """PFC's own run on mb without gradients; scores and label agreement."""
    ro = rollout(model, pfc, mb, labels=True)
    return {**score(ro, mb), "rollout": ro}
