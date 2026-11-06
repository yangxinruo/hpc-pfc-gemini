"""Straight-through one-hot for PFC's discrete outputs (commands, cues).

Forward: the one-hot of argmax(logits), so MEC always gets a legal command and S a known item.
Backward: the gradient of softmax(logits). relaxed=True returns the softmax itself (forward and
backward), used only by the finite-difference check (M0 check 5).

choose() (M2e, REINFORCE): on some rows the executed choice is a plain one-hot with no gradient (the answer loss
does not reach the logits through HPC), drawn from softmax(logits) on a subset of them.
"""

from __future__ import annotations

import torch
from torch import nn


def st_onehot(logits: torch.Tensor, relaxed: bool = False) -> torch.Tensor:
    p = torch.softmax(logits, dim=-1)
    if relaxed:
        return p
    hard = nn.functional.one_hot(torch.argmax(logits, dim=-1), logits.shape[-1]).to(logits.dtype)
    return hard + (p - p.detach())   # exactly hard in the forward pass


def choose(logits: torch.Tensor, hard: torch.Tensor | None = None, sample: torch.Tensor | None = None,
           relaxed: bool = False) -> torch.Tensor:
    """st_onehot(logits, relaxed), except on rows where hard (B,) is True: the one-hot of the choice without a
    gradient. On rows where sample (B,) is True (a subset of hard) the choice is drawn from softmax(logits) with
    torch's global generator, elsewhere it is the argmax. hard None (or all False): exactly st_onehot."""
    out = st_onehot(logits, relaxed)
    if hard is None or not bool(hard.any()):
        if sample is not None and bool(sample.any()):
            raise ValueError("sampled rows must be hard rows")
        return out
    idx = logits.detach().argmax(dim=-1)
    if sample is not None and bool(sample.any()):
        if bool((sample & ~hard).any()):
            raise ValueError("sampled rows must be hard rows")
        drawn = torch.multinomial(torch.softmax(logits.detach()[sample], dim=-1), 1).squeeze(-1)
        idx = idx.masked_scatter(sample, drawn)
    oh = nn.functional.one_hot(idx, logits.shape[-1]).to(logits.dtype)
    return torch.where(hard.unsqueeze(-1), oh, out)
