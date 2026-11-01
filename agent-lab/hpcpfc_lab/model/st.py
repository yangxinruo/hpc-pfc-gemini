"""Straight-through one-hot for PFC's discrete outputs (commands, cues).

Forward: the one-hot of argmax(logits), so MEC always gets a legal command and S a known item.
Backward: the gradient of softmax(logits). relaxed=True returns the softmax itself (forward and
backward), used only by the finite-difference check (M0 check 5).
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
