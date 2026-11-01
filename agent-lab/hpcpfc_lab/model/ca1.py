"""CA1: compares CA3's prediction with the content arriving through EC3 (spec 3.4; the numpy
version is hpcpfc_lab/ca1.py).

    s_hat = W_sh h,   e = x - s_hat,   n = ||e||^2 / N_s

x is the percept when there is an observation (e is a novelty signal) and PFC's cue otherwise
(e ~ 0 means the imagined position holds the cued item). W_sh is a fast weight (fastweights.py).
The context input to CA1 is reserved for b1 and not implemented.
"""

from __future__ import annotations

import torch


def compare(s_hat: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """e = x - s_hat (B, N_s) and n = ||e||^2 / N_s (B,)."""
    e = x - s_hat
    return e, (e * e).sum(dim=-1) / e.shape[-1]
