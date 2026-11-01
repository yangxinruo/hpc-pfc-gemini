"""Sensory layer S (spec 3.1): superficial layer in, deep layer out.

    x_perc = m E[o]          what is seen this step (m = 1 with an observation)
    x_cue  = E^T c           the item PFC cues (c is a one-hot over the V + 3 rows)
    x_rec  = clean(s_hat)    what HPC sends back;  clean(x) = sum_j softmax_j(beta_s E_j . x) E_j

E (V + 3 rows: the objects, then BEGIN, END, FLOOR) is fixed, random +-1/sqrt(N_s) by default.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def special_tokens(n_items: int) -> dict[str, int]:
    """Row indices of the three markers in E."""
    return {"BEGIN": n_items, "END": n_items + 1, "FLOOR": n_items + 2}


class Cortex(nn.Module):
    def __init__(self, E: np.ndarray, beta_clean: float, dtype: torch.dtype):
        super().__init__()
        self.register_buffer("E", torch.as_tensor(E, dtype=dtype))   # (V + 3, N_s)
        self.beta_clean = float(beta_clean)

    @property
    def n_s(self) -> int:
        return self.E.shape[1]

    @property
    def n_vocab(self) -> int:
        return self.E.shape[0]

    def perc(self, obs: torch.Tensor) -> torch.Tensor:
        """x_perc (B, N_s) for item indices obs (B,); -1 means no observation (x_perc = 0)."""
        seen = (obs >= 0).unsqueeze(-1).to(self.E.dtype)
        return self.E[obs.clamp(min=0)] * seen

    def cue(self, c: torch.Tensor) -> torch.Tensor:
        """x_cue = E^T c for (straight-through) one-hot cues c (B, V + 3)."""
        return c @ self.E

    def clean(self, x: torch.Tensor) -> torch.Tensor:
        """Modern Hopfield cleanup onto the rows of E, (B, N_s)."""
        return torch.softmax(self.beta_clean * (x @ self.E.T), dim=-1) @ self.E

    def nearest(self, x: torch.Tensor) -> torch.Tensor:
        """Row of E with the largest overlap with each x (evaluation: the item a pattern decodes to)."""
        return torch.argmax(x @ self.E.T, dim=-1)
