"""CA3: the address h = relu(W_hg g - theta), driven by MEC only (spec 3.3), and the scaffold
input back to MEC, u = W_gh h (spec 3.2, the jump).

W_hg is Vector-HaSH's W_pg and W_gh its W_gp (Hebbian over all scaffold states); both are fixed
buffers drawn by build.py with the numpy hpc.scaffold code.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class CA3(nn.Module):
    def __init__(self, W_hg: np.ndarray, W_gh: np.ndarray, theta: float, dtype: torch.dtype):
        super().__init__()
        self.register_buffer("W_hg", torch.as_tensor(W_hg, dtype=dtype))   # (N_h, N_g)
        self.register_buffer("W_gh", torch.as_tensor(W_gh, dtype=dtype))   # (N_g, N_h)
        self.theta = float(theta)

    @property
    def n_h(self) -> int:
        return self.W_hg.shape[0]

    def address(self, g: torch.Tensor) -> torch.Tensor:
        """h = relu(W_hg g - theta), (B, N_h)."""
        return torch.relu(g @ self.W_hg.T - self.theta)

    def grid_input(self, h: torch.Tensor) -> torch.Tensor:
        """u = W_gh h, (B, N_g); MEC takes the per-module winner."""
        return h @ self.W_gh.T
