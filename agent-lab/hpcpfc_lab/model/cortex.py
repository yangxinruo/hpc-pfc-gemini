"""Item codes (S in earlier specs, LEC in v3.5.1).

In v3.5.1 cue() embeds the deep PFC cue. step() relays it to superficial LEC independently of perception and recall.

    x_perc = m E[o]          what is seen this step (m = 1 with an observation)
    x_cue  = E^T c           the item PFC cues (c is a one-hot over the V + 3 rows)
    x_rec  = clean(s_hat)    what HPC sends back;  clean(x) = sum_j softmax_j(beta_s E_j . x) E_j
                             (backward pass optionally at another beta_s: ModelConfig.beta_clean_bwd)

E (V + 3 rows: the objects, then BEGIN, END, FLOOR) is fixed, random +-1/sqrt(N_s) by default.

Every method takes an optional per-episode embedding E_ep (B, V + 3, N_s) in place of the fixed E (variant
resample_items, M2b: each episode draws fresh object rows, so objects have no identity across episodes).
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

    def perc(self, obs: torch.Tensor, E_ep: torch.Tensor | None = None) -> torch.Tensor:
        """x_perc (B, N_s) for item indices obs (B,); -1 means no observation (x_perc = 0)."""
        seen = (obs >= 0).unsqueeze(-1).to(self.E.dtype)
        idx = obs.clamp(min=0)
        if E_ep is None:
            return self.E[idx] * seen
        return E_ep[torch.arange(len(idx), device=idx.device), idx] * seen

    def cue(self, c: torch.Tensor, E_ep: torch.Tensor | None = None) -> torch.Tensor:
        """x_cue = E^T c for (straight-through) one-hot cues c (B, V + 3)."""
        return c @ self.E if E_ep is None else torch.einsum("bv,bvn->bn", c, E_ep)

    def overlaps(self, x: torch.Tensor, E_ep: torch.Tensor | None = None) -> torch.Tensor:
        """E_j . x for every row j, (B, V + 3)."""
        return x @ self.E.T if E_ep is None else torch.einsum("bn,bvn->bv", x, E_ep)

    def clean(self, x: torch.Tensor, E_ep: torch.Tensor | None = None, beta_bwd: float | None = None) -> torch.Tensor:
        """Modern Hopfield cleanup onto the rows of E, (B, N_s). beta_bwd (not None): the forward value is unchanged,
        the backward pass is the gradient of the cleanup at inverse temperature beta_bwd (a surrogate gradient)."""
        out = self._soft_clean(x, E_ep, self.beta_clean)
        if beta_bwd is None:
            return out
        soft = self._soft_clean(x, E_ep, float(beta_bwd))
        return out.detach() + (soft - soft.detach())   # exactly the beta_clean value in the forward pass

    def _soft_clean(self, x: torch.Tensor, E_ep: torch.Tensor | None, beta: float) -> torch.Tensor:
        w = torch.softmax(beta * self.overlaps(x, E_ep), dim=-1)
        return w @ self.E if E_ep is None else torch.einsum("bv,bvn->bn", w, E_ep)

    def cleanup(self, x_hat: torch.Tensor, mode: str = "soft", beta: float = 50.0,
                E_ep: torch.Tensor | None = None, vocab_mask: torch.Tensor | None = None,
                eps: float = 1e-12) -> torch.Tensor:
        """Unit direction of x_hat after optional vocabulary cleanup (model spec v3.5 section 2.7).

        mode: "off" (x_hat / (|x_hat| + eps)), "soft" (unit(E^T softmax(beta cos(E_j, x_hat)))),
              or "argmax" (unit(E[argmax_j cos(E_j, x_hat)])).
        vocab_mask: optional (V + 3,) or (B, V + 3) bool mask restricting cleanup to a subset of rows of E.
        """
        s = torch.sqrt((x_hat * x_hat).sum(dim=-1, keepdim=True) + eps * eps)
        if mode == "off":
            return x_hat / (s + eps)
        E_mat = self.E if E_ep is None else E_ep
        E_norm = torch.sqrt((E_mat * E_mat).sum(dim=-1) + eps * eps)
        if E_ep is None:
            E_norm = E_norm.unsqueeze(0)
        cos_sim = self.overlaps(x_hat, E_ep) / (E_norm * s + eps)
        if vocab_mask is not None:
            m = vocab_mask.bool()
            if m.dim() == 1:
                m = m.unsqueeze(0).expand_as(cos_sim)
            has_any = m.any(dim=-1, keepdim=True)
            eff = torch.where(has_any, m, torch.ones_like(m))
            cos_sim = torch.where(eff, cos_sim, torch.full_like(cos_sim, float("-inf")))
        if mode == "soft":
            q = torch.softmax(beta * cos_sim, dim=-1)
            raw = q @ self.E if E_ep is None else torch.einsum("bv,bvn->bn", q, E_ep)
        elif mode == "argmax":
            idx = cos_sim.argmax(dim=-1)
            raw = self.E[idx] if E_ep is None else E_ep[torch.arange(len(idx), device=idx.device), idx]
        else:
            raise ValueError(f"unknown cleanup mode {mode!r}; expected 'off', 'soft', or 'argmax'")
        return raw / torch.sqrt((raw * raw).sum(dim=-1, keepdim=True) + eps * eps)

    def nearest(self, x: torch.Tensor, E_ep: torch.Tensor | None = None) -> torch.Tensor:
        """Row of E with the largest overlap with each x (evaluation: the item a pattern decodes to)."""
        return torch.argmax(self.overlaps(x, E_ep), dim=-1)
