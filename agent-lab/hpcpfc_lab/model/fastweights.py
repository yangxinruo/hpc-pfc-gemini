"""Batched fast weights: one-shot writes within an episode, cleared between episodes (spec 3.5).

Online pseudo-inverse (RLS) for input x and target y, per batch element:

    k = P x / (1 + x^T P x),   W <- W + (y - W x) k^T,   P <- P - k x^T P,   P_0 = I / delta

After writes (x_1, y_1) ... (x_L, y_L) this is exactly the ridge solution
W = Y X^T (X X^T + delta I)^{-1}, which tends to the pseudo-inverse Y X^+ as delta -> 0.
Hebbian switch: W <- W + y x^T / |x|^2 (P is not used). The normalization sets the scale only (a
single write reads back y at x); it does not reduce crosstalk (decisions 2026-11-02).

Writes return new tensors (nothing is modified in place), so a gradient can pass through them
when a later version lets PFC control writing. A write applies only where mask is True.
W and P may have batch size 1 and broadcast against a batch of reads.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FastWeight:
    W: torch.Tensor                  # (B, n_out, n_in)
    P: torch.Tensor | None = None    # (B, n_in, n_in) for RLS, None for Hebbian

    @property
    def batch(self) -> int:
        return self.W.shape[0]

    def read(self, x: torch.Tensor) -> torch.Tensor:
        """W x for inputs x (B, n_in), (B, n_out)."""
        return torch.matmul(self.W, x.unsqueeze(-1)).squeeze(-1)

    def expand(self, batch: int) -> FastWeight:
        """Views with batch size `batch` of a batch-1 fast weight (no copy)."""
        if self.batch != 1:
            raise ValueError(f"only a batch-1 fast weight can be expanded, got batch {self.batch}")
        P = None if self.P is None else self.P.expand(batch, -1, -1)
        return FastWeight(self.W.expand(batch, -1, -1), P)


def empty(batch: int, n_out: int, n_in: int, rule: str, delta: float, dtype: torch.dtype,
          device=None) -> FastWeight:
    """A cleared fast weight: W = 0, and P = I / delta for RLS."""
    W = torch.zeros(batch, n_out, n_in, dtype=dtype, device=device)
    if rule == "hebb":
        return FastWeight(W, None)
    if rule != "rls":
        raise ValueError(f"unknown write rule {rule!r}")
    P = torch.eye(n_in, dtype=dtype, device=device).expand(batch, n_in, n_in) / delta
    return FastWeight(W, P)


def write(fw: FastWeight, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> FastWeight:
    """One write of target y (B, n_out) for input x (B, n_in) where mask (B,) is True."""
    m = mask.to(x.dtype).view(-1, 1, 1)
    if fw.P is None:
        xn = x / (x * x).sum(dim=-1, keepdim=True)
        return FastWeight(fw.W + m * (y.unsqueeze(-1) * xn.unsqueeze(-2)), None)
    Px = torch.matmul(fw.P, x.unsqueeze(-1)).squeeze(-1)                  # (B, n_in); P is symmetric
    k = Px / (1.0 + (x * Px).sum(dim=-1, keepdim=True))
    err = y - fw.read(x)
    W = fw.W + m * (err.unsqueeze(-1) * k.unsqueeze(-2))
    P = fw.P - m * (k.unsqueeze(-1) * Px.unsqueeze(-2))
    return FastWeight(W, P)


def novelty(fw: FastWeight, x: torch.Tensor, delta: float) -> torch.Tensor | None:
    """Input novelty nu(x) = delta x^T P x / |x|^2 (B,) of an RLS fast weight (None for Hebbian): about the fraction
    of x outside the span of the inputs written so far (1 before any write, ~0 on a written input). For W_sh it is
    the address novelty of model spec 6.3."""
    if fw.P is None:
        return None
    xPx = torch.einsum("bi,bij,bj->b", x, fw.P, x)
    return delta * xPx / (x * x).sum(dim=-1).clamp(min=1e-12)


def ridge(X: torch.Tensor, Y: torch.Tensor, delta: float) -> torch.Tensor:
    """One-shot ridge solution Y X^T (X X^T + delta I)^{-1} = Y (X^T X + delta I)^{-1} X^T.

    X (n_in, L), Y (n_out, L); the reference for RLS with P_0 = I / delta.
    """
    L = X.shape[1]
    A = X.T @ X + delta * torch.eye(L, dtype=X.dtype, device=X.device)
    return torch.linalg.solve(A, Y.T).T @ X.T
