"""Trained PFC (torch): a rate RNN that drives HPC (pfc.bridge) and answers
(docs/decisions.md, 2026-10-03, "训练的 PFC 怎样发指令、怎样训练").

    z_t          = [s_hat_t; e_t]                  CA1 output, 2 Ns
    readback_t   = V^T z_t                         rank r; V learned (main) or fixed random
                 = z_t                             "full": no bottleneck
    h_t          = cell(h_{t-1}, [cue_t; readback_t])        GRU or vanilla (tanh)
    velocity     = W_v h_t + b_v                   logits over the unit moves and stay (bridge.action_moves)
    answer       = W_a h_t + b_a                   logits over the item vocabulary (K)

The cell's input weights on the readback play the role of U in PLAN's U V^T [s_hat; e], so the
channel HPC -> PFC has rank r. With "full" the input weights act on z directly; their rank can reach
the number of their rows (3H for the GRU, H for vanilla), so full equals rank >= 3H (GRU) / H (vanilla).
The velocity readout is full rank (at most 5 actions); the first form has nothing to sweep there.

Initialisation: V ~ N(0, 1 / (2 Ns)) as interface.Readback.random, so each component of V^T z has
unit variance for a +-1 pattern; the cell's input weights ~ N(0, 1 / n_inputs), so the input drive
starts at unit variance in every condition (full included); readback_init_gain scales the weights on
the readback part. Everything else: torch defaults.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

CELLS = ("gru", "vanilla")
READBACK_V = ("learned", "random")


@dataclass(frozen=True)
class PFCParams:
    """cell: "gru" or "vanilla"; hidden: H; readback_rank: r, or None for the full readback;
    readback_v: "learned" (V trained with the rest) or "random" (V fixed at its random init);
    readback_init_gain: scales the initial input weights on the readback (1: unit-variance drive)."""

    cell: str = "gru"
    hidden: int = 128
    readback_rank: int | None = None
    readback_v: str = "learned"
    readback_init_gain: float = 1.0

    def __post_init__(self):
        if self.cell not in CELLS:
            raise ValueError(f"unknown cell {self.cell!r}; expected one of {CELLS}")
        if self.readback_v not in READBACK_V:
            raise ValueError(f"unknown readback_v {self.readback_v!r}; expected one of {READBACK_V}")
        if self.readback_rank is not None and self.readback_rank < 1:
            raise ValueError(f"readback_rank must be >= 1 or None (full), got {self.readback_rank}")

    @property
    def readback_name(self) -> str:
        return "full" if self.readback_rank is None else f"r{self.readback_rank}_{self.readback_v}"


class PFCRNN(nn.Module):
    """The interface used by the rollout (t1_rnn.rollout): init_state, step, velocity_logits, answer_logits."""

    def __init__(self, prm: PFCParams, n_cue: int, n_ca1: int, n_actions: int, n_answers: int):
        super().__init__()
        self.prm = prm
        self.n_ca1 = n_ca1
        r = prm.readback_rank
        if r is None:
            self.V = None
            n_rb = n_ca1
        else:
            V = torch.randn(n_ca1, r) / n_ca1**0.5
            if prm.readback_v == "learned":
                self.V = nn.Parameter(V)
            else:
                self.register_buffer("V", V)
            n_rb = r
        n_in = n_cue + n_rb
        H = prm.hidden
        self.cell = nn.GRUCell(n_in, H) if prm.cell == "gru" else nn.RNNCell(n_in, H, nonlinearity="tanh")
        with torch.no_grad():
            self.cell.weight_ih.normal_(0.0, n_in**-0.5)
            self.cell.weight_ih[:, n_cue:] *= prm.readback_init_gain
        self.velocity_head = nn.Linear(H, n_actions)
        self.answer_head = nn.Linear(H, n_answers)

    def init_state(self, n: int) -> torch.Tensor:
        return torch.zeros(n, self.prm.hidden, device=self.answer_head.weight.device)

    def readback(self, z: torch.Tensor) -> torch.Tensor:
        """z (n, 2 Ns) -> what enters the cell from HPC: V^T z, or z (full)."""
        return z if self.V is None else z @ self.V

    def step(self, h: torch.Tensor, cue: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.cell(torch.cat([cue, self.readback(z)], dim=1), h)

    def velocity_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.velocity_head(h)

    def answer_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.answer_head(h)

    def n_params(self) -> dict[str, int]:
        """Trainable parameters per part (the readback's V counts only when learned)."""
        count = lambda ps: int(sum(p.numel() for p in ps if p.requires_grad))
        out = {"cell": count(self.cell.parameters()), "velocity_head": count(self.velocity_head.parameters()),
               "answer_head": count(self.answer_head.parameters()),
               "readback_V": int(self.V.numel()) if isinstance(self.V, nn.Parameter) else 0}
        out["total"] = sum(out.values())
        return out
