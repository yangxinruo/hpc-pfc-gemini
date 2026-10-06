"""Trained PFC (torch): a rate RNN that drives HPC (pfc.bridge) and answers
(docs/decisions.md, 2026-10-03, "训练的 PFC 怎样发指令、怎样训练").

    z_t          = [s_hat_t; e_t]                  CA1 output, 2 Ns
    readback_t   = V^T z_t                         rank r; V learned (main) or fixed random
                 = z_t                             "full": no bottleneck
    h_t          = cell(h_{t-1}, [cue_t; readback_t])        GRU or vanilla (tanh)
    velocity     = W_v h_t + b_v                   logits over the unit moves and stay (bridge.action_moves)
    answer       = W_a h_t + b_a                   logits over the item vocabulary (K); none when n_answers = 0
    content      = U_c V_c^T src                   s~, what PFC places in LEC (Ns); optional, see below
    query        = U_q V_q^T h_t                   the query of the I-query condition (pfc.query); optional, see below

The cell's input weights on the readback play the role of U in PLAN's U V^T [s_hat; e], so the
channel HPC -> PFC has rank r. With "full" the input weights act on z directly; their rank can reach
the number of their rows (3H for the GRU, H for vanilla), so full equals rank >= 3H (GRU) / H (vanilla).
The velocity readout is full rank (at most 5 actions); the first form has nothing to sweep there.

Initialisation: V ~ N(0, 1 / (2 Ns)) as interface.Readback.random, so each component of V^T z has
unit variance for a +-1 pattern; the cell's input weights ~ N(0, 1 / n_inputs), so the input drive
starts at unit variance in every condition (full included); readback_init_gain scales the weights on
the readback part. Everything else: torch defaults.

The cell's input weights are two parameters, on the cue (w_cue) and on the readback (w_rb), so that
the weights acting on the 2 Ns-dimensional CA1 output directly (readback_params: V when learned, or
w_rb with the full readback) can get their own learning rate (t1_rnn.TrainParams.lr_readback).

Content channel PFC -> LEC (T1 second form, variant 2; t1_seek), off by default (content_rank 0). The source
is the RNN state h (content_source "state", variant 2A: the goal is part of the cell's cue) or the goal's
one-hot over the vocabulary (content_source "goal", variant 2B: the cell never sees the goal). Rank r: s~ =
U_c V_c^T src, V_c ~ N(0, 1 / n_src) for the state and N(0, 1) for the one-hot (unit-variance projections),
U_c = 0; full (content_rank None): s~ = W_c src with W_c = 0, a map without a bottleneck (its rank is at
most n_src: H from the state, K from the goal). So s~ = 0 at the start of training (x = 0, as the first
form). No bias. The content weights are created after every other parameter, so the other initial weights
do not depend on the content channel.

Query channel PFC -> HPC of the I-query condition (t1_query; pfc.query), off by default (query_rank 0): q = U_q V_q^T h
(rank r) or W_q h (full, query_rank None; rank <= min(H, n_query)), n_query the dimension of the memory's keys.
V_q ~ N(0, 1 / H), U_q = 0 (W_q = 0): q = 0 at the start of training, a uniform attention over the memory. No bias.
Created after the content weights, so nothing else depends on it. n_actions = 0: no velocity head (the I-query PFC
does not move MEC).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

CELLS = ("gru", "vanilla")
READBACK_V = ("learned", "random")
CONTENT_SOURCES = ("state", "goal")


@dataclass(frozen=True)
class PFCParams:
    """cell: "gru" or "vanilla"; hidden: H; readback_rank: r, or None for the full readback;
    readback_v: "learned" (V trained with the rest) or "random" (V fixed at its random init);
    readback_init_gain: scales the initial input weights on the readback (1: unit-variance drive);
    content_rank: rank of the content channel PFC -> LEC: 0 none, None full, r >= 1 low rank;
    content_source: "state" (from h) or "goal" (from the goal's one-hot), see the module docstring;
    query_rank: rank of the query channel of the I-query condition: 0 none, None full, r >= 1 low rank."""

    cell: str = "gru"
    hidden: int = 128
    readback_rank: int | None = None
    readback_v: str = "learned"
    readback_init_gain: float = 1.0
    content_rank: int | None = 0
    content_source: str = "state"
    query_rank: int | None = 0

    def __post_init__(self):
        if self.cell not in CELLS:
            raise ValueError(f"unknown cell {self.cell!r}; expected one of {CELLS}")
        if self.readback_v not in READBACK_V:
            raise ValueError(f"unknown readback_v {self.readback_v!r}; expected one of {READBACK_V}")
        if self.readback_rank is not None and self.readback_rank < 1:
            raise ValueError(f"readback_rank must be >= 1 or None (full), got {self.readback_rank}")
        if self.content_rank is not None and self.content_rank < 0:
            raise ValueError(f"content_rank must be >= 0 (0: none) or None (full), got {self.content_rank}")
        if self.content_source not in CONTENT_SOURCES:
            raise ValueError(f"unknown content_source {self.content_source!r}; expected one of {CONTENT_SOURCES}")
        if self.query_rank is not None and self.query_rank < 0:
            raise ValueError(f"query_rank must be >= 0 (0: none) or None (full), got {self.query_rank}")

    @property
    def readback_name(self) -> str:
        return "full" if self.readback_rank is None else f"r{self.readback_rank}_{self.readback_v}"

    @property
    def content_name(self) -> str:
        return "cfull" if self.content_rank is None else f"c{self.content_rank}"

    @property
    def has_content(self) -> bool:
        return self.content_rank != 0

    @property
    def query_name(self) -> str:
        return "qfull" if self.query_rank is None else f"q{self.query_rank}"

    @property
    def has_query(self) -> bool:
        return self.query_rank != 0


class SplitCell(nn.Module):
    """GRU or vanilla (tanh) cell whose input weights are split into the cue part and the readback part.
    The equations are those of torch's nn.GRUCell / nn.RNNCell (tests compare them):
        GRU      r = sig(W_ir x + b_ir + W_hr h + b_hr),  z = sig(W_iz x + b_iz + W_hz h + b_hz),
                 n = tanh(W_in x + b_in + r * (W_hn h + b_hn)),  h' = (1 - z) n + z h
        vanilla  h' = tanh(W_i x + b_i + W_h h + b_h)
    with W_i x = w_cue cue + w_rb readback. Initialised from a torch cell of the same size (the same
    random draws), then input weights ~ N(0, 1 / n_inputs), the readback part scaled by rb_gain."""

    def __init__(self, kind: str, n_cue: int, n_rb: int, hidden: int, rb_gain: float = 1.0):
        super().__init__()
        self.kind = kind
        n_in = n_cue + n_rb
        ref = nn.GRUCell(n_in, hidden) if kind == "gru" else nn.RNNCell(n_in, hidden, nonlinearity="tanh")
        with torch.no_grad():
            ref.weight_ih.normal_(0.0, n_in**-0.5)
            ref.weight_ih[:, n_cue:] *= rb_gain
        self.w_cue = nn.Parameter(ref.weight_ih[:, :n_cue].detach().clone())
        self.w_rb = nn.Parameter(ref.weight_ih[:, n_cue:].detach().clone())
        self.w_hh = nn.Parameter(ref.weight_hh.detach().clone())
        self.b_ih = nn.Parameter(ref.bias_ih.detach().clone())
        self.b_hh = nn.Parameter(ref.bias_hh.detach().clone())

    def forward(self, cue: torch.Tensor, rb: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gi = F.linear(cue, self.w_cue, self.b_ih) + F.linear(rb, self.w_rb)
        gh = F.linear(h, self.w_hh, self.b_hh)
        if self.kind == "vanilla":
            return torch.tanh(gi + gh)
        i_r, i_z, i_n = gi.chunk(3, dim=1)
        h_r, h_z, h_n = gh.chunk(3, dim=1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1 - z) * n + z * h

    def load_torch_cell(self, weight_ih, weight_hh, bias_ih, bias_hh) -> None:
        """Copy the weights of a torch GRUCell / RNNCell (weight_ih = [w_cue | w_rb])."""
        n_cue = self.w_cue.shape[1]
        with torch.no_grad():
            self.w_cue.copy_(weight_ih[:, :n_cue])
            self.w_rb.copy_(weight_ih[:, n_cue:])
            self.w_hh.copy_(weight_hh)
            self.b_ih.copy_(bias_ih)
            self.b_hh.copy_(bias_hh)


class PFCRNN(nn.Module):
    """The interface used by the rollouts (t1_rnn.rollout, t1_seek.rollout, t1_query.rollout): init_state, step,
    velocity_logits, answer_logits, content, query. n_actions = 0: no velocity head; n_answers = 0: no answer head;
    n_goal: vocabulary size, needed by the content channel with content_source "goal"; n_query: dimension of the
    memory's keys, needed by the query channel."""

    def __init__(self, prm: PFCParams, n_cue: int, n_ca1: int, n_actions: int, n_answers: int,
                 n_goal: int | None = None, n_query: int | None = None):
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
        H = prm.hidden
        self.cell = SplitCell(prm.cell, n_cue, n_rb, H, prm.readback_init_gain)
        self.velocity_head = nn.Linear(H, n_actions) if n_actions > 0 else None
        self.answer_head = nn.Linear(H, n_answers) if n_answers > 0 else None
        self.content_W = self.content_U = self.content_V = None
        if prm.has_content:
            if prm.content_source == "goal" and not n_goal:
                raise ValueError("content_source 'goal' needs n_goal (the vocabulary size)")
            n_src, std = (H, H**-0.5) if prm.content_source == "state" else (n_goal, 1.0)
            n_sensory = n_ca1 // 2
            if prm.content_rank is None:
                self.content_W = nn.Parameter(torch.zeros(n_sensory, n_src))
            else:
                self.content_V = nn.Parameter(torch.randn(n_src, prm.content_rank) * std)
                self.content_U = nn.Parameter(torch.zeros(n_sensory, prm.content_rank))
        self.query_W = self.query_U = self.query_V = None
        if prm.has_query:
            if not n_query:
                raise ValueError("the query channel needs n_query (the dimension of the memory's keys)")
            if prm.query_rank is None:
                self.query_W = nn.Parameter(torch.zeros(n_query, H))
            else:
                self.query_V = nn.Parameter(torch.randn(H, prm.query_rank) * H**-0.5)
                self.query_U = nn.Parameter(torch.zeros(n_query, prm.query_rank))

    def init_state(self, n: int) -> torch.Tensor:
        return torch.zeros(n, self.prm.hidden, device=self.cell.w_hh.device)

    def readback(self, z: torch.Tensor) -> torch.Tensor:
        """z (n, 2 Ns) -> what enters the cell from HPC: V^T z, or z (full)."""
        return z if self.V is None else z @ self.V

    def step(self, h: torch.Tensor, cue: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.cell(cue, self.readback(z), h)

    def readback_params(self) -> list[nn.Parameter]:
        """Trainable weights acting on the CA1 output directly: V when learned, the cell's w_rb with the
        full readback; none with a fixed random V (its U, the cell's w_rb, acts on r dimensions)."""
        if isinstance(self.V, nn.Parameter):
            return [self.V]
        return [self.cell.w_rb] if self.V is None else []

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Accept checkpoints of the earlier layout (a torch cell: cell.weight_ih, ...; commits before the
        split cell) by splitting cell.weight_ih into cell.w_cue and cell.w_rb."""
        old = prefix + "cell.weight_ih"
        if old in state_dict:
            w = state_dict.pop(old)
            n_cue = self.cell.w_cue.shape[1]
            state_dict[prefix + "cell.w_cue"] = w[:, :n_cue]
            state_dict[prefix + "cell.w_rb"] = w[:, n_cue:]
            for a, b in (("weight_hh", "w_hh"), ("bias_ih", "b_ih"), ("bias_hh", "b_hh")):
                state_dict[prefix + "cell." + b] = state_dict.pop(prefix + "cell." + a)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def velocity_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.velocity_head is None:
            raise RuntimeError("this PFC has no velocity head (n_actions = 0)")
        return self.velocity_head(h)

    def answer_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.answer_head is None:
            raise RuntimeError("this PFC has no answer head (n_answers = 0)")
        return self.answer_head(h)

    def content(self, h: torch.Tensor, goal: torch.Tensor | None = None) -> torch.Tensor | None:
        """s~ (n, Ns) placed in LEC with the next command, from the state h (n, H) or the goal one-hot (n, K);
        None without a content channel."""
        if not self.prm.has_content:
            return None
        src = h if self.prm.content_source == "state" else goal
        if self.content_W is not None:
            return src @ self.content_W.T
        return (src @ self.content_V) @ self.content_U.T

    def content_params(self) -> list[nn.Parameter]:
        return [p for p in (self.content_W, self.content_U, self.content_V) if p is not None]

    def query(self, h: torch.Tensor) -> torch.Tensor:
        """The query (n, n_query) of the I-query condition from the state h (n, H)."""
        if not self.prm.has_query:
            raise RuntimeError("this PFC has no query channel (query_rank = 0)")
        if self.query_W is not None:
            return h @ self.query_W.T
        return (h @ self.query_V) @ self.query_U.T

    def query_params(self) -> list[nn.Parameter]:
        return [p for p in (self.query_W, self.query_U, self.query_V) if p is not None]

    def n_params(self) -> dict[str, int]:
        """Trainable parameters per part (the readback's V counts only when learned; cell_readback_in, the
        cell's input weights on the readback, is part of cell)."""
        count = lambda ps: int(sum(p.numel() for p in ps if p.requires_grad))
        out = {"cell": count(self.cell.parameters()), "cell_readback_in": int(self.cell.w_rb.numel()),
               "velocity_head": count(self.velocity_head.parameters()) if self.velocity_head is not None else 0,
               "answer_head": count(self.answer_head.parameters()) if self.answer_head is not None else 0,
               "readback_V": int(self.V.numel()) if isinstance(self.V, nn.Parameter) else 0,
               "content": count(self.content_params()), "query": count(self.query_params())}
        out["total"] = sum(v for k, v in out.items() if k != "cell_readback_in")
        return out
