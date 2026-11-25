"""A causal Transformer baseline: on every step it attends to the inputs of every earlier step of the episode and its
own, so its memory is the whole input history (unbounded by construction).

    h_0     = W_in x_t (+ PE(t) for pos = "sinusoidal")
    h_{l+1} = h_l + Attn(LN(h_l));  h_{l+1} <- h_{l+1} + FF(LN(h_{l+1}))      pre-LN blocks, causal mask
    y_t     = TiedAnswerHead(LN(h_L))

Position codes (they decide how the network meets steps later than any it was trained on; user 2026-11-18: run both):
    "sinusoidal"   the fixed sines and cosines of Vaswani et al. 2017 of the step index t, added to the input
    "rope"         rotary position code (Su et al. 2021) on the queries and keys of every head: attention scores
                   depend on the distance between two steps only

Step t is the episode's own step index (episodes are left-aligned and start at t = 0, tasks.route_mixed). Padding
at the end of shorter episodes cannot reach their earlier steps through the causal mask.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from hpcpfc_lab.baselines.inputs import TiedAnswerHead

POSITIONS = ("sinusoidal", "rope")


def sinusoidal(T: int, d: int, base: float = 10000.0, dtype=torch.float32) -> torch.Tensor:
    """(T, d) position code of Vaswani et al. 2017: sin on the even dimensions, cos on the odd ones."""
    pos = torch.arange(T, dtype=torch.float64)[:, None]
    freq = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    pe = torch.zeros(T, d, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq[:d // 2])
    return pe.to(dtype)


def rope_angles(T: int, d_head: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin (T, d_head / 2) of the rotary code: pair i of a head rotates by t * base^(-2i / d_head)."""
    freq = base ** (-torch.arange(0, d_head, 2, dtype=torch.float64) / d_head)
    ang = torch.arange(T, dtype=torch.float64)[:, None] * freq[None, :]
    return torch.cos(ang), torch.sin(ang)


def apply_rope(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the pairs (2i, 2i + 1) of q (..., T, d_head) by the angles of each step."""
    q1, q2 = q[..., 0::2], q[..., 1::2]
    cos, sin = cos.to(q.dtype), sin.to(q.dtype)
    out = torch.empty_like(q)
    out[..., 0::2] = q1 * cos - q2 * sin
    out[..., 1::2] = q1 * sin + q2 * cos
    return out


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int, d_ff: int, rope: bool, dtype=torch.float32):
        super().__init__()
        if d % n_heads or (d // n_heads) % 2:
            raise ValueError(f"d_model {d} must split into {n_heads} heads of an even size")
        self.n_heads, self.rope = n_heads, rope
        self.ln1 = nn.LayerNorm(d, dtype=dtype)
        self.qkv = nn.Linear(d, 3 * d, dtype=dtype)
        self.proj = nn.Linear(d, d, dtype=dtype)
        self.ln2 = nn.LayerNorm(d, dtype=dtype)
        self.ff = nn.Sequential(nn.Linear(d, d_ff, dtype=dtype), nn.GELU(), nn.Linear(d_ff, d, dtype=dtype))

    def forward(self, h: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None) -> torch.Tensor:
        """h (B, T, d)."""
        B, T, d = h.shape
        H = self.n_heads
        q, k, v = self.qkv(self.ln1(h)).view(B, T, 3, H, d // H).permute(2, 0, 3, 1, 4)     # each (B, H, T, d_h)
        if self.rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.proj(a.transpose(1, 2).reshape(B, T, d))
        return h + self.ff(self.ln2(h))


class CausalTransformer(nn.Module):
    """forward(x (T, B, d_in), E (B, V + 3, N_s)) -> answer logits (T, B, V + 3)."""

    def __init__(self, d_in: int, n_s: int, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, d_ff: int = 256,
                 pos: str = "rope", pos_base: float = 10000.0, head_beta: float = 1.0, dtype=torch.float32):
        super().__init__()
        if pos not in POSITIONS:
            raise ValueError(f"unknown position code {pos!r}; expected one of {POSITIONS}")
        self.pos, self.pos_base, self.d_model, self.n_heads = pos, float(pos_base), d_model, n_heads
        self.inp = nn.Linear(d_in, d_model, dtype=dtype)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, d_ff, pos == "rope", dtype) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model, dtype=dtype)
        self.head = TiedAnswerHead(d_model, n_s, head_beta, dtype)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        """The last layer's output (T, B, d_model), after the final LayerNorm."""
        T = x.shape[0]
        h = self.inp(x).transpose(0, 1)                                                   # (B, T, d)
        cos = sin = None
        if self.pos == "sinusoidal":
            h = h + sinusoidal(T, self.d_model, self.pos_base, h.dtype).to(h.device)
        else:
            cos, sin = rope_angles(T, self.d_model // self.n_heads, self.pos_base)
            cos, sin = cos.to(h.device), sin.to(h.device)
        for blk in self.blocks:
            h = blk(h, cos, sin)
        return self.ln(h).transpose(0, 1)

    def forward(self, x: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(x), E)


def n_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

