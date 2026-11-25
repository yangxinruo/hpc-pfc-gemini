"""A Differentiable Neural Computer (Graves et al. 2016, Nature 538:471, "Methods") as a baseline: an LSTM controller
with a learned external memory of N slots of W numbers, one write head and R read heads.

Written from the paper's equations (the order of the updates and the epsilon in the allocation follow DeepMind's
reference implementation, github.com/deepmind/dnc, addressing.py, Apache-2.0; no code copied). Per step t:

    controller   (h_t, c_t) = LSTM([x_t, r_{t-1}], (h_{t-1}, c_{t-1}));  xi_t = W_xi h_t  (the interface)
    interface    read keys k_r (R x W), read strengths beta_r = oneplus (R), write key k_w (W), write strength
                 beta_w = oneplus, erase e = sigmoid (W), write vector v (W), free gates f = sigmoid (R),
                 allocation gate g_a = sigmoid, write gate g_w = sigmoid, read modes pi = softmax over
                 (backward, content, forward) per read head (3 R).   oneplus(z) = 1 + softplus(z)
    usage        psi = prod_i (1 - f_i w_r,i(t-1));  u_t = (u + w_w(t-1) - u * w_w(t-1)) * psi
    allocation   slots sorted by usage, phi: a[phi_j] = (1 - u[phi_j]) prod_{i<j} u[phi_i]
    write        c_w = C(M_{t-1}, k_w, beta_w);  w_w = g_w (g_a a + (1 - g_a) c_w)
                 M_t = M_{t-1} * (1 - w_w e^T) + w_w v^T
    links        L_t[i, j] = (1 - w_w[i] - w_w[j]) L_{t-1}[i, j] + w_w[i] p_{t-1}[j], L_t[i, i] = 0
                 p_t = (1 - sum_i w_w[i]) p_{t-1} + w_w
    read         forward f_i = L_t w_r,i(t-1), backward b_i = L_t^T w_r,i(t-1), content c_i = C(M_t, k_r,i, beta_r,i)
                 w_r,i = pi_i[0] b_i + pi_i[1] c_i + pi_i[2] f_i;  r_i = M_t^T w_r,i
    output       y_t = TiedAnswerHead([h_t, r_t])
    C(M, k, beta)[j] = softmax_j(beta cos(k, M_j))

Everything starts at 0 (memory, usage, precedence, links, weights, reads, controller state). No weight depends on the
number of slots N, so N can change between training and evaluation (as CA1's cell count does: 16 and 32).

Why a DNC (user 2026-11-18): its temporal links record the order of the writes, which is what saying the route
forward or backward (A1, A5) needs; content addressing is a jump to a cue. It has nothing that places a write in space:
B0 and B2 need it to compute the positions from the moves itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from hpcpfc_lab.baselines.inputs import TiedAnswerHead

EPS = 1e-6


@dataclass
class Interface:
    """One step's interface, after the nonlinearities. Shapes: (B, R, W), (B, R), (B, W), (B,), (B, W), (B, W),
    (B, R), (B,), (B,), (B, R, 3)."""

    read_keys: torch.Tensor
    read_strengths: torch.Tensor
    write_key: torch.Tensor
    write_strength: torch.Tensor
    erase: torch.Tensor
    write_vector: torch.Tensor
    free_gates: torch.Tensor
    alloc_gate: torch.Tensor
    write_gate: torch.Tensor
    read_modes: torch.Tensor


def interface_size(n_reads: int, word: int) -> int:
    return n_reads * word + 3 * word + 5 * n_reads + 3


def parse_interface(xi: torch.Tensor, n_reads: int, word: int) -> Interface:
    """The raw interface vector (B, interface_size) -> Interface (module docstring)."""
    B, R, W = xi.shape[0], n_reads, word
    sizes = [R * W, R, W, 1, W, W, R, 1, 1, 3 * R]
    kr, br, kw, bw, e, v, f, ga, gw, pi = torch.split(xi, sizes, dim=-1)
    oneplus = lambda z: 1.0 + F.softplus(z)
    return Interface(read_keys=kr.view(B, R, W), read_strengths=oneplus(br), write_key=kw,
                     write_strength=oneplus(bw).squeeze(-1), erase=torch.sigmoid(e), write_vector=v,
                     free_gates=torch.sigmoid(f), alloc_gate=torch.sigmoid(ga).squeeze(-1),
                     write_gate=torch.sigmoid(gw).squeeze(-1), read_modes=torch.softmax(pi.view(B, R, 3), dim=-1))


def content_weights(M: torch.Tensor, keys: torch.Tensor, strengths: torch.Tensor) -> torch.Tensor:
    """C(M, k, beta): M (B, N, W), keys (B, K, W), strengths (B, K) -> (B, K, N)."""
    dot = torch.einsum("bkw,bnw->bkn", keys, M)
    norm = keys.norm(dim=-1)[:, :, None] * M.norm(dim=-1)[:, None, :]
    return torch.softmax(strengths[..., None] * dot / (norm + EPS), dim=-1)


def allocation_weights(usage: torch.Tensor) -> torch.Tensor:
    """a (B, N) from the usage (B, N): the free slots, least used first."""
    u = EPS + (1.0 - EPS) * usage
    su, idx = torch.sort(u, dim=-1)
    excl = torch.cumprod(torch.cat([torch.ones_like(su[:, :1]), su[:, :-1]], dim=-1), dim=-1)
    return torch.zeros_like(u).scatter(-1, idx, (1.0 - su) * excl)


def init_memory(B: int, n_slots: int, n_reads: int, word: int, dtype=torch.float32, device=None) -> dict:
    z = lambda *s: torch.zeros(*s, dtype=dtype, device=device)
    return {"M": z(B, n_slots, word), "usage": z(B, n_slots), "precedence": z(B, n_slots),
            "links": z(B, n_slots, n_slots), "w_read": z(B, n_reads, n_slots), "w_write": z(B, n_slots),
            "reads": z(B, n_reads, word)}


def memory_step(mem: dict, it: Interface) -> dict:
    """One step of the memory (module docstring) from the state of step t - 1; returns the state of step t."""
    M, u, p, Lk, w_r_prev, w_w_prev = (mem[k] for k in ("M", "usage", "precedence", "links", "w_read", "w_write"))
    psi = torch.prod(1.0 - it.free_gates[..., None] * w_r_prev, dim=1)
    u = (u + w_w_prev - u * w_w_prev) * psi
    a = allocation_weights(u)
    c_w = content_weights(M, it.write_key[:, None, :], it.write_strength[:, None])[:, 0]
    w_w = it.write_gate[:, None] * (it.alloc_gate[:, None] * a + (1.0 - it.alloc_gate[:, None]) * c_w)
    M = M * (1.0 - w_w[:, :, None] * it.erase[:, None, :]) + w_w[:, :, None] * it.write_vector[:, None, :]
    N = M.shape[1]
    Lk = (1.0 - w_w[:, :, None] - w_w[:, None, :]) * Lk + w_w[:, :, None] * p[:, None, :]
    Lk = Lk * (1.0 - torch.eye(N, dtype=Lk.dtype, device=Lk.device))
    p = (1.0 - w_w.sum(dim=-1, keepdim=True)) * p + w_w
    fwd = torch.einsum("bij,brj->bri", Lk, w_r_prev)
    bwd = torch.einsum("bji,brj->bri", Lk, w_r_prev)
    c_r = content_weights(M, it.read_keys, it.read_strengths)
    pi = it.read_modes
    w_r = pi[..., 0:1] * bwd + pi[..., 1:2] * c_r + pi[..., 2:3] * fwd
    reads = torch.einsum("brn,bnw->brw", w_r, M)
    return {"M": M, "usage": u, "precedence": p, "links": Lk, "w_read": w_r, "w_write": w_w, "reads": reads}


class DNC(nn.Module):
    """forward(x (T, B, d_in), E (B, V + 3, N_s), n_slots=None) -> answer logits (T, B, V + 3)."""

    def __init__(self, d_in: int, n_s: int, n_hidden: int = 56, n_reads: int = 1, word: int = 128,
                 n_slots: int = 16, head_beta: float = 1.0, dtype=torch.float32):
        super().__init__()
        self.n_hidden, self.n_reads, self.word, self.n_slots = n_hidden, n_reads, word, n_slots
        self.controller = nn.LSTMCell(d_in + n_reads * word, n_hidden, dtype=dtype)
        self.iface = nn.Linear(n_hidden, interface_size(n_reads, word), dtype=dtype)
        self.head = TiedAnswerHead(n_hidden + n_reads * word, n_s, head_beta, dtype)

    def hidden(self, x: torch.Tensor, n_slots: int | None = None, trace: list | None = None) -> torch.Tensor:
        """[h_t, r_t] for every step (T, B, n_hidden + R W). trace: if a list, each step's memory state is appended."""
        T, B, _ = x.shape
        N = self.n_slots if n_slots is None else int(n_slots)
        mem = init_memory(B, N, self.n_reads, self.word, x.dtype, x.device)
        h = x.new_zeros(B, self.n_hidden)
        c = x.new_zeros(B, self.n_hidden)
        out = []
        for t in range(T):
            h, c = self.controller(torch.cat([x[t], mem["reads"].flatten(1)], dim=-1), (h, c))
            mem = memory_step(mem, parse_interface(self.iface(h), self.n_reads, self.word))
            out.append(torch.cat([h, mem["reads"].flatten(1)], dim=-1))
            if trace is not None:
                trace.append({k: v.detach() for k, v in mem.items()})
        return torch.stack(out)

    def forward(self, x: torch.Tensor, E: torch.Tensor, n_slots: int | None = None) -> torch.Tensor:
        return self.head(self.hidden(x, n_slots), E)
