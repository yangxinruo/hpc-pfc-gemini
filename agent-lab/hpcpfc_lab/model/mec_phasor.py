"""v2.0 MEC: a continuous hexagonal phasor grid (docs/PLAN.md "v2.0 探索线"; decisions 2026-11-08).

Each module of period lambda has three plane waves along 0, 60 and 120 degrees with wave number
omega = 4 pi / (sqrt(3) lambda), and a random phase offset per (module, direction). The state holds one
(cos phi, sin phi) pair per wave, interleaved (module-major, then direction): 6 numbers per module, 30 for the
default periods (8, 11.3, 16, 22.6, 32).

    phi_j(x) = K_j . x + offset_j                     K_j = omega_m (cos a_k, sin a_k)
    real move v:      each pair rotates by K_j . v     (exact: g stays the code of a position)
    command p:        g_move = (sum_k p_k) R(sum_k p_k v_k) g   over the 5 moves (the moves mix in velocity space)
    jump:             each (cos, sin) pair of u = W_gh h is normalized onto the unit circle

Space is the side x side square of the plane (0 <= x, y < side; the same 3600 lattice points as v1.2's 60 x 60
torus), not a torus: the periods are not integers, so the code does not close on a torus. encode() accepts any real
position; decode() returns the nearest lattice point of the square (largest g . g_lattice, all codes having the same
norm). The flat layout of lattice points is GridCode's, x * side + y.

The one-hot MEC (model.mec.MEC) has the same interface used by step(): encode, decode, shift, move, jump, n_g and
lattice. Things that only the one-hot code has (GridCode at .grid, all_shifts, the per-module WTA, torus wrap-around)
are absent here on purpose, so code that relies on them fails loudly with the phasor MEC.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.model.mec import MOVES

DIRECTIONS = (0.0, np.pi / 3, 2 * np.pi / 3)


def wave_vectors(periods) -> np.ndarray:
    """K (n_pairs, 2): omega_m (cos a_k, sin a_k) for each module m and direction a_k (module-major)."""
    rows = []
    for lam in periods:
        omega = 4 * np.pi / (np.sqrt(3) * float(lam))
        rows += [omega * np.array([np.cos(a), np.sin(a)]) for a in DIRECTIONS]
    return np.array(rows)


def phasor_code(pos, K: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Codes (n, 2 n_pairs) of positions pos (n, 2) in numpy: [cos phi_0, sin phi_0, cos phi_1, ...]."""
    phi = np.asarray(pos, dtype=np.float64).reshape(-1, 2) @ K.T + offset.reshape(-1)
    return np.stack([np.cos(phi), np.sin(phi)], axis=-1).reshape(len(phi), -1)


class PlaneLattice:
    """The side x side lattice points of the square (no wrap-around); flat index x * side + y as GridCode's."""

    def __init__(self, side: int):
        self.side = int(side)
        self.n_pos = self.side ** 2

    def __repr__(self):
        return f"PlaneLattice(side={self.side})"

    def contains(self, pos) -> np.ndarray:
        p = np.asarray(pos).reshape(-1, 2)
        return np.all((p >= 0) & (p < self.side), axis=1)

    def flatten(self, pos) -> np.ndarray:
        p = np.asarray(pos).reshape(-1, 2)
        if not np.all(self.contains(p)) or not np.issubdtype(p.dtype, np.integer):
            raise ValueError("flatten takes integer positions inside the square (the plane does not wrap)")
        return p[:, 0] * self.side + p[:, 1]

    def unflatten(self, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        return np.stack([idx // self.side, idx % self.side], axis=1)

    def all_positions(self) -> np.ndarray:
        return self.unflatten(np.arange(self.n_pos))


class PhasorMEC(nn.Module):
    """Hexagonal phasor grid with exact rotations for moves and pairwise normalization for jumps (fixed buffers)."""

    def __init__(self, periods, offsets: np.ndarray, side: int, dtype: torch.dtype, eps: float = 1e-12):
        super().__init__()
        self.periods = tuple(float(p) for p in periods)
        self.lattice = PlaneLattice(side)
        self.eps = float(eps)
        K = wave_vectors(self.periods)
        offsets = np.asarray(offsets, dtype=np.float64).reshape(-1)
        if offsets.shape != (len(K),):
            raise ValueError(f"need one offset per (module, direction), {len(K)}, got {offsets.shape}")
        self.register_buffer("K", torch.as_tensor(K, dtype=dtype))                    # (n_pairs, 2)
        self.register_buffer("offset", torch.as_tensor(offsets, dtype=dtype))         # (n_pairs,)
        self.register_buffer("velocities", torch.as_tensor(np.asarray(MOVES, dtype=np.float64), dtype=dtype))
        # computed as move() computes it, so a one-hot command and a real move give the same bits
        move_angle = self.velocities @ self.K.T                                       # (N_MOVES, n_pairs)
        self.register_buffer("move_cos", torch.cos(move_angle))
        self.register_buffer("move_sin", torch.sin(move_angle))
        self.register_buffer("codebook", torch.as_tensor(
            phasor_code(self.lattice.all_positions(), K, offsets), dtype=dtype))     # (n_pos, N_g)

    @property
    def n_pairs(self) -> int:
        return self.K.shape[0]

    @property
    def n_g(self) -> int:
        return 2 * self.n_pairs

    def encode(self, pos) -> torch.Tensor:
        """Codes (B, N_g) of real positions (B, 2) of the plane."""
        p = torch.as_tensor(np.asarray(pos, dtype=np.float64).reshape(-1, 2), dtype=self.K.dtype, device=self.K.device)
        phi = p @ self.K.T + self.offset
        return torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1).flatten(1)

    def decode(self, g: torch.Tensor) -> np.ndarray:
        """Flat index (B,) of the lattice point of the square whose code is nearest to g (B, N_g)."""
        return torch.argmax(g.detach() @ self.codebook.T, dim=1).cpu().numpy()

    @staticmethod
    def rotate(g: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Rotate each (cos, sin) pair of g (B, N_g) by the angle whose cosine / sine are cos, sin (B, n_pairs)."""
        a, b = g[:, 0::2], g[:, 1::2]
        return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(1)

    def shift(self, g: torch.Tensor, move: torch.Tensor) -> torch.Tensor:
        """Real move: rotate g[b] by K . MOVES[move[b]] (precomputed, exact)."""
        return self.rotate(g, self.move_cos[move], self.move_sin[move])

    def move(self, g: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Commanded move from weights p (B, N_MOVES): (sum_k p_k) R(sum_k p_k v_k) g. For a one-hot p this equals
        shift(); for a soft p the moves mix in velocity space, and the rotation is smooth in p."""
        angle = (p @ self.velocities) @ self.K.T                                     # (B, n_pairs)
        return p.sum(dim=-1, keepdim=True) * self.rotate(g, torch.cos(angle), torch.sin(angle))

    def displace(self, g: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """g (B, N_g) moved by real displacements d (B, 2) in cells: each pair rotates by K . d. Used for
        path-integration noise given by a check (StepInput.drift); the model itself has no noise."""
        angle = d.to(g.dtype) @ self.K.T                                             # (B, n_pairs)
        return self.rotate(g, torch.cos(angle), torch.sin(angle))

    def jump(self, u: torch.Tensor, beta: float | None = None, relaxed: bool = False) -> torch.Tensor:
        """Jump destination from the scaffold input u = W_gh h (B, N_g): each (cos, sin) pair normalized onto the
        unit circle (a pair of norm below eps stays near 0). Smooth, so beta and relaxed (the one-hot WTA's) are
        not used."""
        pairs = u.unflatten(1, (self.n_pairs, 2))
        norm = torch.sqrt(torch.clamp((pairs * pairs).sum(dim=-1, keepdim=True), min=self.eps ** 2))
        return (pairs / norm).flatten(1)
