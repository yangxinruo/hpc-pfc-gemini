"""MEC: the 2D grid code, moved by real moves, PFC's move commands, or a jump (spec 3.2).

g is one-hot per module (periods (3, 4, 5): 9 + 16 + 25 = 50 cells), so every state is a legal
grid state and no per-step snap is needed. A move permutes the cells within each module
(the numpy hpc.path_integration.shift); a jump is a per-module winner-take-all on the scaffold
input W_gh h. The grid layout is hpcpfc_lab.hpc.grid.GridCode's (flat position x * side + y).

Backward pass of the jump WTA: softmax(beta_wta * u / scale) within each module (straight-through:
the forward value is the hard one-hot). `scale` is one constant per module, the mean winning
input over all scaffold states (ModelConfig.wta_scale), so beta_wta does not depend on the
scale of W_gh. relaxed=True uses that softmax in the forward pass too (for finite-difference checks).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.path_integration import shift_matrix

# Move indices shared by real moves and PFC's commands; command JUMP follows the moves.
MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0))
MOVE_NAMES = ("+x", "-x", "+y", "-y", "stay")
N_MOVES = len(MOVES)
STAY = 4
JUMP = 5
COMMAND_NAMES = MOVE_NAMES + ("jump",)
N_COMMANDS = len(COMMAND_NAMES)


def move_index(v) -> int:
    """Index in MOVES of a unit velocity (vx, vy) or (0, 0)."""
    return MOVES.index(tuple(int(c) for c in v))


class MEC(nn.Module):
    """Grid code with move permutations and the per-module WTA (all fixed buffers)."""

    def __init__(self, grid: GridCode, wta_scale: np.ndarray, dtype: torch.dtype):
        super().__init__()
        if grid.dim != 2:
            raise ValueError("the v1.1 MEC is 2D")
        self.grid = grid
        self.slices = grid.module_slices()
        # src[k, i] = j such that shift(g, MOVES[k])[i] = g[j] (each shift is a permutation)
        src = np.stack([np.argmax(shift_matrix(grid, v), axis=1) for v in MOVES])
        self.register_buffer("src", torch.as_tensor(src, dtype=torch.long))
        self.register_buffer("wta_scale", torch.as_tensor(wta_scale, dtype=dtype))

    @property
    def n_g(self) -> int:
        return self.grid.n_grid

    def encode(self, pos) -> torch.Tensor:
        """One-hot grid states (B, N_g) of positions (B, 2)."""
        return torch.as_tensor(self.grid.encode(pos).T.copy(), dtype=self.wta_scale.dtype,
                               device=self.wta_scale.device)

    def decode(self, g: torch.Tensor) -> np.ndarray:
        """Flat position index (B,) of grid states (B, N_g), after the per-module argmax."""
        return self.grid.decode_index(g.detach().cpu().numpy().T)

    def shift(self, g: torch.Tensor, move: torch.Tensor) -> torch.Tensor:
        """Shift each state g[b] by MOVES[move[b]]."""
        return torch.gather(g, 1, self.src[move])

    def all_shifts(self, g: torch.Tensor) -> torch.Tensor:
        """g shifted by every move, (B, N_MOVES, N_g)."""
        return g[:, self.src]

    @property
    def lattice(self) -> GridCode:
        """Positions and their flat index (shared name with the phasor MEC's PlaneLattice; the torus wraps)."""
        return self.grid

    def move(self, g: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Commanded move from weights p (B, N_MOVES): sum_k p_k shift(g, MOVES[k]) (soft commands add the shifted
        states). The phasor MEC mixes the moves in velocity space instead (model.mec_phasor)."""
        return torch.einsum("bk,bkn->bn", p, self.all_shifts(g))

    def jump(self, u: torch.Tensor, beta: float, relaxed: bool = False) -> torch.Tensor:
        """Jump destination from the scaffold input u = W_gh h: the per-module WTA."""
        return self.wta(u, beta, relaxed)

    def wta(self, u: torch.Tensor, beta: float, relaxed: bool = False) -> torch.Tensor:
        """Per-module winner-take-all of u (B, N_g): hard one-hot forward, soft backward."""
        v = beta * u / self.wta_scale
        soft = torch.cat([torch.softmax(v[:, sl], dim=1) for sl in self.slices], dim=1)
        if relaxed:
            return soft
        hard = torch.zeros_like(u)
        for sl in self.slices:
            hard[:, sl] = nn.functional.one_hot(torch.argmax(u[:, sl], dim=1), sl.stop - sl.start).to(u.dtype)
        return hard + (soft - soft.detach())   # exactly hard in the forward pass


def module_mean_winner(grid: GridCode, U: np.ndarray) -> np.ndarray:
    """Per-cell scale for the WTA softmax: each module's mean over states of its largest input.

    U is the scaffold input W_gh h for all scaffold states, shape (N_g, n_pos).
    """
    scale = np.empty(grid.n_grid)
    for sl in grid.module_slices():
        scale[sl] = U[sl].max(axis=0).mean()
    return scale
