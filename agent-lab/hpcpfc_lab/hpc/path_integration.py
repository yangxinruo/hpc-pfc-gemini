"""Path integration: a velocity shifts the active cell within every grid module.

A velocity v (int for 1D, (vx, vy) for 2D) moves module m's active cell from
phase phi to phi + v mod l_m (per axis), so the state of position x becomes the
state of position x + v. This is a permutation of the grid cells, i.e. the
Vector-HaSH update g <- W_gg g with W_gg from `path_integration_Wgg_2d`
(FieteLab/VectorHaSH, src/assoc_utils_np_2D.py, commit c71317d, MIT):
axis 0 there is our x (vx), axis 1 is our y (vy), and a positive direction
increases the coordinate. There is no noise: shifts are exact by construction.
"""

from __future__ import annotations

import numpy as np

from hpcpfc_lab.hpc.grid import GridCode


def _velocity(grid: GridCode, v) -> tuple[int, ...]:
    v = np.asarray(v, dtype=np.int64).reshape(-1)
    if v.size != grid.dim:
        raise ValueError(f"velocity needs {grid.dim} component(s), got {v.tolist()}")
    return tuple(int(c) for c in v)


def shift(grid: GridCode, g: np.ndarray, v) -> np.ndarray:
    """Shift grid state(s) g (cells on axis 0) by velocity v."""
    v = _velocity(grid, v)
    g = np.asarray(g)
    if g.shape[0] != grid.n_grid:
        raise ValueError(f"expected {grid.n_grid} grid cells on axis 0, got {g.shape}")
    rest = g.shape[1:]
    out = np.empty_like(g)
    for p, sl in zip(grid.periods, grid.module_slices()):
        block = g[sl].reshape((p,) * grid.dim + rest)
        block = np.roll(block, shift=v, axis=tuple(range(grid.dim)))
        out[sl] = block.reshape((p**grid.dim,) + rest)
    return out


def shift_matrix(grid: GridCode, v) -> np.ndarray:
    """Permutation matrix W_gg(v) with W_gg(v) @ g == shift(grid, g, v)."""
    return shift(grid, np.eye(grid.n_grid), v)


def integrate(grid: GridCode, g0: np.ndarray, velocities) -> np.ndarray:
    """Grid states along a trajectory: g0 followed by one state per velocity.

    g0 is a single state (n_grid,); velocities is a sequence of v.
    Returns (n_grid, len(velocities) + 1).
    """
    states = [np.asarray(g0, dtype=float).reshape(grid.n_grid)]
    for v in velocities:
        states.append(shift(grid, states[-1], v))
    return np.stack(states, axis=1)
