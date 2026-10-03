"""Environments embedded in the grid range, and routes through them.

An environment is a box of positions inside the grid range: a track of
`size` positions starting at `lower` (1D), or a `size` x `size` room with
lower corner `lower` (2D). Positions are not wrapped here; GridCode wraps
them onto the ring / torus. A route is the order of a visit; the velocities
between consecutive route positions drive path integration.

Position arrays follow GridCode: shape (n,) in 1D and (n, 2) in 2D.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.hpc.scaffold import Rng


@dataclass(frozen=True)
class Box:
    """Track (dim 1) or square room (dim 2) of side `size` with lower corner `lower`."""

    dim: int
    size: int
    lower: tuple[int, ...] = (0,)

    def __post_init__(self):
        lower = tuple(int(c) for c in np.atleast_1d(self.lower))
        if len(lower) == 1 and self.dim == 2:
            lower = lower * 2
        if self.dim not in (1, 2) or len(lower) != self.dim:
            raise ValueError(f"need dim in (1, 2) and a lower corner of length dim, got {self.dim}, {lower}")
        if self.size < 1:
            raise ValueError(f"size must be >= 1, got {self.size}")
        object.__setattr__(self, "lower", lower)

    @property
    def n_positions(self) -> int:
        return self.size**self.dim

    def contains(self, pos) -> np.ndarray:
        """Boolean per position: inside the box (unwrapped coordinates)."""
        c = _as_coords(pos, self.dim)
        lo = np.asarray(self.lower)
        return np.all((c >= lo) & (c < lo + self.size), axis=1)


def _as_coords(pos, dim: int) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.int64)
    return pos.reshape(-1, 1) if dim == 1 else pos.reshape(-1, 2)


def _from_coords(c: np.ndarray, dim: int) -> np.ndarray:
    return c[:, 0] if dim == 1 else c


def track_1d(length: int, start: int = 0) -> np.ndarray:
    """Walk a 1D track once in the positive direction: start, start + 1, ..., start + length - 1."""
    return start + np.arange(length, dtype=np.int64)


def snake_2d(side: int, lower=(0, 0), fast_axis: int = 0) -> np.ndarray:
    """Boustrophedon through a side x side room, shape (side**2, 2).

    fast_axis = 0 sweeps x within each row (as Vector-HaSH's 11Rooms route,
    cf. vhash_replay.snake_route); fast_axis = 1 sweeps y within each column.
    Consecutive positions differ by one unit step.
    """
    if fast_axis not in (0, 1):
        raise ValueError(f"fast_axis must be 0 or 1, got {fast_axis}")
    route = []
    for i in range(side):
        sweep = range(side) if i % 2 == 0 else range(side - 1, -1, -1)
        for j in sweep:
            route.append((j, i) if fast_axis == 0 else (i, j))
    return np.array(route, dtype=np.int64) + np.asarray(lower, dtype=np.int64)


def box_route(box: Box, fast_axis: int = 0) -> np.ndarray:
    """The default visit of a box: track_1d in 1D, snake_2d in 2D."""
    if box.dim == 1:
        return track_1d(box.size, box.lower[0])
    return snake_2d(box.size, box.lower, fast_axis)


def velocities(route) -> np.ndarray:
    """Velocities between consecutive positions: (n - 1,) in 1D, (n - 1, 2) in 2D."""
    return np.diff(np.asarray(route, dtype=np.int64), axis=0)


def positions_from_velocities(start, vel) -> np.ndarray:
    """Inverse of velocities: start followed by the cumulative sum of the velocities."""
    start = np.asarray(start, dtype=np.int64)
    vel = np.asarray(vel, dtype=np.int64).reshape((-1,) + start.shape)
    return np.concatenate([start[None], start[None] + np.cumsum(vel, axis=0)], axis=0)


def unit_moves(dim: int) -> np.ndarray:
    """+-1 along one axis: (2,) in 1D, (4, 2) in 2D."""
    if dim == 1:
        return np.array([1, -1], dtype=np.int64)
    return np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int64)


def random_walk(box: Box, n_steps: int, rng: Rng, start=None) -> np.ndarray:
    """Random walk of unit moves that stays inside the box.

    Each step picks uniformly among the unit moves that keep the walker in the
    box. start defaults to the lower corner. Returns n_steps + 1 positions.
    """
    if box.size < 2:
        raise ValueError("a random walk needs a box of size >= 2")
    moves = _as_coords(unit_moves(box.dim), box.dim)
    pos = _as_coords(box.lower if start is None else start, box.dim)[0]
    if not box.contains(pos[None])[0]:
        raise ValueError(f"start {pos.tolist()} is outside the box")
    out = [pos]
    for _ in range(n_steps):
        allowed = moves[box.contains(pos[None] + moves)]
        pos = pos + allowed[_choice(rng, len(allowed))]
        out.append(pos)
    return _from_coords(np.stack(out), box.dim)


def _choice(rng: Rng, n: int) -> int:
    if isinstance(rng, np.random.RandomState):
        return int(rng.randint(n))
    return int(rng.integers(n))
