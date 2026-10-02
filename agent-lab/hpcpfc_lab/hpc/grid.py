"""Modular one-hot grid code on a 1D ring or a 2D torus.

Each module m has period l_m and l_m**dim cells; exactly one cell per module is
active. A position x (1D) or (x, y) (2D) activates, in module m,
    1D: cell x mod l_m
    2D: cell (x mod l_m) * l_m + (y mod l_m)
With pairwise coprime periods the code is unique over side = prod(periods)
positions per axis (n_pos = side**dim), and positions wrap around.

Layout matches Vector-HaSH (FieteLab/VectorHaSH, commit c71317d, MIT):
1D is `gen_gbook(periods, Ng, Npos)` in src/assoc_utils_np.py; 2D is
`gen_gbook_2d(periods, Ng, side).reshape(Ng, side * side)` in
src/assoc_utils_np_2D.py, i.e. flat position index x * side + y.
Note that the Fig. 2-3 notebooks call gen_gbook with [9, 16, 25] = [3, 4, 5]**2,
which is exactly the 1D ring with periods (9, 16, 25).
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np


class GridCode:
    def __init__(self, periods, dim: int):
        periods = tuple(int(p) for p in periods)
        if dim not in (1, 2):
            raise ValueError(f"dim must be 1 or 2, got {dim}")
        if not periods or min(periods) < 2:
            raise ValueError(f"periods must be integers >= 2, got {periods}")
        for a, b in combinations(periods, 2):
            if math.gcd(a, b) != 1:
                raise ValueError(f"periods must be pairwise coprime, got {periods}")
        self.periods = periods
        self.dim = dim
        self.module_sizes = tuple(p**dim for p in periods)
        self.offsets = tuple(int(o) for o in np.cumsum((0,) + self.module_sizes[:-1]))
        self.n_grid = int(sum(self.module_sizes))
        self.side = math.prod(periods)
        self.n_pos = self.side**dim
        self._index_of_key = None  # lazily built lookup for decode

    def __repr__(self):
        return f"GridCode(periods={self.periods}, dim={self.dim})"

    # --- positions -------------------------------------------------------------

    def _coords(self, pos) -> np.ndarray:
        """Positions as an int array of shape (n, dim), wrapped onto [0, side)."""
        pos = np.asarray(pos, dtype=np.int64)
        if self.dim == 1:
            pos = pos.reshape(-1, 1)
        else:
            if pos.shape[-1] != 2:
                raise ValueError(f"2D positions need a trailing axis of size 2, got shape {pos.shape}")
            pos = pos.reshape(-1, 2)
        return np.mod(pos, self.side)

    def flatten(self, pos) -> np.ndarray:
        """Flat position index: x (1D) or x * side + y (2D)."""
        c = self._coords(pos)
        return c[:, 0] if self.dim == 1 else c[:, 0] * self.side + c[:, 1]

    def unflatten(self, idx) -> np.ndarray:
        """Inverse of flatten: (n,) for 1D, (n, 2) for 2D."""
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        if np.any((idx < 0) | (idx >= self.n_pos)):
            raise ValueError("flat index out of range")
        if self.dim == 1:
            return idx
        return np.stack([idx // self.side, idx % self.side], axis=1)

    def all_positions(self) -> np.ndarray:
        """All positions in flat-index order."""
        return self.unflatten(np.arange(self.n_pos))

    # --- code ------------------------------------------------------------------

    def phases(self, pos) -> np.ndarray:
        """Index of the active cell within each module, shape (n_modules, n)."""
        c = self._coords(pos)
        out = np.empty((len(self.periods), len(c)), dtype=np.int64)
        for m, p in enumerate(self.periods):
            if self.dim == 1:
                out[m] = c[:, 0] % p
            else:
                out[m] = (c[:, 0] % p) * p + (c[:, 1] % p)
        return out

    def encode(self, pos) -> np.ndarray:
        """One-hot grid states, shape (n_grid, n)."""
        ph = self.phases(pos)
        n = ph.shape[1]
        g = np.zeros((self.n_grid, n))
        cols = np.arange(n)
        for m, off in enumerate(self.offsets):
            g[off + ph[m], cols] = 1.0
        return g

    def codebook(self) -> np.ndarray:
        """Grid states of all positions in flat-index order, shape (n_grid, n_pos)."""
        return self.encode(self.all_positions())

    def module_slices(self):
        return [slice(o, o + s) for o, s in zip(self.offsets, self.module_sizes)]

    def cleanup(self, gin: np.ndarray) -> np.ndarray:
        """CAN cleanup: module-wise argmax, returned as a one-hot state.

        gin has the grid cells on axis 0 (shape (n_grid,) or (n_grid, n)).
        Ties go to the lowest index (np.argmax), as in Vector-HaSH's gridCAN_2d.
        """
        gin = np.asarray(gin)
        if gin.shape[0] != self.n_grid:
            raise ValueError(f"expected {self.n_grid} grid cells on axis 0, got {gin.shape}")
        g = np.zeros(gin.shape)
        flat_in = gin.reshape(self.n_grid, -1)
        flat_out = g.reshape(self.n_grid, -1)
        cols = np.arange(flat_in.shape[1])
        for off, size in zip(self.offsets, self.module_sizes):
            winner = np.argmax(flat_in[off:off + size], axis=0)
            flat_out[off + winner, cols] = 1.0
        return g

    def _phase_keys(self, ph: np.ndarray) -> np.ndarray:
        key = np.zeros(ph.shape[1], dtype=np.int64)
        for m, size in enumerate(self.module_sizes):
            key = key * size + ph[m]
        return key

    def decode_index(self, g: np.ndarray) -> np.ndarray:
        """Flat position index of grid state(s) g, after module-wise argmax."""
        g = np.asarray(g).reshape(self.n_grid, -1)
        if self._index_of_key is None:
            # With coprime periods prod(module_sizes) == n_pos, so the key table is a bijection.
            table = np.empty(self.n_pos, dtype=np.int64)
            table[self._phase_keys(self.phases(self.all_positions()))] = np.arange(self.n_pos)
            self._index_of_key = table
        ph = np.stack([np.argmax(g[s], axis=0) for s in self.module_slices()])
        return self._index_of_key[self._phase_keys(ph)]

    def decode(self, g: np.ndarray) -> np.ndarray:
        """Position(s) of grid state(s) g: (n,) for 1D, (n, 2) for 2D."""
        return self.unflatten(self.decode_index(g))
