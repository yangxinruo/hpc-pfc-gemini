"""Grid <-> place scaffold (Vector-HaSH, Chandra et al. 2025).

    p = ReLU(W_pg g - theta)       W_pg fixed, random, sparse      (PLAN: h = ReLU(A g - theta))
    g = CAN(W_gp p)                W_gp Hebbian on the stored states (PLAN: B)

Follows FieteLab/VectorHaSH (commit c71317d, MIT): `nonlin`, `train_gcpc`,
`gridCAN_2d` in src/assoc_utils_np.py and the W_pg construction in
`capacity_gcpc_vectorized` / `senstrans_gs_vectorized_patts`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.grid import GridCode

Rng = np.random.Generator | np.random.RandomState


def _integers(rng: Rng, low: int, high: int, size: int) -> np.ndarray:
    if isinstance(rng, np.random.RandomState):
        return rng.randint(low=low, high=high, size=size)
    return rng.integers(low, high, size=size)


def relu_threshold(x: np.ndarray, theta: float) -> np.ndarray:
    """ReLU(x - theta), written as Vector-HaSH's nonlin()."""
    h = x - theta
    return h * (h > 0)


def hebbian_W_gp(g: np.ndarray, p: np.ndarray) -> np.ndarray:
    """W_gp = (1/N) G P^T for stored grid states G (Ng, N) and place states P (Np, N)."""
    return (g @ p.T) / g.shape[1]


def sparse_mask(n_place: int, n_grid: int, conn_prob: float, rng: Rng, kind: str = "vhash") -> np.ndarray:
    """0/1 connectivity mask for W_pg.

    kind="vhash" (the only one so far) copies Vector-HaSH:
        prune = int((1 - c) * Np * Ng)
        mask[randint(0, Np, prune), randint(0, Ng, prune)] = 0
    The pruned (row, col) pairs are drawn with replacement, so fewer than
    `prune` entries are removed; the expected fraction kept is
    (1 - 1/(Np Ng))**prune ~ exp(-(1 - c)), not c (c = 0.6 -> ~0.67, c = 0.1 -> ~0.41).
    """
    if kind != "vhash":
        raise ValueError(f"unknown mask kind {kind!r}")
    prune = int((1 - conn_prob) * n_place * n_grid)
    rows = _integers(rng, 0, n_place, prune)
    cols = _integers(rng, 0, n_grid, prune)
    mask = np.ones((n_place, n_grid))
    mask[rows, cols] = 0
    return mask


def random_W_pg(n_place: int, n_grid: int, conn_prob: float, rng: Rng, mask: str = "vhash") -> np.ndarray:
    """Gaussian weights times the sparse mask. Draw order (weights, then mask rows,
    then mask cols) is the notebooks' order, so a RandomState reproduces them."""
    W = rng.standard_normal((n_place, n_grid))
    return W * sparse_mask(n_place, n_grid, conn_prob, rng, kind=mask)


@dataclass
class Scaffold:
    grid: GridCode
    W_pg: np.ndarray            # (Np, Ng)
    theta: float
    W_gp: np.ndarray | None = None   # (Ng, Np), set by train_hebbian

    @classmethod
    def random(cls, grid: GridCode, n_place: int, conn_prob: float, theta: float,
               rng: Rng, mask: str = "vhash") -> Scaffold:
        return cls(grid, random_W_pg(n_place, grid.n_grid, conn_prob, rng, mask), theta)

    @classmethod
    def from_config(cls, cfg: HPCConfig, rng: Rng) -> Scaffold:
        grid = GridCode(cfg.periods, cfg.dim)
        return cls.random(grid, cfg.n_place, cfg.conn_prob, cfg.theta, rng, cfg.mask)

    @property
    def n_place(self) -> int:
        return self.W_pg.shape[0]

    def place(self, g: np.ndarray) -> np.ndarray:
        """p = ReLU(W_pg g - theta); g has grid cells on axis 0."""
        return relu_threshold(self.W_pg @ g, self.theta)

    def place_of_positions(self, pos) -> np.ndarray:
        return self.place(self.grid.encode(pos))

    def train_hebbian(self, pos, chunk: int = 20000) -> np.ndarray:
        """W_gp = (1/N) sum_k g_k p_k^T over the N given positions (Vector-HaSH's train_gcpc).

        Accumulated in chunks so all 420 x 420 positions of the 2D torus fit in memory.
        """
        idx = self.grid.flatten(pos)
        W = np.zeros((self.grid.n_grid, self.n_place))
        for start in range(0, len(idx), chunk):
            g = self.grid.encode(self.grid.unflatten(idx[start:start + chunk]))
            W += g @ self.place(g).T
        self.W_gp = W / len(idx)
        return self.W_gp

    def grid_from_place(self, p: np.ndarray) -> np.ndarray:
        """g = CAN(W_gp p)."""
        if self.W_gp is None:
            raise RuntimeError("W_gp is not trained; call train_hebbian first")
        return self.grid.cleanup(self.W_gp @ p)

    def iterate(self, p: np.ndarray, n_iter: int) -> tuple[np.ndarray, np.ndarray]:
        """Run p -> g = CAN(W_gp p) -> p = place(g) n_iter (>= 1) times; returns (p, g)."""
        if n_iter < 1:
            raise ValueError("n_iter must be >= 1")
        for _ in range(n_iter):
            g = self.grid_from_place(p)
            p = self.place(g)
        return p, g
