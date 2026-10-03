"""T1, first form: "from where you are, go k steps in direction d; what is there?" (docs/PLAN.md, T1).

The environment (a Box) is walked once along its default route (track / snake) and one item is
bound to every position: the encoding phase, done once per environment, outside this module.
A query gives
    start      the current position (inside the environment)
    direction  a unit move d: +-1 in 1D, +-x or +-y in 2D
    k          the number of steps (>= 1)
such that the destination start + k d is inside the environment. The answer is the item at the
destination, as its index among the environment's items in route order.

Queries are stratified by k: for each k in k_values, n_per_k queries drawn uniformly (with
replacement) from all valid (start, direction) pairs. Nothing here depends on the HPC model, so
the definition can later move to shared/ unchanged.

Positions are (n, dim) arrays here, in both 1D and 2D (GridCode accepts them).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.hpc.routes import Box, box_route, unit_moves
from hpcpfc_lab.hpc.scaffold import Rng


@dataclass(frozen=True)
class T1Params:
    """env_size: track length (1D) / room side (2D); env_lower: lower corner;
    k_values: step counts queried; n_per_k: queries per step count."""

    env_size: int
    env_lower: tuple[int, ...] = (0,)
    k_values: tuple[int, ...] = (1,)
    n_per_k: int = 200

    def __post_init__(self):
        object.__setattr__(self, "env_lower", tuple(int(c) for c in self.env_lower))
        k = tuple(int(x) for x in self.k_values)
        if not k or min(k) < 1 or max(k) > self.env_size - 1:
            raise ValueError(f"k_values must lie in [1, env_size - 1 = {self.env_size - 1}], got {k}")
        object.__setattr__(self, "k_values", k)
        if self.n_per_k < 1:
            raise ValueError(f"n_per_k must be >= 1, got {self.n_per_k}")

    def box(self, dim: int) -> Box:
        return Box(dim, self.env_size, self.env_lower)


@dataclass
class T1Queries:
    start: np.ndarray       # (n, dim) current positions
    direction: np.ndarray   # (n, dim) unit moves
    k: np.ndarray           # (n,) step counts
    dest: np.ndarray        # (n, dim) start + k * direction
    answer: np.ndarray      # (n,) route index of the destination's item
    start_idx: np.ndarray   # (n,) route index of the start's item

    def __len__(self) -> int:
        return len(self.k)

    def subset(self, mask) -> T1Queries:
        return T1Queries(*(a[mask] for a in (self.start, self.direction, self.k, self.dest,
                                             self.answer, self.start_idx)))


def env_route(box: Box) -> np.ndarray:
    """The encoding route of the environment as (L, dim); item i is bound at route[i]."""
    return box_route(box).reshape(box.n_positions, box.dim)


def route_index(box: Box, pos) -> np.ndarray:
    """Route index of each position (n, dim) inside the box; -1 outside."""
    route = env_route(box)
    lo = np.asarray(box.lower, dtype=np.int64)
    weights = box.size ** np.arange(box.dim)
    table = np.empty(box.n_positions, dtype=np.int64)
    table[(route - lo) @ weights] = np.arange(box.n_positions)
    c = np.asarray(pos, dtype=np.int64).reshape(-1, box.dim)
    inside = box.contains(c)
    out = np.full(len(c), -1, dtype=np.int64)
    out[inside] = table[(c[inside] - lo) @ weights]
    return out


def valid_pairs(box: Box, k: int) -> tuple[np.ndarray, np.ndarray]:
    """All (start, direction) with start and start + k direction inside the box: ((m, dim), (m, dim))."""
    route = env_route(box)
    moves = unit_moves(box.dim).reshape(-1, box.dim)
    starts, dirs = [], []
    for d in moves:
        ok = box.contains(route + k * d)
        starts.append(route[ok])
        dirs.append(np.broadcast_to(d, (int(ok.sum()), box.dim)))
    return np.concatenate(starts), np.concatenate(dirs)


def sample_queries(box: Box, k_values, n_per_k: int, rng: Rng) -> T1Queries:
    """n_per_k queries per k, uniform over the valid (start, direction) pairs; one rng.integers
    call per k, in k_values order."""
    start, direction, ks = [], [], []
    for k in k_values:
        s, d = valid_pairs(box, int(k))
        if len(s) == 0:
            raise ValueError(f"no valid query with k = {k} in {box}")
        pick = rng.integers(0, len(s), size=n_per_k)
        start.append(s[pick])
        direction.append(d[pick])
        ks.append(np.full(n_per_k, int(k), dtype=np.int64))
    start, direction, k = (np.concatenate(a) for a in (start, direction, ks))
    dest = start + k[:, None] * direction
    return T1Queries(start, direction, k, dest, route_index(box, dest), route_index(box, start))


# --- item vocabulary placements (trained PFC; docs/decisions.md, 2026-10-03) ---------------------

def sample_placements(n_envs: int, n_positions: int, n_items: int, rng: Rng) -> np.ndarray:
    """Environments built from a fixed item vocabulary of n_items kinds: each environment places
    n_positions distinct kinds, drawn uniformly without replacement, at its route positions in
    random order. Returns (n_envs, n_positions) vocabulary ids; row e, column i is the kind bound at
    route position i of environment e. One rng.random((n_envs, n_items)) call."""
    if n_positions > n_items:
        raise ValueError(f"need n_items >= n_positions for distinct items, got {n_items} < {n_positions}")
    return np.argsort(rng.random((n_envs, n_items)), axis=1)[:, :n_positions]
