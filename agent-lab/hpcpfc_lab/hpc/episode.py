"""One walk through an environment, with one item bound to each visited position.

Encoding is a single pass (one-shot binding, as in Vector-HaSH):
    g_0 = encode(start), g_t = shift(g_{t-1}, v_t)     path integration
    p_t = ReLU(W_pg g_t - theta)                        place state at step t
    W_ps = P S^+,  W_sp = S P^+                         items S bound to the path-integrated P
The scaffold (W_pg, W_gp) is built beforehand over the whole grid range and is
not changed by an episode.

Queries:
    position -> item        g (reached by path integration) -> s^ = sign(W_sp ReLU(W_pg g - theta))
    item -> position        s~ -> p = ReLU(W_ps s~) -> scaffold (n_iter) -> g -> decode
    item -> walk -> item    recall g from a cue, shift it by v, read out the item there
    control                 s~ -> p = ReLU(W_ps s~) -> s = sign(W_sp p), without the scaffold
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.path_integration import integrate, shift
from hpcpfc_lab.hpc.routes import positions_from_velocities
from hpcpfc_lab.hpc.scaffold import Scaffold
from hpcpfc_lab.hpc.sensory import SensoryBinding, recall_from_cue, recall_from_grid


def scaffold_fixed_points(scaffold: Scaffold, flat_idx=None) -> np.ndarray:
    """Boolean per position: g is a fixed point of g -> p = place(g) -> CAN(W_gp p).

    flat_idx selects positions by flat grid index (default: the whole grid range).
    With n_iter = 1, cue recall from the exact place state p_x returns position x
    if and only if x is a fixed point.
    """
    grid = scaffold.grid
    idx = np.arange(grid.n_pos) if flat_idx is None else np.asarray(flat_idx).reshape(-1)
    g = grid.encode(grid.unflatten(idx))
    g1 = scaffold.grid_from_place(scaffold.place(g))
    return np.all(g1 == g, axis=0)


def ring_distance(grid: GridCode, flat_a, flat_b) -> np.ndarray:
    """L1 distance on the ring / torus between flat position indices."""
    a = grid.unflatten(flat_a).reshape(-1, grid.dim)
    b = grid.unflatten(flat_b).reshape(-1, grid.dim)
    d = np.abs(a - b) % grid.side
    return np.minimum(d, grid.side - d).sum(axis=1)


@dataclass
class EpisodeMemory:
    scaffold: Scaffold
    binding: SensoryBinding
    route: np.ndarray         # visited positions, (n,) in 1D or (n, 2) in 2D
    items: np.ndarray         # (Ns, n), item bound at each route position
    g_route: np.ndarray       # (Ng, n), path-integrated grid states
    p_route: np.ndarray       # (Np, n)
    route_flat: np.ndarray    # (n,), flat grid index of each route position
    _route_of_flat: np.ndarray  # (n_pos,), route index of each flat index, -1 if not visited

    @classmethod
    def encode_walk(cls, scaffold: Scaffold, start, vel, items: np.ndarray,
                    pinv_cutoff: str = "rank") -> EpisodeMemory:
        """Path-integrate from `start` along velocities `vel` and bind items[:, t] at step t.

        Items may repeat (aliasing); pinv_cutoff = "rank" (default) then gives the exact
        minimum-norm binding, see sensory.pinv.
        """
        grid = scaffold.grid
        route = positions_from_velocities(start, vel)
        n = len(route)
        if items.shape[1] != n:
            raise ValueError(f"need one item per visited position ({n}), got items of shape {items.shape}")
        flat = grid.flatten(route)
        if len(np.unique(flat)) != n:
            raise ValueError("the route revisits a position; one item per position is required")
        g_route = integrate(grid, grid.encode(start)[:, 0], vel)
        p_route = scaffold.place(g_route)
        route_of_flat = np.full(grid.n_pos, -1, dtype=np.int64)
        route_of_flat[flat] = np.arange(n)
        return cls(scaffold, SensoryBinding.fit(items, p_route, pinv_cutoff), route, items,
                   g_route, p_route, flat, route_of_flat)

    @property
    def grid(self) -> GridCode:
        return self.scaffold.grid

    @property
    def n_items(self) -> int:
        return self.items.shape[1]

    def route_index(self, flat_idx) -> np.ndarray:
        """Route index of each flat grid index; -1 for positions not in the episode."""
        return self._route_of_flat[np.asarray(flat_idx)]

    def predict_items(self, g: np.ndarray) -> np.ndarray:
        """Position -> item: s^ = sign(W_sp ReLU(W_pg g - theta)) (the CA1 prediction path)."""
        return recall_from_grid(self.scaffold, self.binding, g)["s"]

    def recall(self, s_cue: np.ndarray, n_iter: int) -> dict[str, np.ndarray]:
        """Item -> position through the scaffold. Adds the decoded flat index and route index."""
        out = recall_from_cue(self.scaffold, self.binding, s_cue, n_iter)
        out["flat"] = self.grid.decode_index(out["g"])
        out["route_idx"] = self.route_index(out["flat"])
        return out

    def recall_without_scaffold(self, s_cue: np.ndarray) -> np.ndarray:
        """Control: s = sign(W_sp ReLU(W_ps s~)), i.e. no grid cleanup between cue and readout."""
        return self.binding.sensory_from_place(self.binding.place_from_sensory(s_cue))

    def walk_from_recall(self, g_recalled: np.ndarray, v) -> np.ndarray:
        """Shift recalled grid state(s) by velocity v and read out the item(s) there."""
        return self.predict_items(shift(self.grid, g_recalled, v))

    def nearest_item(self, s: np.ndarray) -> np.ndarray:
        """Route index of the stored item with the largest overlap with each column of s."""
        return np.argmax(self.items.T @ s, axis=0)
