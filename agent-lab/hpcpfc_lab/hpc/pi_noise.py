"""Noisy path integration: named noise models for the one-hot modular grid code.

Exact path integration (path_integration.shift) is a permutation of the grid
cells and has no error. A noise model adds an error after every exact shift:

    ph_t = noise(shift(ph_{t-1}, v_t))

States are tracked as phases of shape (n_modules, dim, n): the active cell of
module m along each axis (0 <= phase < period_m), one column per trial;
encode_phases gives the one-hot grid state. A unit move is +-1 (1D) or one of
the four +-1 moves along x or y (2D).

    velocity             with probability q per step the velocity is off by one unit move,
                         the same move in every module (common-mode velocity error).
                         The state stays the code of one position, which drifts locally.
    module_slip          every module independently, with probability q per step, gets
                         one extra unit move (independent attractor drift per module).
    grid_gauss_argmax    g = one-hot + N(0, sigma^2) per cell, then module-wise argmax
                         (the CAN cleanup). A wrong winner is any other cell of the
                         module, not a neighbour: one-hot cells have no topology.
    grid_gauss_scaffold  the same noise, cleaned up by the scaffold instead of the
                         module-wise argmax: g = CAN(W_gp ReLU(W_pg g~ - theta)).

The level is q for the first two kinds and sigma for the last two. At level 0
every kind is exact path integration, except grid_gauss_scaffold, which still
moves the scaffold's non-fixed points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.routes import unit_moves
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold

NOISE_KINDS = ("velocity", "module_slip", "grid_gauss_argmax", "grid_gauss_scaffold")
MOVE_KINDS = ("velocity", "module_slip")      # level = probability q of an extra unit move


@dataclass(frozen=True)
class NoiseModel:
    kind: str
    level: float

    def __post_init__(self):
        if self.kind not in NOISE_KINDS:
            raise ValueError(f"unknown noise kind {self.kind!r}; expected one of {NOISE_KINDS}")
        if self.level < 0 or (self.kind in MOVE_KINDS and self.level > 1):
            raise ValueError(f"bad level {self.level} for {self.kind}")


# --- phases <-> grid states ---------------------------------------------------------------

def _periods(grid: GridCode) -> np.ndarray:
    return np.asarray(grid.periods, dtype=np.int64)


def split_index(grid: GridCode, idx: np.ndarray) -> np.ndarray:
    """Module cell index (n_modules, n) -> phases (n_modules, dim, n); 2D cell = x_phase * p + y_phase."""
    idx = np.asarray(idx, dtype=np.int64)
    if grid.dim == 1:
        return idx[:, None, :]
    p = _periods(grid)[:, None]
    return np.stack([idx // p, idx % p], axis=1)


def module_index(grid: GridCode, ph: np.ndarray) -> np.ndarray:
    """Phases (n_modules, dim, n) -> module cell index (n_modules, n), as GridCode.phases."""
    ph = np.asarray(ph, dtype=np.int64)
    if grid.dim == 1:
        return ph[:, 0]
    return ph[:, 0] * _periods(grid)[:, None] + ph[:, 1]


def axis_phases(grid: GridCode, pos) -> np.ndarray:
    """Phases of positions, shape (n_modules, dim, n)."""
    return split_index(grid, grid.phases(pos))


def encode_phases(grid: GridCode, ph: np.ndarray) -> np.ndarray:
    """One-hot grid states (n_grid, n) of phases (n_modules, dim, n)."""
    idx = module_index(grid, ph)
    n = idx.shape[1]
    g = np.zeros((grid.n_grid, n))
    cols = np.arange(n)
    for m, off in enumerate(grid.offsets):
        g[off + idx[m], cols] = 1.0
    return g


def phases_of_state(grid: GridCode, g: np.ndarray) -> np.ndarray:
    """Module-wise argmax of grid state(s) g (n_grid, n), as phases (n_modules, dim, n)."""
    g = np.asarray(g).reshape(grid.n_grid, -1)
    return split_index(grid, np.stack([np.argmax(g[s], axis=0) for s in grid.module_slices()]))


def decode_phases(grid: GridCode, ph: np.ndarray) -> np.ndarray:
    """Flat position index of phases (n_modules, dim, n)."""
    return grid.decode_index(encode_phases(grid, ph))


def shift_phases(grid: GridCode, ph: np.ndarray, v) -> np.ndarray:
    """Exact path integration on phases: v is (dim,) or (dim, n), one velocity per trial."""
    v = np.asarray(v, dtype=np.int64)
    v = v.reshape(grid.dim, -1)
    return (np.asarray(ph, dtype=np.int64) + v[None]) % _periods(grid)[:, None, None]


# --- noise --------------------------------------------------------------------------------

def random_moves(dim: int, shape: tuple[int, ...], q: float, rng: Rng) -> np.ndarray:
    """With probability q a uniformly chosen unit move, else 0; shape (dim,) + shape.

    Draw order: the hit uniforms, then the move indices (both of the given shape).
    """
    moves = unit_moves(dim).reshape(-1, dim)
    hit = rng.random(shape) < q
    k = rng.integers(len(moves), size=shape)
    out = np.where(hit[..., None], moves[k], 0)
    return np.moveaxis(out, -1, 0)


def noise_step(scaffold: Scaffold, ph: np.ndarray, model: NoiseModel, rng: Rng) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply the noise of one step to phases ph (after the exact shift).

    Returns (new phases, extra) where extra (n_modules, dim, n) holds the unit moves
    added by a move-based kind (None for the Gaussian kinds).
    """
    grid = scaffold.grid
    n_mod, _, n = ph.shape
    P = _periods(grid)[:, None, None]
    if model.kind == "velocity":
        extra = np.broadcast_to(random_moves(grid.dim, (n,), model.level, rng)[None], ph.shape)
        return (ph + extra) % P, extra
    if model.kind == "module_slip":
        extra = random_moves(grid.dim, (n_mod, n), model.level, rng).transpose(1, 0, 2)
        return (ph + extra) % P, extra
    g = encode_phases(grid, ph) + model.level * rng.standard_normal((grid.n_grid, n))
    if model.kind == "grid_gauss_scaffold":
        g = scaffold.grid_from_place(scaffold.place(g))
    return phases_of_state(grid, g), None


def noisy_integrate(scaffold: Scaffold, ph0: np.ndarray, vel: np.ndarray, model: NoiseModel,
                    rng: Rng) -> dict[str, np.ndarray]:
    """Path-integrate phases ph0 (n_modules, dim, n) along velocities vel (T, dim, n) with noise.

    Returns
        phases   (T + 1, n_modules, dim, n) int16; phases[0] = ph0
        changed  (T, n_modules, n) bool: the noise changed module m's phase at step t
        extra    (T, n_modules, dim, n) int8, move-based kinds only: the moves the noise added
    """
    vel = np.asarray(vel, dtype=np.int64)
    T = vel.shape[0]
    ph = np.asarray(ph0, dtype=np.int64)
    phases = np.empty((T + 1,) + ph.shape, dtype=np.int16)
    changed = np.empty((T, ph.shape[0], ph.shape[2]), dtype=bool)
    extra = np.empty((T,) + ph.shape, dtype=np.int8) if model.kind in MOVE_KINDS else None
    phases[0] = ph
    for t in range(T):
        shifted = shift_phases(scaffold.grid, ph, vel[t])
        ph, e = noise_step(scaffold, shifted, model, rng)
        phases[t + 1] = ph
        changed[t] = np.any(ph != shifted, axis=1)
        if extra is not None:
            extra[t] = e
    out = {"phases": phases, "changed": changed}
    if extra is not None:
        out["extra"] = extra
    return out


def argmax_error_rate(n_cells: int, sigma: float, n_points: int = 4001) -> float:
    """P(argmax(one-hot + N(0, sigma^2) iid) is not the active cell) in a module of n_cells cells.

    The active cell is 1 + sigma z, the others sigma z_j; correct iff every z_j < (1 + sigma z) / sigma:
        P = 1 - E_z[ Phi((1 + sigma z) / sigma) ** (n_cells - 1) ],  z ~ N(0, 1).
    """
    if sigma == 0:
        return 0.0
    z = np.linspace(-10, 10, n_points)
    w = norm.pdf(z) * (z[1] - z[0])
    return float(1 - np.sum(w * norm.cdf((1 + sigma * z) / sigma) ** (n_cells - 1)))


# --- reference decoder (not part of the model) ---------------------------------------------

def phase_distance(grid: GridCode, ph: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Summed circular phase distance between phases ph (M, dim, n) and ref (M, dim, L); shape (L, n)."""
    P = _periods(grid)[:, None, None, None]
    d = np.abs(np.asarray(ref, dtype=np.int64)[..., :, None] - np.asarray(ph, dtype=np.int64)[..., None, :]) % P
    return np.minimum(d, P - d).sum(axis=(0, 1))


def nearest_reference(grid: GridCode, ph: np.ndarray, ref: np.ndarray,
                      target=None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Ideal decoder that knows the candidate set ref (e.g. the environment's positions).

    Not part of the model: it only says how much position information the noisy phases still
    carry (cf. the modular-code error correction of Sreenivasan & Fiete 2011).
    Returns, per column of ph,
        best      first index into ref with the smallest summed circular phase distance
        n_best    number of ref entries at that distance (ties)
        p_target  probability of choosing ref[target] when ties are broken uniformly at random
                  (None if target is None)
    """
    d = phase_distance(grid, ph, ref)
    cols = np.arange(d.shape[1])
    best = np.argmin(d, axis=0)
    dmin = d[best, cols]
    n_best = np.sum(d == dmin[None], axis=0)
    p_target = None
    if target is not None:
        p_target = (d[np.asarray(target), cols] == dmin) / n_best
    return best, n_best, p_target
