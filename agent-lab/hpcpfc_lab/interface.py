"""HPC side of the I-command interface (docs/PLAN.md, 接口条件), stepped by PFC commands.

A batch of trials (one column each) runs in parallel. Each step PFC sends a Command:
    velocity   imagined velocity -> MEC: g <- shift(g, v) (exact path integration; optionally the
               "velocity" noise model of hpc.pi_noise, i.e. PFC's imagined velocity is off by one
               unit move with probability q per step)
    mode       "retrieve" only: the episode is already bound (EpisodeMemory.encode_walk, one pass)
               and nothing is written. Online encoding is not implemented.
    lec        what PFC places in LEC (one content signal). It always reaches CA1 through EC3 as x;
               None: nothing, x = 0
    complete   gate of LEC -> CA3 pattern completion. True: the LEC content is a cue, and MEC is set
               to the address it recalls through the scaffold (p = ReLU(W_ps lec) -> n_iter
               iterations -> g; Vector-HaSH's cue recall) instead of moving by a velocity (the
               velocity must be 0). False: the LEC content is only CA1's comparison target.
and HPC returns the CA1 output [s_hat; e] at the new address (hpcpfc_lab.ca1):
    h = ReLU(W_pg g - theta),  s_hat = W_sp h,  e = x - s_hat
Without the gate, any content held in LEC as a comparison target would also pull CA3 to its
address (docs/decisions.md, 2026-10-03, T1 second form).

HPC -> PFC goes through a low-rank readback r = V^T [s_hat; e] (PLAN: U V^T [s_hat; e]; U is on
PFC's side). V is fixed; "full" is the identity (PFC sees all of [s_hat; e]). gain is the expected
||V^T z||^2 / ||z||^2 (1 for full, rank / (2 Ns) for the random V), used to read norms off r.

MEC is held as module phases (pi_noise layout, (n_modules, dim, n)) so that every trial can have
its own velocity; the one-hot grid state is encode_phases of them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.ca1 import CA1
from hpcpfc_lab.hpc.episode import EpisodeMemory
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.pi_noise import (NoiseModel, axis_phases, decode_phases, encode_phases, noise_step,
                                     phases_of_state, shift_phases)
from hpcpfc_lab.hpc.scaffold import Rng

MODES = ("retrieve",)


@dataclass
class Command:
    """One step of PFC -> HPC for a batch of n trials."""

    velocity: np.ndarray              # (n, dim) integer imagined velocity
    mode: str = "retrieve"
    lec: np.ndarray | None = None     # (Ns, n) content placed in LEC (x at CA1), or None for x = 0
    complete: bool = False            # LEC -> CA3 pattern completion (cue recall) instead of moving

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}; implemented: {MODES}")
        if self.complete and self.lec is None:
            raise ValueError("pattern completion needs content in LEC")
        if self.complete and np.any(self.velocity):
            raise ValueError("a pattern-completion step takes no velocity")


class HPCLoop:
    """MEC -> CA3 -> CA1 for a batch of trials, driven one step at a time."""

    def __init__(self, mem: EpisodeMemory, noise: NoiseModel | None = None, rng: Rng | None = None,
                 n_iter: int = 1):
        if noise is not None and noise.kind != "velocity":
            raise ValueError(f"only the 'velocity' noise model is used here, got {noise.kind!r}")
        if noise is not None and rng is None:
            raise ValueError("a noise model needs an rng")
        self.mem = mem
        self.ca1 = CA1.from_memory(mem)
        self.noise = noise
        self.rng = rng
        self.n_iter = n_iter
        self.ph: np.ndarray | None = None

    @property
    def grid(self) -> GridCode:
        return self.mem.grid

    @property
    def n_sensory(self) -> int:
        return self.ca1.n_sensory

    def reset(self, pos, lec: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Set MEC to the exact grid state of the current positions pos (n, dim); returns CA1 there."""
        self.ph = axis_phases(self.grid, pos)
        return self.ca1_output(lec)

    @property
    def g(self) -> np.ndarray:
        """One-hot grid states (n_grid, n)."""
        return encode_phases(self.grid, self.ph)

    def address(self) -> np.ndarray:
        """Flat position index the grid states encode. For evaluation only, PFC does not see it."""
        return decode_phases(self.grid, self.ph)

    def ca1_output(self, lec: np.ndarray | None = None) -> dict[str, np.ndarray]:
        s_hat = self.ca1.predict(self.g)
        e = -s_hat if lec is None else lec - s_hat
        return {"s_hat": s_hat, "e": e, "out": np.concatenate([s_hat, e], axis=0)}

    def step(self, cmd: Command) -> dict[str, np.ndarray]:
        """Apply one command and return the CA1 output at the new address."""
        if self.ph is None:
            raise RuntimeError("call reset first")
        if cmd.complete:
            self.ph = phases_of_state(self.grid, self.mem.recall(cmd.lec, self.n_iter)["g"])
            return self.ca1_output(cmd.lec)
        n = self.ph.shape[2]
        v = np.asarray(cmd.velocity, dtype=np.int64).reshape(n, self.grid.dim).T     # (dim, n)
        ph = shift_phases(self.grid, self.ph, v)
        if self.noise is not None:
            ph, _ = noise_step(self.mem.scaffold, ph, self.noise, self.rng)
        self.ph = ph
        return self.ca1_output(cmd.lec)

    def select(self, keep: np.ndarray) -> None:
        """Keep only the trials (columns) where keep is True, e.g. drop trials that have stopped."""
        self.ph = self.ph[..., np.asarray(keep, dtype=bool)]


@dataclass
class Readback:
    """r = V^T [s_hat; e]; V (2 Ns, rank) fixed, or None for the full output (identity)."""

    V: np.ndarray | None = None
    gain: float = 1.0

    @classmethod
    def full(cls) -> Readback:
        return cls(None, 1.0)

    @classmethod
    def random(cls, n_sensory: int, rank: int, rng: Rng) -> Readback:
        """Gaussian V with unit-variance projections of a +-1 pattern: V ~ N(0, 1 / (2 Ns))."""
        return cls(rng.standard_normal((2 * n_sensory, rank)) / np.sqrt(2 * n_sensory), rank / (2 * n_sensory))

    @property
    def rank(self) -> int | None:
        return None if self.V is None else self.V.shape[1]

    def __call__(self, out: np.ndarray) -> np.ndarray:
        return out if self.V is None else self.V.T @ out
