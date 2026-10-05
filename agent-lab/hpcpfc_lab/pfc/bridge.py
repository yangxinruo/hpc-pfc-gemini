"""HPC as a fixed environment for a trained PFC: the HPC stays numpy, the PFC is torch
(docs/decisions.md, 2026-10-03, "训练的 PFC 怎样发指令、怎样训练").

Nothing here is differentiated. Each step the PFC's chosen unit move (an action index) goes to HPC,
which path-integrates MEC and returns the CA1 output [s_hat; e] (hpcpfc_lab.ca1); ca1_tensor hands
it to the PFC as a float32 tensor. Supervised training drives HPC with the correct actions (teacher
forcing); evaluation drives it with the PFC's own actions (closed loop).

Many environments per batch. Every environment here is the same room (one encoding route, so one
matrix of place states P, (Np, L)) with its own placement of vocabulary items S_env (Ns, L)
(t1_task.sample_placements). The binding W_sp = S_env P^+ (sensory.SensoryBinding.fit) factorizes:
    s_hat(g) = W_sp ReLU(W_pg g - theta) = S_env c(g),    c(g) = P^+ ReLU(W_pg g - theta)   (L,)
so P^+ is computed once per room and an environment is only its (L,) vocabulary ids. This is the
arithmetic of interface.HPCLoop on EpisodeMemory.encode_walk, not an approximation (the tests compare
the two).

LEC content as CA1's comparison target (T1 second form, variant 2): x reaches CA1 and e = x - s_hat.
HPCBatch.ca1_output(lec) does it in numpy; ca1_z does the same subtraction in torch, for content x placed
by a torch PFC (so that x can carry gradients; CA1's comparison is linear and does not move MEC, so
nothing else of HPC has to be differentiable).

LEC -> CA3 pattern completion (interface.Command.complete; T1 second form, variant 1): HPCBatch.complete sets
MEC to the address recalled from the LEC content through the scaffold, with each trial's own binding
W_ps = P S_env^+. With distinct items S_env has full column rank, so S_env^+ x = G_env^-1 S_env^T x with
G_env = S_env^T S_env, a principal submatrix of the vocabulary's Gram matrix: one L x L solve per trial and no
pseudo-inverse per placement (the tests compare it with EpisodeMemory.recall). Numpy only, not differentiated.

Actions: index a < n_moves is unit_moves(dim)[a] (1D: +1, -1; 2D: +x, -x, +y, -y); the last index
is "stay" (v = 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.hpc.episode import EpisodeMemory
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.path_integration import integrate
from hpcpfc_lab.hpc.pi_noise import (NoiseModel, axis_phases, decode_phases, encode_phases, noise_step,
                                     phases_of_state, shift_phases)
from hpcpfc_lab.hpc.routes import Box, unit_moves, velocities
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold, relu_threshold
from hpcpfc_lab.hpc.sensory import pinv
from hpcpfc_lab.t1_task import env_route, route_index


def action_moves(dim: int) -> np.ndarray:
    """Velocity of each action, (n_actions, dim): the unit moves, then stay (0)."""
    moves = unit_moves(dim).reshape(-1, dim)
    return np.concatenate([moves, np.zeros((1, dim), dtype=np.int64)])


def stay_action(dim: int) -> int:
    return len(action_moves(dim)) - 1


def move_index(direction, dim: int) -> np.ndarray:
    """Action index of each unit move in direction (n, dim); raises if one is not a unit move."""
    d = np.asarray(direction, dtype=np.int64).reshape(-1, dim)
    moves = unit_moves(dim).reshape(-1, dim)
    hit = np.all(d[:, None, :] == moves[None], axis=2)
    if not np.all(hit.sum(axis=1) == 1):
        raise ValueError("every direction must be one unit move")
    return np.argmax(hit, axis=1)


def ca1_tensor(out: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    """CA1 output (2 Ns, n) -> the PFC's input tensor (n, 2 Ns), float32."""
    return torch.from_numpy(np.ascontiguousarray(out.T, dtype=np.float32)).to(device)


def ca1_z(s_hat: np.ndarray, lec: torch.Tensor | None = None) -> torch.Tensor:
    """CA1 output [s_hat; x - s_hat] as the PFC's input (n, 2 Ns), float32. s_hat (Ns, n) from
    HPCBatch; lec (n, Ns) the content x placed in LEC by PFC (None: x = 0, e = -s_hat). Equals
    ca1_tensor(HPCBatch.ca1_output(lec)) up to float32 rounding; gradients flow into lec."""
    s = torch.from_numpy(np.ascontiguousarray(s_hat.T, dtype=np.float32))
    if lec is not None:
        s = s.to(lec.device)
    return torch.cat([s, -s if lec is None else lec - s], dim=1)


@dataclass
class Room:
    """One room (Box) of the grid range, walked once along its default route (track / snake) with
    exact path integration, as ca1_check.encode_env. Holds what every placement in it shares."""

    scaffold: Scaffold
    box: Box
    route: np.ndarray          # (L, dim) route positions; item i of a placement is bound at route[i]
    route_flat: np.ndarray     # (L,) flat grid index
    P: np.ndarray              # (Np, L) place states along the route
    P_pinv: np.ndarray         # (L, Np)
    pinv_cutoff: str = "rank"

    @classmethod
    def build(cls, scaffold: Scaffold, box: Box, pinv_cutoff: str = "rank") -> Room:
        grid = scaffold.grid
        route = env_route(box)
        g = integrate(grid, grid.encode(route[0])[:, 0], velocities(route if box.dim == 2 else route[:, 0]))
        P = scaffold.place(g)
        return cls(scaffold, box, route, grid.flatten(route), P, pinv(P, pinv_cutoff), pinv_cutoff)

    @property
    def grid(self) -> GridCode:
        return self.scaffold.grid

    @property
    def n_positions(self) -> int:
        return len(self.route_flat)

    def coef(self, g: np.ndarray) -> np.ndarray:
        """c(g) = P^+ ReLU(W_pg g - theta), (L, n): s_hat = S_env c(g) in every placement."""
        return self.P_pinv @ self.scaffold.place(g)

    def route_index(self, pos) -> np.ndarray:
        """Route index of positions (n, dim) inside the room; -1 outside."""
        return route_index(self.box, pos)

    def memory(self, items: np.ndarray) -> EpisodeMemory:
        """The reference EpisodeMemory of one placement, items (Ns, L) in route order (for checks)."""
        start = self.route[0] if self.box.dim == 2 else self.route[0, 0]
        vel = velocities(self.route if self.box.dim == 2 else self.route[:, 0])
        return EpisodeMemory.encode_walk(self.scaffold, start, vel, items, pinv_cutoff=self.pinv_cutoff)


class HPCBatch:
    """MEC -> CA3 -> CA1 for a batch of n trials, each in its own placement of the room.

    vocab (Ns, K): the item vocabulary; env_items (n, L): vocabulary id bound at each route position
    of trial j's environment. MEC is held as module phases (pi_noise layout), one column per trial,
    so every trial has its own velocity. noise: the "velocity" model of hpc.pi_noise, or None for
    exact path integration. It acts on the steps whose commanded velocity is not 0 (a held position
    does not drift; this keeps the error comparable to the hand-set PFC, whose walk has exactly k
    moving steps); noise_on_stay=True applies it on every step, as interface.HPCLoop does.
    n_iter: scaffold iterations of a pattern completion (complete); gram: the vocabulary's Gram matrix
    vocab^T vocab (K, K), computed on the first completion when not given.
    """

    def __init__(self, room: Room, vocab: np.ndarray, env_items: np.ndarray, noise: NoiseModel | None = None,
                 rng: Rng | None = None, noise_on_stay: bool = False, n_iter: int = 1,
                 gram: np.ndarray | None = None):
        if noise is not None and noise.kind != "velocity":
            raise ValueError(f"only the 'velocity' noise model is used here, got {noise.kind!r}")
        if noise is not None and rng is None:
            raise ValueError("a noise model needs an rng")
        env_items = np.asarray(env_items, dtype=np.int64)
        if env_items.ndim != 2 or env_items.shape[1] != room.n_positions:
            raise ValueError(f"env_items must be (n, {room.n_positions}), got {env_items.shape}")
        self.room = room
        self.vocab = vocab
        self.env_items = env_items
        self.noise = noise
        self.rng = rng
        self.noise_on_stay = noise_on_stay
        self.n_iter = n_iter
        self.gram = gram
        self.moves = action_moves(room.grid.dim)
        self.ph: np.ndarray | None = None

    @property
    def grid(self) -> GridCode:
        return self.room.grid

    @property
    def n_sensory(self) -> int:
        return self.vocab.shape[0]

    @property
    def n(self) -> int:
        return len(self.env_items)

    @property
    def g(self) -> np.ndarray:
        """One-hot grid states (n_grid, n)."""
        return encode_phases(self.grid, self.ph)

    def reset(self, pos, lec: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Set MEC to the exact grid state of the current positions pos (n, dim); returns CA1 there."""
        pos = np.asarray(pos, dtype=np.int64).reshape(self.n, self.grid.dim)
        self.ph = axis_phases(self.grid, pos)
        return self.ca1_output(lec)

    def s_hat(self) -> np.ndarray:
        """CA1's prediction S_env c(g) for every trial, (Ns, n)."""
        c = self.room.coef(self.g)                                     # (L, n)
        W = np.zeros((self.vocab.shape[1], self.n))
        np.add.at(W, (self.env_items.T, np.arange(self.n)[None, :]), c)  # add.at: repeated ids sum
        return self.vocab @ W

    def ca1_output(self, lec: np.ndarray | None = None) -> dict[str, np.ndarray]:
        s_hat = self.s_hat()
        e = -s_hat if lec is None else lec - s_hat
        return {"s_hat": s_hat, "e": e, "out": np.concatenate([s_hat, e], axis=0)}

    def move_velocity(self, v) -> None:
        """Move every trial by its integer velocity v (n, dim), plus the noise (no CA1 output)."""
        if self.ph is None:
            raise RuntimeError("call reset first")
        v = np.asarray(v, dtype=np.int64).reshape(self.n, self.grid.dim).T     # (dim, n)
        ph = shift_phases(self.grid, self.ph, v)
        if self.noise is not None:
            noisy, _ = noise_step(self.room.scaffold, ph, self.noise, self.rng)    # drawn for every trial
            ph = noisy if self.noise_on_stay else np.where(np.any(v != 0, axis=0)[None, None, :], noisy, ph)
        self.ph = ph

    def move(self, actions) -> None:
        """Move by action indices (n,) (see action_moves), no CA1 output."""
        a = np.asarray(actions, dtype=np.int64).reshape(self.n)
        self.move_velocity(self.moves[a])

    def step_velocity(self, v, lec: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Move every trial by its integer velocity v (n, dim), plus the noise; CA1 at the new address."""
        self.move_velocity(v)
        return self.ca1_output(lec)

    def step(self, actions, lec: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Move by action indices (n,) (see action_moves)."""
        self.move(actions)
        return self.ca1_output(lec)

    def place_from_lec(self, lec: np.ndarray, which=None) -> np.ndarray:
        """p_in = ReLU(W_ps x) with each trial's own W_ps = P S_env^+ for the content lec (Ns, n), for the trials
        in which (bool (n,), default all): (Np, number selected). Needs distinct items in each environment."""
        sel = np.ones(self.n, dtype=bool) if which is None else np.asarray(which, dtype=bool)
        ids = self.env_items[sel]                                           # (m, L)
        if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
            raise NotImplementedError("pattern completion with repeated items (aliasing) is not implemented")
        if self.gram is None:
            self.gram = self.vocab.T @ self.vocab
        b = (self.vocab.T @ lec[:, sel]).T                                  # (m, K) S^T x over the vocabulary
        rows = np.arange(len(ids))[:, None]
        G_env = self.gram[ids[:, :, None], ids[:, None, :]]                 # (m, L, L)
        coef = np.linalg.solve(G_env, b[rows, ids][..., None])[..., 0]      # (m, L) S_env^+ x
        return relu_threshold(self.room.P @ coef.T, 0.0)

    def complete(self, lec: np.ndarray, which=None) -> np.ndarray:
        """LEC -> CA3 pattern completion (interface.Command.complete) for the trials in which (bool (n,), default
        all): MEC is set to the address recalled from the content lec (Ns, n) through the scaffold,
            p_in = ReLU(W_ps x),  (p, g) = scaffold.iterate(p_in, n_iter)
        (Vector-HaSH's cue recall, as EpisodeMemory.recall); the other trials keep their address. Returns the
        recalled flat addresses of the selected trials. CA1's output: ca1_output afterwards."""
        sel = np.ones(self.n, dtype=bool) if which is None else np.asarray(which, dtype=bool)
        if self.ph is None:
            raise RuntimeError("call reset first")
        if not sel.any():
            return np.empty(0, dtype=np.int64)
        _, g = self.room.scaffold.iterate(self.place_from_lec(lec, sel), self.n_iter)
        ph = phases_of_state(self.grid, g)
        self.ph = self.ph.copy()
        self.ph[..., sel] = ph
        return decode_phases(self.grid, ph)

    def address(self) -> np.ndarray:
        """Flat position index of each trial's grid state. For evaluation only, PFC does not see it."""
        return decode_phases(self.grid, self.ph)

    def route_index(self) -> np.ndarray:
        """Route index of each trial's address in the room; -1 outside. For evaluation only."""
        return self.room.route_index(self.grid.unflatten(self.address()))

    def item_at(self, route_idx) -> np.ndarray:
        """Vocabulary id bound at route index route_idx (n,) of each trial's environment; -1 outside."""
        ri = np.asarray(route_idx, dtype=np.int64)
        out = np.full(self.n, -1, dtype=np.int64)
        ok = ri >= 0
        out[ok] = self.env_items[np.flatnonzero(ok), ri[ok]]
        return out

    def select(self, keep) -> None:
        """Keep only the trials where keep is True (with their environments)."""
        keep = np.asarray(keep, dtype=bool)
        self.ph = self.ph[..., keep]
        self.env_items = self.env_items[keep]
