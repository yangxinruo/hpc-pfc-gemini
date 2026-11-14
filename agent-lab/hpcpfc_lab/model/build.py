"""Fixed weights of the v1.1 model and the assembled HPCModel.

The scaffold (W_hg, W_gh) is drawn with the numpy reference code (hpc.scaffold) from
np.random.default_rng(seed), in the lab's order (W_pg and its mask, then anything else), so a
seed gives the same scaffold as the lab runs (T0, CA1, T1). E is drawn next from the same rng.

The phasor MEC (cfg.mec = "phasor", v2.0) has its own fixed weights (PhasorFixed): from the same default_rng(seed),
the phase offsets, then W_hg (dense Gaussian), then E; theta and W_gh are computed from them over all lattice points.

The place-cell CA3 (cfg.ca3_code = "lattice", v3.2 spec section 3, v3.3 spec 3.1) draws nothing but the phase offsets
(then E): cell i = (a, b) has its field centre at p_i = (t_a, t_b), t = ca3_offset + ca3_spacing * m inside
(-ca3_margin, phasor_side - 1 + ca3_margin); W_hg[i] = g(p_i) / n_waves and theta = ca3_theta, a constant. It has no
W_gh (CA3 does not project back to MEC; the jump target comes from CA1, model.ca1_slots).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns
from hpcpfc_lab.model.config import ModelConfig, lattice_axis
from hpcpfc_lab.model.mec import module_mean_winner
from hpcpfc_lab.model.mec_phasor import PlaneLattice, phasor_code, wave_vectors


@dataclass
class FixedWeights:
    scaffold: Scaffold        # numpy reference (W_pg = W_hg, W_gp = W_gh)
    wta_scale: np.ndarray     # (N_g,), see mec.module_mean_winner

    @property
    def grid(self) -> GridCode:
        return self.scaffold.grid


@dataclass
class PhasorFixed:
    """Fixed weights of the phasor MEC and its CA3 (decisions 2026-11-08: the slow weights are fixed)."""

    periods: tuple[float, ...]
    offsets: np.ndarray       # (n_modules, 3) phase offset per (module, direction)
    side: int
    W_hg: np.ndarray          # (N_h, N_g) dense Gaussian; lattice code: row i = g(centre i) / n_waves
    theta: float              # the (1 - phasor_active) quantile of W_hg g over all cells and lattice points; lattice
                              # code: the constant ca3_theta
    W_gh: np.ndarray | None   # (N_g, N_h) ridge fit of g from h over all lattice points; None for the lattice code
    centres: np.ndarray | None = None   # (N_h, 2) field centres of the lattice code

    @property
    def lattice(self) -> PlaneLattice:
        return PlaneLattice(self.side)


def phasor_ca3(G: np.ndarray, W_hg: np.ndarray, active: float, ridge: float) -> tuple[float, np.ndarray, np.ndarray]:
    """theta, W_gh and H for lattice codes G (n_pos, N_g): theta puts a fraction `active` of all (position, cell)
    pre-activations above threshold; W_gh = G^T H (H^T H + lam I)^{-1}, lam = ridge * trace(H^T H) / N_h."""
    pre = G @ W_hg.T
    theta = float(np.quantile(pre, 1 - active))
    H = np.maximum(pre - theta, 0)
    A = H.T @ H
    lam = ridge * np.trace(A) / A.shape[0]
    W_gh = np.linalg.solve(A + lam * np.eye(A.shape[0]), H.T @ G).T
    return theta, W_gh, H


def lattice_centres(cfg: ModelConfig) -> np.ndarray:
    """Field centres (N_h, 2) of the place-cell CA3: the square lattice of lattice_axis, cell index a * n_axis + b."""
    t = lattice_axis(cfg.ca3_spacing, cfg.ca3_offset, cfg.ca3_margin, cfg.phasor_side)
    xs, ys = np.meshgrid(t, t, indexing="ij")
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def draw_phasor(cfg: ModelConfig, rng: Rng) -> PhasorFixed:
    """Phase offsets, then W_hg, from rng; theta and W_gh computed over the side x side lattice points. The lattice
    code draws the offsets only: W_hg is the grid code at the field centres, theta is cfg.ca3_theta."""
    M = len(cfg.phasor_periods)
    offsets = rng.uniform(0, 2 * np.pi, (M, 3))
    if cfg.ca3_code == "lattice":
        centres = lattice_centres(cfg)
        K = wave_vectors(cfg.phasor_periods)
        W_hg = phasor_code(centres, K, offsets) / len(K)
        return PhasorFixed(cfg.phasor_periods, offsets, cfg.phasor_side, W_hg, float(cfg.ca3_theta), None, centres)
    W_hg = rng.standard_normal((cfg.n_h, 6 * M))
    lattice = PlaneLattice(cfg.phasor_side)
    G = phasor_code(lattice.all_positions(), wave_vectors(cfg.phasor_periods), offsets)
    theta, W_gh, _ = phasor_ca3(G, W_hg, cfg.phasor_active, cfg.phasor_ridge)
    return PhasorFixed(cfg.phasor_periods, offsets, cfg.phasor_side, W_hg, theta, W_gh)


def hpc_config(cfg: ModelConfig, n_sensory: int | None = None) -> HPCConfig:
    """The numpy HPCConfig with the same scaffold settings."""
    return HPCConfig(periods=cfg.periods, dim=cfg.dim, n_place=cfg.n_h, conn_prob=cfg.conn_prob,
                     theta=cfg.theta, n_iter=1, n_sensory=n_sensory, mask=cfg.mask)


def fixed_from_scaffold(cfg: ModelConfig, scaffold: Scaffold) -> FixedWeights:
    """W_gh = Hebbian over all scaffold states (if not trained yet) and the WTA scale."""
    grid = scaffold.grid
    if scaffold.W_gp is None:
        scaffold.train_hebbian(grid.all_positions())
    if cfg.wta_scale == "none":
        scale = np.ones(grid.n_grid)
    else:
        scale = module_mean_winner(grid, scaffold.W_gp @ scaffold.place(grid.codebook()))
    return FixedWeights(scaffold, scale)


def draw_fixed(cfg: ModelConfig, rng: Rng) -> FixedWeights:
    return fixed_from_scaffold(cfg, Scaffold.from_config(hpc_config(cfg), rng))


def random_embedding(n_vocab: int, n_s: int, rng: Rng) -> np.ndarray:
    """E: rows +-1/sqrt(N_s), shape (n_vocab, N_s) (same draw as hpc.sensory.random_patterns)."""
    return random_patterns(n_s, n_vocab, rng).T / np.sqrt(n_s)


def draw_seed(cfg: ModelConfig, seed: int) -> tuple[FixedWeights | PhasorFixed, np.ndarray]:
    """Scaffold (or the phasor fixed weights), then E, from np.random.default_rng(seed)."""
    rng = np.random.default_rng(seed)
    fixed = draw_phasor(cfg, rng) if cfg.mec == "phasor" else draw_fixed(cfg, rng)
    return fixed, random_embedding(cfg.n_vocab, cfg.n_s, rng)


def build_model(cfg: ModelConfig, seed: int):
    """HPCModel for one seed: scaffold and E from default_rng(seed); exit 1 from a torch.Generator
    seeded with `seed`."""
    from hpcpfc_lab.model.step import HPCModel

    fixed, E = draw_seed(cfg, seed)
    return HPCModel(cfg, fixed, E, seed=seed)
