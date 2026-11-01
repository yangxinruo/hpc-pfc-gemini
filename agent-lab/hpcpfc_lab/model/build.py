"""Fixed weights of the v1.1 model and the assembled HPCModel.

The scaffold (W_hg, W_gh) is drawn with the numpy reference code (hpc.scaffold) from
np.random.default_rng(seed), in the lab's order (W_pg and its mask, then anything else), so a
seed gives the same scaffold as the lab runs (T0, CA1, T1). E is drawn next from the same rng.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.mec import module_mean_winner


@dataclass
class FixedWeights:
    scaffold: Scaffold        # numpy reference (W_pg = W_hg, W_gp = W_gh)
    wta_scale: np.ndarray     # (N_g,), see mec.module_mean_winner

    @property
    def grid(self) -> GridCode:
        return self.scaffold.grid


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


def draw_seed(cfg: ModelConfig, seed: int) -> tuple[FixedWeights, np.ndarray]:
    """Scaffold, then E, from np.random.default_rng(seed)."""
    rng = np.random.default_rng(seed)
    fixed = draw_fixed(cfg, rng)
    return fixed, random_embedding(cfg.n_vocab, cfg.n_s, rng)


def build_model(cfg: ModelConfig, seed: int):
    """HPCModel for one seed: scaffold and E from default_rng(seed); exit 1 from a torch.Generator
    seeded with `seed`."""
    from hpcpfc_lab.model.step import HPCModel

    fixed, E = draw_seed(cfg, seed)
    return HPCModel(cfg, fixed, E, seed=seed)
