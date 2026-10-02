"""Re-run Vector-HaSH notebook experiments with hpcpfc_lab.hpc, for regression tests.

Given np.random.RandomState(seed), each function draws random numbers in the
same order and with the same shapes as the notebook executed with
np.random.seed(seed) at the top (the baseline runs described in
agent-lab/handoffs/2026-10-02_vhash-*.md), so results compare seed by seed.
numpy >= 2 reproduces that legacy stream except that randn values can differ in
the last bits (~1e-14; their signs are identical), so comparisons need a float
tolerance. Given a np.random.Generator, the same experiment runs on a fresh stream.

Reproduced (FieteLab/VectorHaSH, commit c71317d):
    fig2     Scaffold_testing_Fig_2.ipynb cells 3 and 6 (capacity incl. the
             test_generalization variant, which shares the random stream; scaffold basin)
    fig3     Full_model_testing_Fig_3.ipynb cells 1, 2, 6, 4 in the author's
             execution order (cue recall vs number of patterns; cue basin)
    rooms11  11Rooms_11Maps_Fig_4.ipynb cells 2-20 (path-integration replay of
             room 0), with the true actions instead of the MLP's predictions
             (the MLP's training accuracy was 1.0 in every baseline run, so the actions are identical)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.path_integration import shift
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold, hebbian_W_gp
from hpcpfc_lab.hpc.sensory import SensoryBinding, recall_from_cue


# --- experiment parameters (notebook values) ---------------------------------

@dataclass(frozen=True)
class Fig2Params:
    Np_lst: tuple[int, ...] = (25, 350)
    n_iter: int = 2
    Npatts_lst: tuple[int, ...] = tuple(range(1, 3601, 100))
    pflip: float = 0.0
    fixed_point_tol: float = 0.003      # num_correct criterion on ||p - p_true|| / Np
    capacity_errthresh: float = 0.001   # cell 4
    basin: bool = True
    basin_Np: int = 400
    basin_noise: tuple[float, ...] = tuple(np.arange(0, 10.5, 0.5))
    basin_runs: int = 100
    basin_tol: float = 1e-6             # on ||p - p_true||


@dataclass(frozen=True)
class Fig3Params:
    Npatts_lst: tuple[int, ...] = tuple(range(1, 3601, 200))
    cue_basin: bool = True
    cue_Npatts: int = 600
    cue_flip: tuple[float, ...] = tuple(np.arange(0, 0.55, 0.05))
    cue_runs: int = 100
    cue_tol: float = 1e-6               # on ||s - s_clean||


@dataclass(frozen=True)
class Rooms11Params:
    room_length: int = 10
    room_offset: tuple[int, int] = (30, 30)          # cell 10, room 0
    n_rooms: int = 11
    random_offsets: tuple[int, ...] = field(default_factory=lambda: tuple(range(20, 375, 15)))  # cell 9


# --- helpers -----------------------------------------------------------------

def notebook_capacity(err: np.ndarray, Npatts_lst, n_pos: int, errthresh: float) -> int:
    """Fig. 2 cell 4: last Npatts before the first mean error above errthresh."""
    bad = np.flatnonzero(err > errthresh)
    if len(bad) == 0:
        return n_pos
    return int(Npatts_lst[max(bad[0] - 1, 0)])


def mutual_information_per_bit(l1_err: np.ndarray) -> np.ndarray:
    """Fig. 3 cell 3: MI per input bit of a binary channel with bit error l1_err."""
    m = 1 - 2 * np.asarray(l1_err, dtype=float)
    a, b = (1 + m) / 2, (1 - m) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        S = -a * np.log2(a) - b * np.log2(b)
    return 1 - np.where(m == 1, 0.0, S)


def _check_rng(rng: Rng):
    if not isinstance(rng, (np.random.RandomState, np.random.Generator)):
        raise TypeError("rng must be np.random.RandomState (notebook stream) or np.random.Generator")


# --- Fig. 2 ------------------------------------------------------------------

def fig2(cfg: HPCConfig, rng: Rng, prm: Fig2Params = Fig2Params()) -> dict[str, np.ndarray]:
    """Scaffold capacity (cell 3) and basin (cell 6). cfg gives the grid, c, theta, mask."""
    _check_rng(rng)
    if prm.pflip != 0:
        raise NotImplementedError("only the baseline pflip = 0 is reproduced")
    grid = GridCode(cfg.periods, cfg.dim)
    gbook = grid.codebook()
    shape = (len(prm.Np_lst), len(prm.Npatts_lst))
    out = {k: np.empty(shape) for k in ("err_trained", "n_correct_trained", "err_all", "n_correct_all")}

    for i, Np in enumerate(prm.Np_lst):
        sc = Scaffold.random(grid, Np, cfg.conn_prob, cfg.theta, rng, cfg.mask)
        pbook = sc.place(gbook)
        for k, Npatts in enumerate(prm.Npatts_lst):
            # The notebook trains on pbook + N(0, pflip); with pflip = 0 the draw only advances the stream.
            noisy = pbook + rng.normal(0, prm.pflip, size=pbook.shape)
            sc.W_gp = hebbian_W_gp(gbook[:, :Npatts], noisy[:, :Npatts])
            p, _ = sc.iterate(pbook, prm.n_iter)
            err = np.linalg.norm(p - pbook, axis=0) / Np
            ok = err < prm.fixed_point_tol
            out["err_trained"][i, k] = err[:Npatts].mean()
            out["n_correct_trained"][i, k] = ok[:Npatts].sum()
            out["err_all"][i, k] = err.mean()
            out["n_correct_all"][i, k] = ok.sum()
    out["capacity"] = np.array([notebook_capacity(e, prm.Npatts_lst, grid.n_pos, prm.capacity_errthresh)
                                for e in out["err_trained"]])

    if prm.basin:
        sc = Scaffold.random(grid, prm.basin_Np, cfg.conn_prob, cfg.theta, rng, cfg.mask)
        pbook = sc.place(gbook)
        sc.W_gp = hebbian_W_gp(gbook, pbook)
        mean_p_norm = np.mean(np.linalg.norm(pbook, axis=0))
        correct = np.zeros((prm.basin_runs, len(prm.basin_noise), grid.n_pos), dtype=bool)
        for b in range(prm.basin_runs):
            for j, nv in enumerate(prm.basin_noise):
                noise = rng.normal(0, 1, size=pbook.shape) / np.sqrt(prm.basin_Np)
                p, _ = sc.iterate(pbook + nv * noise * mean_p_norm, 1)
                correct[b, j] = np.linalg.norm(p - pbook, axis=0) < prm.basin_tol
        out["basin_noise"] = np.array(prm.basin_noise)
        out["basin_p_correct_per_pos"] = correct.mean(axis=0)            # (n_noise, n_pos)
        out["basin_p_correct"] = out["basin_p_correct_per_pos"].mean(axis=1)
    return out


# --- Fig. 3 ------------------------------------------------------------------

def fig3(cfg: HPCConfig, rng: Rng, prm: Fig3Params = Fig3Params()) -> dict[str, np.ndarray]:
    """Cue recall vs number of stored patterns (cells 1-3) and cue basin (cells 6, 4)."""
    _check_rng(rng)
    grid = GridCode(cfg.periods, cfg.dim)
    gbook = grid.codebook()
    Ns, Np = cfg.n_sensory, cfg.n_place
    out: dict[str, np.ndarray] = {}

    sbook = np.sign(rng.standard_normal((Ns, grid.n_pos)))                      # cell 1
    sc = Scaffold.from_config(cfg, rng)                                          # cell 2
    pbook = sc.place(gbook)
    sc.W_gp = hebbian_W_gp(gbook, pbook)
    err_l1, err_pc = [], []
    for N in prm.Npatts_lst:
        binding = SensoryBinding.fit(sbook[:, :N], pbook[:, :N])
        r = recall_from_cue(sc, binding, sbook[:, :N], cfg.n_iter)
        err_l1.append(np.average(np.abs(r["s"] - sbook[:, :N])) / 2)
        err_pc.append(np.linalg.norm(r["p"] - pbook[:, :N]) / Np)
    out["err_sensl1"] = np.array(err_l1)
    out["err_pc"] = np.array(err_pc)
    out["MI"] = mutual_information_per_bit(out["err_sensl1"])                    # cell 3

    if prm.cue_basin:
        sc = Scaffold.from_config(cfg, rng)                                      # cell 6 (new W_pg)
        pbook = sc.place(gbook)
        sc.W_gp = hebbian_W_gp(gbook, pbook)
        N = prm.cue_Npatts
        sbook = np.sign(rng.normal(0, 1, size=(Ns, grid.n_pos)))                 # cell 4
        binding = SensoryBinding.fit(sbook[:, :N], pbook[:, :N])
        s_clean = recall_from_cue(sc, binding, sbook[:, :N], 1)["s"]
        correct = np.zeros((prm.cue_runs, len(prm.cue_flip), N), dtype=bool)
        for b in range(prm.cue_runs):
            for j, f in enumerate(prm.cue_flip):
                s_init = sbook[:, :N] * np.sign(rng.uniform(0, 1, size=(Ns, N)) - f)
                s = recall_from_cue(sc, binding, s_init, 1)["s"]
                correct[b, j] = np.linalg.norm(s - s_clean, axis=0) < prm.cue_tol
        out["cue_flip"] = np.array(prm.cue_flip)
        out["cue_p_correct"] = correct.mean(axis=(0, 2))
    return out


# --- 11Rooms path integration --------------------------------------------------

def snake_route(length: int, offset) -> np.ndarray:
    """11Rooms cell 7: boustrophedon through a length x length room, shape (length**2, 2)."""
    route = []
    for i in range(length):
        for j in range(length):
            route.append((j, i) if i % 2 == 0 else (length - j - 1, i))
    return np.array(route) + np.asarray(offset)


def rooms11(cfg: HPCConfig, rng: Rng, prm: Rooms11Params = Rooms11Params()) -> dict[str, np.ndarray]:
    """Replay the room-0 route by path integration; errors of g, p, s at every step."""
    _check_rng(rng)
    grid = GridCode(cfg.periods, cfg.dim)
    sc = Scaffold.from_config(cfg, rng)                                          # cells 2-3
    # cell 4 trains W_gp on all positions; the replay does not use it (no random draws).
    for _ in range(prm.n_rooms):                                                 # cell 9, overwritten by cell 10
        rng.choice(np.array(prm.random_offsets))
        rng.choice(np.array(prm.random_offsets))
    route = snake_route(prm.room_length, prm.room_offset)                       # cells 7, 10
    Ns = cfg.n_sensory
    sbook = np.sign(rng.standard_normal((Ns, grid.side, grid.side)))            # cell 16
    s_route = sbook[:, route[:, 0], route[:, 1]]
    p_route = sc.place_of_positions(route)
    binding = SensoryBinding.fit(s_route, p_route)                              # cell 17 (sensorymap)

    velocities = list(np.diff(route, axis=0)) + [None]                           # last action: stop
    n = len(route)
    out = {k: np.zeros(n) for k in ("err_g", "err_p", "err_s")}
    decoded = np.zeros((n, 2), dtype=int)
    g = grid.encode(route[0])[:, 0]
    for t in range(n):                                                           # cell 20
        decoded[t] = grid.decode(g)[0]
        out["err_g"][t] = np.sum(np.abs(g - grid.encode(route[t])[:, 0]))
        p = sc.place(g)
        out["err_p"][t] = np.sum(np.abs(p - p_route[:, t])) / (2 * sc.n_place)
        s = binding.sensory_from_place(p)
        out["err_s"][t] = np.linalg.norm(s - s_route[:, t]) / (2 * Ns)
        if velocities[t] is not None:
            g = shift(grid, g, velocities[t])
    out["route"] = route
    out["decoded"] = decoded
    return out
