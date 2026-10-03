"""T0-style check without training: path integration + cue recall as one pipeline.

For one seed: build the scaffold over the whole grid range, then for each
environment size walk the environment once (path integration), bind one random
+-1 item per visited position, and query
    position -> item     (along the encoding route and along a new random walk)
    item -> position     (clean cues; noisy cues with and without the scaffold)
    item -> walk -> item (recall a position from its item, move by v, read out)
Everything is exact by construction while Npatts <= Np (position -> item) and
Npatts <= Ns (item -> position); the sweep shows where and why it stops being exact.

Criteria (docs: agent-lab/handoffs/2026-10-02_t0-walk-recall.md):
    A  exact by construction; a failure is a bug
       A1 path integration equals the encoding (route, random walk, full laps)
       A2 position -> item exact for Npatts <= Np (and the place matrix has full column rank)
       A3 item -> position errors are exactly the scaffold's non-fixed points (Npatts <= Ns, n_iter = 1)
       A4 item -> walk -> item exact from fixed starting points (Npatts <= Np)
    B  must fall inside the Vector-HaSH baseline bands given in the config (else stop and look)
       B1 position -> item bit error per environment size
       B2 number of non-fixed points over the whole grid range
       B3 noisy cue: fraction of recalls identical to the clean-cue recall
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hpcpfc_lab.hpc.config import HPCConfig
from hpcpfc_lab.hpc.episode import EpisodeMemory, ring_distance, scaffold_fixed_points
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.path_integration import integrate
from hpcpfc_lab.hpc.routes import Box, box_route, random_walk, unit_moves, velocities
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns


# --- parameters ----------------------------------------------------------------

@dataclass(frozen=True)
class T0Params:
    """Sweep of one T0 run.

    env_sizes:            track length (1D) or room side (2D) of each environment
    env_lower:            lower corner of every environment
    walk_velocities:      velocities v of the item -> walk -> item queries
    random_walk_factor:   steps of the new random walk per environment position
    flip_fracs:           fraction of cue bits flipped (noisy cues)
    flip_env_sizes:       environment sizes that get the noisy-cue sweep
    flip_draws:           noisy cues drawn per item and flip fraction
    ns_control:           Ns of the control that only lowers Ns (None: skip)
    ns_control_env_size:  environment size of that control
    near_distance:        a wrong decode within this ring / torus L1 distance counts as "near"
    """

    env_sizes: tuple[int, ...]
    env_lower: tuple[int, ...] = (0,)
    walk_velocities: tuple = (1,)
    random_walk_factor: int = 2
    flip_fracs: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4)
    flip_env_sizes: tuple[int, ...] = ()
    flip_draws: int = 20
    ns_control: int | None = None
    ns_control_env_size: int | None = None
    near_distance: int = 2

    def __post_init__(self):
        for name in ("env_sizes", "env_lower", "flip_fracs", "flip_env_sizes"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "walk_velocities",
                           tuple(v if np.isscalar(v) else tuple(v) for v in self.walk_velocities))
        missing = set(self.flip_env_sizes) - set(self.env_sizes)
        if missing:
            raise ValueError(f"flip_env_sizes {sorted(missing)} are not in env_sizes")


@dataclass(frozen=True)
class T0Criteria:
    """Baseline bands for the B criteria (empty: not checked).

    bit_error_bands:   env size -> (low, high) of the position -> item bit error (B1)
    nonfixed_max:      max number of non-fixed points over the whole grid range (B2)
    same_as_clean_bands: env size -> flip fraction -> (low, high) (B3)
    """

    bit_error_bands: dict[int, tuple[float, float]] = field(default_factory=dict)
    nonfixed_max: int | None = None
    same_as_clean_bands: dict[int, dict[float, tuple[float, float]]] = field(default_factory=dict)


def _hpc_config_from_dict(data: dict) -> HPCConfig:
    kwargs = {k: v for k, v in data.items() if not k.startswith("_")}
    unknown = set(kwargs) - {f.name for f in dataclasses.fields(HPCConfig)}
    if unknown:
        raise ValueError(f"unknown hpc config keys: {sorted(unknown)}")
    return HPCConfig(**kwargs)


def _criteria_from_dict(data: dict) -> T0Criteria:
    data = {k: v for k, v in data.items() if not k.startswith("_")}
    return T0Criteria(
        bit_error_bands={int(k): tuple(v) for k, v in data.get("bit_error_bands", {}).items()},
        nonfixed_max=data.get("nonfixed_max"),
        same_as_clean_bands={int(k): {float(f): tuple(b) for f, b in d.items()}
                             for k, d in data.get("same_as_clean_bands", {}).items()},
    )


def load_t0_config(path: str | Path) -> tuple[HPCConfig, T0Params, T0Criteria, list[int], dict]:
    """Read {"hpc": ..., "t0": ..., "criteria": ..., "seeds": [...]} from JSON.

    Returns (hpc config, T0 params, criteria, seeds, raw dict for run_meta).
    """
    raw = json.loads(Path(path).read_text())
    unknown = {k for k in raw if not k.startswith("_")} - {"hpc", "t0", "criteria", "seeds"}
    if unknown:
        raise ValueError(f"unknown top-level keys in {path}: {sorted(unknown)}")
    cfg = _hpc_config_from_dict(raw["hpc"])
    if cfg.n_sensory is None:
        raise ValueError("T0 needs hpc.n_sensory")
    prm = T0Params(**{k: v for k, v in raw["t0"].items() if not k.startswith("_")})
    crit = _criteria_from_dict(raw.get("criteria", {}))
    return cfg, prm, crit, list(raw.get("seeds", [0])), raw


# --- one seed ----------------------------------------------------------------------

def _uniform(rng: Rng, shape) -> np.ndarray:
    return rng.uniform(0, 1, size=shape)


def _all_cols(mask: np.ndarray) -> np.ndarray:
    return np.all(mask, axis=0)


def _laps_return_to_start(grid: GridCode) -> bool:
    """A1: side steps of each unit move bring the grid state back to the start."""
    g0 = grid.encode(grid.unflatten([0])[0])[:, 0]
    return all(np.array_equal(integrate(grid, g0, [v] * grid.side)[:, -1], g0)
               for v in unit_moves(grid.dim))


def _matrix_rank(sv: np.ndarray, shape) -> int:
    """Rank with numpy's default tolerance (np.linalg.matrix_rank)."""
    return int(np.sum(sv > sv.max() * max(shape) * np.finfo(float).eps))


def _run_env(sc: Scaffold, box: Box, sbook: np.ndarray, fixed_all: np.ndarray,
             cfg: HPCConfig, prm: T0Params, rng: Rng) -> tuple[dict, dict]:
    grid = sc.grid
    route = box_route(box)
    flat = grid.flatten(route)
    items = sbook[:, flat]
    mem = EpisodeMemory.encode_walk(sc, route[0], velocities(route), items)
    n = len(route)
    ids = np.arange(n)
    fixed = fixed_all[flat]
    out: dict = {"size": box.size, "n_positions": n, "n_over_Np": n / sc.n_place}
    arrays: dict = {"route_flat": flat, "fixed": fixed}

    # A1: path integration
    out["pi_max_abs_err"] = float(np.max(np.abs(mem.g_route - grid.encode(route))))
    walk = random_walk(box, prm.random_walk_factor * n, rng)
    g_walk = integrate(grid, grid.encode(walk[0])[:, 0], velocities(walk))
    out["pi_walk_max_abs_err"] = float(np.max(np.abs(g_walk - grid.encode(walk))))

    # place matrix along the route
    sv = np.linalg.svd(mem.p_route, compute_uv=False)
    out["rank"] = _matrix_rank(sv, mem.p_route.shape)
    out["min_sv"] = float(sv[-1])
    out["max_sv"] = float(sv[0])

    # position -> item, along the encoding route
    s_hat = mem.predict_items(mem.g_route)
    bit_wrong = s_hat != items
    out["pos2item_bit_error"] = float(bit_wrong.mean())
    out["pos2item_exact"] = float(np.mean(~bit_wrong.any(axis=0)))
    out["pos2item_nearest_acc"] = float(np.mean(mem.nearest_item(s_hat) == ids))
    arrays["pos2item_bits_wrong"] = bit_wrong.sum(axis=0)

    # position -> item, along a new random walk through the same environment
    walk_idx = mem.route_index(grid.flatten(walk))
    s_walk = mem.predict_items(g_walk)
    out["walk_pos2item_exact"] = float(np.mean(_all_cols(s_walk == items[:, walk_idx])))
    out["walk_matches_route"] = bool(np.array_equal(s_walk, s_hat[:, walk_idx]))

    # item -> position, clean cues
    r = mem.recall(items, cfg.n_iter)
    wrong = r["route_idx"] != ids
    out["n_nonfixed_env"] = int((~fixed).sum())
    out["item2pos_acc"] = float(1 - wrong.mean())
    out["item2pos_n_wrong"] = int(wrong.sum())
    out["item2pos_errors_equal_nonfixed"] = bool(np.array_equal(wrong, ~fixed))
    out["item2pos_errors_subset_nonfixed"] = bool(not np.any(wrong & fixed))
    if wrong.any():
        dist = ring_distance(grid, r["flat"][wrong], flat[wrong])
        out["item2pos_err_dist_median"] = float(np.median(dist))
        out["item2pos_err_dist_min"] = int(dist.min())
        out["item2pos_err_in_env"] = float(np.mean(r["route_idx"][wrong] >= 0))
    else:
        out["item2pos_err_dist_median"] = out["item2pos_err_dist_min"] = out["item2pos_err_in_env"] = None
    out["roundtrip_bit_error"] = float(np.mean(r["s"] != items))
    arrays["item2pos_decoded_flat"] = r["flat"]

    # item -> walk -> item
    comp = []
    for v in prm.walk_velocities:
        target = route + np.asarray(v)
        inside = box.contains(target)
        if not inside.any():
            comp.append({"v": v, "n_pairs": 0, "acc": None, "acc_fixed_start": None, "n_fixed_start": 0,
                         "nearest_acc": None})
            continue
        s = mem.walk_from_recall(r["g"][:, inside], v)
        target_idx = mem.route_index(grid.flatten(target[inside]))
        ok = _all_cols(s == items[:, target_idx])
        fs = fixed[inside]
        comp.append({"v": v, "n_pairs": int(inside.sum()), "acc": float(ok.mean()),
                     "acc_fixed_start": float(ok[fs].mean()) if fs.any() else None,
                     "n_fixed_start": int(fs.sum()),
                     "nearest_acc": float(np.mean(mem.nearest_item(s) == target_idx))})
    out["walk_from_cue"] = comp

    # noisy cues, with and without the scaffold
    if box.size in prm.flip_env_sizes:
        s_clean = r["s"]
        s_clean_ctrl = mem.recall_without_scaffold(items)
        rows = []
        for f in prm.flip_fracs:
            acc = {k: 0.0 for k in ("full_same_as_clean", "full_item_exact", "full_nearest_acc", "full_pos_acc",
                                    "ctrl_same_as_clean", "ctrl_item_exact", "ctrl_nearest_acc",
                                    "cue_bit_flips")}
            err_dist, err_in_env, err_modules = [], [], []
            for _ in range(prm.flip_draws):
                cue = items * np.sign(_uniform(rng, items.shape) - f)
                rf = mem.recall(cue, cfg.n_iter)
                sc_ = mem.recall_without_scaffold(cue)
                wrong = rf["route_idx"] != ids
                err_dist.append(ring_distance(grid, rf["flat"][wrong], flat[wrong]))
                err_in_env.append(rf["route_idx"][wrong] >= 0)
                err_modules.append(np.sum(grid.phases(grid.unflatten(rf["flat"][wrong]))
                                          != grid.phases(grid.unflatten(flat[wrong])), axis=0))
                acc["cue_bit_flips"] += np.mean(cue != items)
                acc["full_same_as_clean"] += np.mean(_all_cols(rf["s"] == s_clean))
                acc["full_item_exact"] += np.mean(_all_cols(rf["s"] == items))
                acc["full_nearest_acc"] += np.mean(mem.nearest_item(rf["s"]) == ids)
                acc["full_pos_acc"] += np.mean(rf["route_idx"] == ids)
                acc["ctrl_same_as_clean"] += np.mean(_all_cols(sc_ == s_clean_ctrl))
                acc["ctrl_item_exact"] += np.mean(_all_cols(sc_ == items))
                acc["ctrl_nearest_acc"] += np.mean(mem.nearest_item(sc_) == ids)
            err_dist, err_in_env = np.concatenate(err_dist), np.concatenate(err_in_env)
            err_modules = np.concatenate(err_modules)
            errs = {"full_n_pos_errors": int(len(err_dist)),
                    "full_err_dist_median": float(np.median(err_dist)) if len(err_dist) else None,
                    "full_err_near_frac": float(np.mean(err_dist <= prm.near_distance)) if len(err_dist) else None,
                    "full_err_in_env": float(np.mean(err_in_env)) if len(err_dist) else None,
                    "full_err_one_module_frac": float(np.mean(err_modules == 1)) if len(err_dist) else None,
                    "full_err_modules_mean": float(np.mean(err_modules)) if len(err_dist) else None}
            rows.append({"flip": f, **{k: float(v / prm.flip_draws) for k, v in acc.items()}, **errs})
        out["noisy_cue"] = rows
    return out, arrays


def _run_ns_control(sc: Scaffold, box: Box, sbook: np.ndarray, cfg: HPCConfig, prm: T0Params) -> dict:
    """Only Ns changes: the same items truncated to their first ns_control bits."""
    grid = sc.grid
    route = box_route(box)
    flat = grid.flatten(route)
    ids = np.arange(len(route))
    out = {"size": box.size, "n_positions": len(route)}
    for tag, ns in (("full", cfg.n_sensory), ("control", prm.ns_control)):
        items = sbook[:ns, flat]
        mem = EpisodeMemory.encode_walk(sc, route[0], velocities(route), items)
        s_hat = mem.predict_items(mem.g_route)
        r = mem.recall(items, cfg.n_iter)
        out[tag] = {"n_sensory": ns,
                    "pos2item_bit_error": float(np.mean(s_hat != items)),
                    "pos2item_exact": float(np.mean(_all_cols(s_hat == items))),
                    "item2pos_acc": float(np.mean(r["route_idx"] == ids)),
                    "cue_to_place_max_abs_err": float(np.max(np.abs(r["p_in"] - mem.p_route)))}
    return out


def run_t0(cfg: HPCConfig, prm: T0Params, rng: Rng) -> tuple[dict, dict]:
    """One seed. Returns (summary of scalars, per-position arrays keyed by '<size>/<name>').

    Random draws, in order: W_pg and its mask, one item per grid position, then
    per environment a random walk and the noisy cues.
    """
    grid = GridCode(cfg.periods, cfg.dim)
    sc = Scaffold.from_config(cfg, rng)
    sc.train_hebbian(grid.all_positions())
    fixed_all = scaffold_fixed_points(sc)
    sbook = random_patterns(cfg.n_sensory, grid.n_pos, rng)

    summary: dict = {"n_pos": grid.n_pos, "n_grid": grid.n_grid,
                     "n_nonfixed_all": int((~fixed_all).sum()),
                     "laps_return_to_start": _laps_return_to_start(grid), "envs": []}
    arrays: dict = {"nonfixed_flat": np.flatnonzero(~fixed_all)}
    for size in prm.env_sizes:
        env, arr = _run_env(sc, Box(cfg.dim, size, prm.env_lower), sbook, fixed_all, cfg, prm, rng)
        summary["envs"].append(env)
        arrays.update({f"{size}/{k}": v for k, v in arr.items()})
    if prm.ns_control is not None:
        summary["ns_control"] = _run_ns_control(sc, Box(cfg.dim, prm.ns_control_env_size, prm.env_lower),
                                                sbook, cfg, prm)
    return summary, arrays


# --- criteria ------------------------------------------------------------------------

def _row(cid: str, desc: str, passed: bool | None, detail: str) -> dict:
    return {"id": cid, "desc": desc, "passed": passed, "detail": detail}


def _in_band(x: float, band) -> bool:
    return band[0] <= x <= band[1]


def evaluate(summary: dict, cfg: HPCConfig, crit: T0Criteria) -> list[dict]:
    """Check one seed's summary against the A criteria and the B bands."""
    envs = summary["envs"]
    Np, Ns = cfg.n_place, cfg.n_sensory
    rows = []

    bad = [e["size"] for e in envs if e["pi_max_abs_err"] != 0 or e["pi_walk_max_abs_err"] != 0
           or not e["walk_matches_route"]]
    rows.append(_row("A1", "path integration equals the encoding (route, random walk, laps)",
                     not bad and summary["laps_return_to_start"],
                     f"laps ok: {summary['laps_return_to_start']}; failing sizes: {bad}"))

    below = [e for e in envs if e["n_positions"] <= Np]
    bad = [(e["size"], e["rank"], e["pos2item_bit_error"]) for e in below
           if e["rank"] != e["n_positions"] or e["pos2item_bit_error"] != 0]
    rows.append(_row("A2", "position -> item exact and full-rank place matrix for Npatts <= Np",
                     not bad if below else None, f"sizes checked: {[e['size'] for e in below]}; failing (size, rank, err): {bad}"))

    checked = [e for e in envs if e["n_positions"] <= Ns]
    key = "item2pos_errors_equal_nonfixed" if cfg.n_iter == 1 else "item2pos_errors_subset_nonfixed"
    bad = [(e["size"], e["item2pos_n_wrong"], e["n_nonfixed_env"]) for e in checked if not e[key]]
    rows.append(_row("A3", f"item -> position errors {'==' if cfg.n_iter == 1 else 'within'} non-fixed points (Npatts <= Ns)",
                     not bad if checked else None, f"failing (size, n_wrong, n_nonfixed): {bad}"))

    bad = [(e["size"], c["v"], c["acc_fixed_start"]) for e in below for c in e["walk_from_cue"]
           if c["acc_fixed_start"] is not None and c["acc_fixed_start"] != 1.0]
    rows.append(_row("A4", "item -> walk -> item exact from fixed starts (Npatts <= Np)",
                     not bad if below else None, f"failing (size, v, acc): {bad}"))

    by_size = {e["size"]: e for e in envs}
    for size, band in sorted(crit.bit_error_bands.items()):
        x = by_size[size]["pos2item_bit_error"] if size in by_size else None
        rows.append(_row("B1", f"position -> item bit error at size {size} in {list(band)}",
                         None if x is None else _in_band(x, band), f"value: {x}"))
    if crit.nonfixed_max is not None:
        x = summary["n_nonfixed_all"]
        rows.append(_row("B2", f"non-fixed points over the grid range <= {crit.nonfixed_max}",
                         x <= crit.nonfixed_max, f"value: {x}"))
    for size, bands in sorted(crit.same_as_clean_bands.items()):
        noisy = {round(r["flip"], 6): r for r in by_size.get(size, {}).get("noisy_cue", [])}
        for f, band in sorted(bands.items()):
            x = noisy[round(f, 6)]["full_same_as_clean"] if round(f, 6) in noisy else None
            rows.append(_row("B3", f"noisy cue (flip {f}) same as clean recall at size {size} in {list(band)}",
                             None if x is None else _in_band(x, band), f"value: {x}"))
    return rows
