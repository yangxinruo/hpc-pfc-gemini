"""Aliasing check without training: one item bound at two positions; where does cue recall land?

Setting as T0 (hpcpfc_lab.hpc.t0_check): a fixed scaffold, one environment walked
once, one random +-1 item per position, except that selected disjoint pairs of
positions (A, B) share the same item (exact duplicates). A is the position
visited first. With the pseudo-inverse binding, the cue of a shared item gives
    p_in = ReLU(W_ps s) = (p_A + p_B) / 2        (exactly)
and the scaffold then takes the argmax within every grid module separately. The
recalled state can therefore be A, B, or a chimera that takes some module phases
from A and the others from B, which by the CRT is a third position. Pairs are
sampled by d, the number of modules in which A and B differ (d = 1 cannot give a
chimera), and their distance is recorded.

Outcome classes (OUTCOMES): A, B, chimera (every module phase from A or B, but
neither position), other (some module phase from neither).

Construction checks (a failure is a bug):
    C1 p_in = (p_A + p_B) / 2 for every aliased pair
    C2 no chimera when d = 1
    C3 without aliasing, cue recall errors are exactly the scaffold's non-fixed points (as T0 A3)
    C4 position -> item stays exact with aliasing (L <= Np)
Everything else is recorded, not judged (docs/PLAN.md: record, do not presuppose).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hpcpfc_lab.hpc.config import HPCConfig, config_from_dict
from hpcpfc_lab.hpc.episode import EpisodeMemory, ring_distance, scaffold_fixed_points
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.routes import Box, box_route, velocities
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns

OUTCOMES = ("A", "B", "chimera", "other")


@dataclass(frozen=True)
class AliasingParams:
    """One aliasing run.

    env_size:        track length (1D) or room side (2D)
    env_lower:       lower corner of the environment
    d_values:        numbers of differing modules to sample pairs for
    max_pairs_per_d: pairs sampled per d, uniformly over all pairs with that d (all if fewer)
    distance_edges:  bin edges of the A-B ring / torus L1 distance, for the summary only
    n_iter_values:   scaffold iterations to compare; the first one is the reference
    norm_groups:     equal-count groups of |(|p_A| - |p_B|)| for the summary by norm difference
    """

    env_size: int
    env_lower: tuple[int, ...] = (0,)
    d_values: tuple[int, ...] = (1, 2, 3)
    max_pairs_per_d: int = 2000
    distance_edges: tuple[int, ...] = (1, 2, 10, 50, 200)
    n_iter_values: tuple[int, ...] = (1, 3)
    norm_groups: int = 5

    def __post_init__(self):
        for name in ("env_lower", "d_values", "distance_edges", "n_iter_values"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if min(self.n_iter_values) < 1:
            raise ValueError("n_iter_values must be >= 1")


def load_aliasing_config(path: str | Path) -> tuple[HPCConfig, AliasingParams, list[int], dict]:
    """Read {"hpc": ..., "aliasing": ..., "seeds": [...]}; returns (hpc config, params, seeds, raw)."""
    raw = json.loads(Path(path).read_text())
    unknown = {k for k in raw if not k.startswith("_")} - {"hpc", "aliasing", "seeds"}
    if unknown:
        raise ValueError(f"unknown top-level keys in {path}: {sorted(unknown)}")
    cfg = config_from_dict(raw["hpc"], source=f"{path}: hpc")
    if cfg.n_sensory is None:
        raise ValueError("aliasing needs hpc.n_sensory")
    prm = AliasingParams(**{k: v for k, v in raw["aliasing"].items() if not k.startswith("_")})
    return cfg, prm, list(raw.get("seeds", [0])), raw


# --- pairs ---------------------------------------------------------------------------

def differing_modules(grid: GridCode, flat_a, flat_b) -> np.ndarray:
    """Number of modules whose phase differs between positions a and b."""
    pa = grid.phases(grid.unflatten(flat_a))
    pb = grid.phases(grid.unflatten(flat_b))
    return np.sum(pa != pb, axis=0)


def sample_pairs(grid: GridCode, route_flat: np.ndarray, d: int, max_pairs: int, rng: Rng) -> np.ndarray:
    """Pairs (i, j) of route indices, i < j (i visited first), whose positions differ in d modules.

    Uniform over all such pairs, without replacement; all of them if there are at most max_pairs.
    Returns (n_pairs, 2).
    """
    n = len(route_flat)
    i, j = np.triu_indices(n, k=1)
    keep = differing_modules(grid, route_flat[i], route_flat[j]) == d
    pairs = np.stack([i[keep], j[keep]], axis=1)
    if len(pairs) > max_pairs:
        pairs = pairs[np.sort(rng.choice(len(pairs), size=max_pairs, replace=False))]
    return pairs


def pack_disjoint(pairs: np.ndarray) -> list[np.ndarray]:
    """Split pairs into batches in which no position appears twice (greedy, in order).

    Within a batch every shared item is bound at exactly two positions, so with the
    pseudo-inverse each pair behaves as if it were the only aliased pair.
    """
    remaining = list(range(len(pairs)))
    batches = []
    while remaining:
        used, batch, rest = set(), [], []
        for k in remaining:
            a, b = pairs[k]
            if a in used or b in used:
                rest.append(k)
            else:
                used.update((a, b))
                batch.append(k)
        batches.append(np.array(batch))
        remaining = rest
    return batches


def classify(grid: GridCode, decoded_flat, flat_a, flat_b) -> np.ndarray:
    """Outcome index into OUTCOMES for each recall."""
    decoded_flat, flat_a, flat_b = (np.asarray(x).reshape(-1) for x in (decoded_flat, flat_a, flat_b))
    pd = grid.phases(grid.unflatten(decoded_flat))
    from_ab = (pd == grid.phases(grid.unflatten(flat_a))) | (pd == grid.phases(grid.unflatten(flat_b)))
    out = np.where(np.all(from_ab, axis=0), 2, 3)
    out[decoded_flat == flat_b] = 1
    out[decoded_flat == flat_a] = 0
    return out


# --- one seed ----------------------------------------------------------------------------

def run_aliasing(cfg: HPCConfig, prm: AliasingParams, rng: Rng) -> tuple[dict, dict]:
    """One seed. Returns (summary, per-pair arrays keyed by 'd<d>/<name>').

    Random draws, in order: W_pg and its mask, one item per grid position (as T0,
    so scaffold and items equal T0's for the same seed), then the pair samples.
    """
    grid = GridCode(cfg.periods, cfg.dim)
    sc = Scaffold.from_config(cfg, rng)
    sc.train_hebbian(grid.all_positions())
    sbook = random_patterns(cfg.n_sensory, grid.n_pos, rng)
    box = Box(cfg.dim, prm.env_size, prm.env_lower)
    route = box_route(box)
    flat = grid.flatten(route)
    base = sbook[:, flat]
    vel = velocities(route)
    fixed = scaffold_fixed_points(sc, flat)
    n = len(route)
    ids = np.arange(n)
    summary: dict = {"n_positions": n, "n_over_Np": n / sc.n_place, "n_nonfixed_env": int((~fixed).sum())}

    # C3: control without aliasing
    mem0 = EpisodeMemory.encode_walk(sc, route[0], vel, base)
    r0 = mem0.recall(base, prm.n_iter_values[0])
    summary["control_errors_equal_nonfixed"] = bool(np.array_equal(r0["route_idx"] != ids, ~fixed))
    summary["control_item2pos_acc"] = float(np.mean(r0["route_idx"] == ids))

    arrays: dict = {}
    summary["by_d"] = []
    p_in_err, p2i_wrong = 0.0, 0
    for d in prm.d_values:
        pairs = sample_pairs(grid, flat, d, prm.max_pairs_per_d, rng)
        rec = {k: np.zeros(len(pairs), dtype=np.int64) for k in
               ["decoded_flat"] + [f"outcome_iter{t}" for t in prm.n_iter_values]}
        item_ok = np.zeros(len(pairs), dtype=bool)
        norm_a = np.zeros(len(pairs))
        norm_b = np.zeros(len(pairs))
        for batch in pack_disjoint(pairs):
            ia, ib = pairs[batch, 0], pairs[batch, 1]
            items = base.copy()
            items[:, ib] = items[:, ia]
            mem = EpisodeMemory.encode_walk(sc, route[0], vel, items)
            p2i_wrong += int(np.sum(mem.predict_items(mem.g_route) != items))
            cue = items[:, ia]
            for t in prm.n_iter_values:
                r = mem.recall(cue, t)
                rec[f"outcome_iter{t}"][batch] = classify(grid, r["flat"], flat[ia], flat[ib])
                if t == prm.n_iter_values[0]:
                    p_in_err = max(p_in_err, float(np.max(np.abs(
                        r["p_in"] - (mem.p_route[:, ia] + mem.p_route[:, ib]) / 2))))
                    rec["decoded_flat"][batch] = r["flat"]
                    item_ok[batch] = np.all(r["s"] == cue, axis=0)
            norm_a[batch] = np.linalg.norm(mem.p_route[:, ia], axis=0)
            norm_b[batch] = np.linalg.norm(mem.p_route[:, ib], axis=0)

        ref = rec[f"outcome_iter{prm.n_iter_values[0]}"]
        dist = ring_distance(grid, flat[pairs[:, 0]], flat[pairs[:, 1]]) if len(pairs) else np.zeros(0, int)
        dec = rec["decoded_flat"]
        chim = ref == 2
        dec_route = mem0.route_index(dec)
        dist_chim = (np.minimum(ring_distance(grid, dec[chim], flat[pairs[chim, 0]]),
                                ring_distance(grid, dec[chim], flat[pairs[chim, 1]]))
                     if chim.any() else np.zeros(0, int))
        ab = ref <= 1
        larger_a = norm_a > norm_b
        row = {"d": d, "n_pairs": int(len(pairs)),
               "independent_chimera_ref": 1 - 2.0 ** (1 - d),
               **{f"frac_{o}": float(np.mean(ref == k)) if len(pairs) else None for k, o in enumerate(OUTCOMES)},
               "frac_item_correct": float(np.mean(item_ok)) if len(pairs) else None,
               "first_visited_wins": float(np.mean(ref[ab] == 0)) if ab.any() else None,
               "larger_norm_wins": float(np.mean((ref[ab] == 0) == larger_a[ab])) if ab.any() else None,
               "chimera_in_env": float(np.mean(dec_route[chim] >= 0)) if chim.any() else None,
               "chimera_dist_median": float(np.median(dist_chim)) if chim.any() else None,
               "chimera_dist_min": int(dist_chim.min()) if chim.any() else None}
        for t in prm.n_iter_values[1:]:
            row[f"same_outcome_iter{t}"] = float(np.mean(rec[f"outcome_iter{t}"] == ref)) if len(pairs) else None
        bins = []
        edges = prm.distance_edges
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (dist >= lo) & (dist < hi)
            bins.append({"lo": lo, "hi": hi, "n_pairs": int(m.sum()),
                         **{f"frac_{o}": float(np.mean(ref[m] == k)) if m.any() else None
                            for k, o in enumerate(OUTCOMES)}})
        row["by_distance"] = bins
        # Equal-count groups of the place-state norm difference, smallest first.
        groups = []
        if len(pairs) >= prm.norm_groups:
            absdiff = np.abs(norm_a - norm_b)
            for g in np.array_split(np.argsort(absdiff, kind="stable"), prm.norm_groups):
                groups.append({"norm_diff_lo": float(absdiff[g].min()), "norm_diff_hi": float(absdiff[g].max()),
                               "n_pairs": int(len(g)),
                               **{f"frac_{o}": float(np.mean(ref[g] == k)) for k, o in enumerate(OUTCOMES)}})
        row["by_norm_diff"] = groups
        summary["by_d"].append(row)
        arrays.update({f"d{d}/pairs": pairs, f"d{d}/distance": dist, f"d{d}/item_correct": item_ok,
                       f"d{d}/norm_a": norm_a, f"d{d}/norm_b": norm_b,
                       **{f"d{d}/{k}": v for k, v in rec.items()}})
    summary["p_in_max_abs_err"] = p_in_err
    summary["pos2item_wrong_bits"] = p2i_wrong
    return summary, arrays


def evaluate(summary: dict, cfg: HPCConfig) -> list[dict]:
    """Construction checks C1-C4 for one seed."""
    rows = []
    rows.append({"id": "C1", "desc": "p_in = (p_A + p_B) / 2 for every aliased pair",
                 "passed": summary["p_in_max_abs_err"] < 1e-8, "detail": f"max |dev| {summary['p_in_max_abs_err']:.2e}"})
    d1 = [r for r in summary["by_d"] if r["d"] == 1 and r["n_pairs"]]
    rows.append({"id": "C2", "desc": "no chimera when d = 1",
                 "passed": all(r["frac_chimera"] == 0 for r in d1) if d1 else None,
                 "detail": f"d = 1 pairs: {sum(r['n_pairs'] for r in d1)}"})
    rows.append({"id": "C3", "desc": "without aliasing, recall errors == non-fixed points",
                 "passed": summary["control_errors_equal_nonfixed"],
                 "detail": f"non-fixed in env: {summary['n_nonfixed_env']}"})
    rows.append({"id": "C4", "desc": "position -> item exact with aliasing (L <= Np)",
                 "passed": summary["pos2item_wrong_bits"] == 0 if summary["n_positions"] <= cfg.n_place else None,
                 "detail": f"wrong bits: {summary['pos2item_wrong_bits']}"})
    return rows
