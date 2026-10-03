"""CA1 comparison layer check without training (docs/PLAN.md, "CA1 比较层", sanity check).

Setting: T0's scaffold and items (same seed -> same W_pg, W_gp, and the same random +-1 item at
every grid position: the observation there). An environment (track / room) is walked once with
exact path integration and its items are bound (EpisodeMemory); positions outside it are never
bound. CA1: s_hat = W_sp ReLU(W_pg g - theta), e = x - s_hat (hpcpfc_lab.ca1).

Three checks, each changing one thing:
    1 familiar vs new   encode mode, x = the observation, exact path integration.
                        familiar = the environment's positions, new = every other grid position.
                        Swept over the environment size L.
    2 drift             encode mode, x = the observation at the true position, s_hat from the
                        estimate path-integrated under velocity noise q (pi_noise "velocity");
                        random walks inside the environment. Fraction of e != 0 over time.
    3 retrieval         retrieve mode, x = the goal item with a fraction f of its bits flipped.
                        Imagined walk from a known start (exact g) along a shortest path to the
                        goal (2D: x first, then y), then n_overshoot more steps the same way.

Recorded (hpcpfc_lab.ca1.error_stats): e_mse = ||e||^2 / Ns; bit_err (sign(s_hat) vs x);
shat_sq = ||s_hat||^2 / Ns; and the no-comparison control shat_off = ||s_hat - sign(s_hat)||^2 / Ns,
a readout of s_hat alone. "e != 0" means e_mse > e_zero_tol; "s_hat clean" means shat_off <= e_zero_tol.

Construction checks (a failure is a bug):
    K1 L <= Np: e = 0 at every familiar position (with the path-integrated g of the encoding walk)
       and e != 0 at every new position
    K2 drift at q = 0: e = 0 at every step of every walk
    K3 drift: e != 0 iff the decoded position != the true position (every trial, every step)
    K4 drift: when the estimate is a wrong position inside the environment, s_hat is exactly the
       item stored there (so s_hat alone cannot show the error)
    K5 retrieval at f = 0: e = 0 iff the imagined position is the goal
    K6 retrieval at f > 0: e_mse at the goal == 4 * (number of flipped bits) / Ns
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from hpcpfc_lab.ca1 import CA1, error_stats
from hpcpfc_lab.hpc.config import HPCConfig, config_from_dict
from hpcpfc_lab.hpc.episode import EpisodeMemory
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.path_integration import integrate
from hpcpfc_lab.hpc.pi_noise import NoiseModel, decode_phases, encode_phases, noisy_integrate
from hpcpfc_lab.hpc.pi_noise_check import random_walks, walk_truth
from hpcpfc_lab.hpc.routes import Box, box_route, velocities
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns

SEED_HIGH = 2**63 - 1
METRICS = ("e_mse", "bit_err", "shat_sq", "shat_off")


@dataclass(frozen=True)
class CA1CheckParams:
    """One CA1 check run.

    env_size:         track length (1D) or room side (2D) of the main environment (checks 2, 3)
    env_lower:        lower corner of every environment
    sweep_env_sizes:  environment sizes of check 1 (must include env_size)
    n_trials:         check 2: random walks per noise level (shared by all levels)
    n_steps:          check 2: steps per walk
    drift_q:          check 2: velocity-noise levels q (q = 0 is always added for K2)
    checkpoints:      check 2: steps reported in the summary
    n_goal_trials:    check 3: (start, goal) pairs, uniform over the environment with start != goal
    n_overshoot:      check 3: imagined steps past the goal
    flip_fracs:       check 3: probability f that a bit of the goal item is flipped in x
    e_zero_tol:       e_mse (and shat_off) at or below this counts as zero
    """

    env_size: int
    env_lower: tuple[int, ...] = (0,)
    sweep_env_sizes: tuple[int, ...] = ()
    n_trials: int = 500
    n_steps: int = 400
    drift_q: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
    checkpoints: tuple[int, ...] = (1, 10, 50, 100, 200, 400)
    n_goal_trials: int = 500
    n_overshoot: int = 10
    flip_fracs: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.45)
    e_zero_tol: float = 1e-10

    def __post_init__(self):
        object.__setattr__(self, "env_lower", tuple(self.env_lower))
        sweep = tuple(int(s) for s in self.sweep_env_sizes) or (self.env_size,)
        if self.env_size not in sweep:
            raise ValueError(f"sweep_env_sizes {sweep} must include env_size {self.env_size}")
        object.__setattr__(self, "sweep_env_sizes", sweep)
        q = tuple(float(x) for x in self.drift_q)
        for x in q:
            NoiseModel("velocity", x)                  # validates the level
        object.__setattr__(self, "drift_q", q)
        object.__setattr__(self, "checkpoints", tuple(int(t) for t in self.checkpoints))
        if any(t < 0 or t > self.n_steps for t in self.checkpoints):
            raise ValueError(f"checkpoints must lie in [0, n_steps = {self.n_steps}]")
        f = tuple(float(x) for x in self.flip_fracs)
        if any(x < 0 or x > 1 for x in f):
            raise ValueError(f"flip_fracs must lie in [0, 1], got {f}")
        object.__setattr__(self, "flip_fracs", f)

    @property
    def drift_levels(self) -> tuple[float, ...]:
        """q = 0 (for K2) followed by the configured levels."""
        return (0.0,) + tuple(q for q in self.drift_q if q != 0.0)


def load_ca1_config(path: str | Path) -> tuple[HPCConfig, CA1CheckParams, list[int], dict]:
    """Read {"hpc": ..., "ca1": ..., "seeds": [...]}; returns (hpc config, params, seeds, raw)."""
    raw = json.loads(Path(path).read_text())
    unknown = {k for k in raw if not k.startswith("_")} - {"hpc", "ca1", "seeds"}
    if unknown:
        raise ValueError(f"unknown top-level keys in {path}: {sorted(unknown)}")
    cfg = config_from_dict(raw["hpc"], source=f"{path}: hpc")
    if cfg.n_sensory is None:
        raise ValueError(f"{path}: hpc.n_sensory is required")
    prm = CA1CheckParams(**{k: v for k, v in raw["ca1"].items() if not k.startswith("_")})
    return cfg, prm, list(raw.get("seeds", [0])), raw


# --- helpers -------------------------------------------------------------------------------

def auc(neg: np.ndarray, pos: np.ndarray) -> float:
    """P(a random pos value > a random neg value), ties counting 1/2 (Mann-Whitney U / (n0 n1))."""
    neg, pos = np.ravel(neg), np.ravel(pos)
    r = rankdata(np.concatenate([neg, pos]))
    n0, n1 = len(neg), len(pos)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def distance_to_box(grid: GridCode, box: Box, flat) -> np.ndarray:
    """L1 distance on the ring / torus from each flat position to the nearest position of the box."""
    c = grid.unflatten(flat).reshape(-1, grid.dim)
    lo = np.asarray(box.lower, dtype=np.int64)
    hi = lo + box.size - 1
    side = grid.side
    inside = (c - lo) % side <= box.size - 1
    d = np.minimum((lo - c) % side, (c - hi) % side)
    return np.where(inside, 0, d).sum(axis=1)


def encode_env(sc: Scaffold, sbook: np.ndarray, box: Box) -> tuple[EpisodeMemory, np.ndarray]:
    """Walk the box once (track / snake) with exact path integration and bind its items.
    Returns (memory, boolean in-environment mask over all flat positions)."""
    grid = sc.grid
    route = box_route(box)
    flat = grid.flatten(route)
    mem = EpisodeMemory.encode_walk(sc, route[0], velocities(route), sbook[:, flat])
    in_env = np.zeros(grid.n_pos, dtype=bool)
    in_env[flat] = True
    return mem, in_env


def _quantiles(x: np.ndarray) -> dict | None:
    if x.size == 0:
        return None
    q = np.quantile(x, [0.0, 0.05, 0.5, 0.95, 1.0])
    return dict(zip(("min", "q05", "median", "q95", "max"), (float(v) for v in q)))


def _all_stats(ca1: CA1, sbook: np.ndarray, chunk: int = 600) -> dict[str, np.ndarray]:
    """error_stats at every grid position (x = the observation there), computed in chunks."""
    grid = ca1.scaffold.grid
    out = {k: np.empty(grid.n_pos) for k in METRICS}
    for start in range(0, grid.n_pos, chunk):
        idx = np.arange(start, min(start + chunk, grid.n_pos))
        st = error_stats(ca1.predict(grid.encode(grid.unflatten(idx))), sbook[:, idx])
        for k in METRICS:
            out[k][idx] = st[k]
    return out


# --- check 1: familiar vs new ---------------------------------------------------------------

def familiar_vs_new(sc: Scaffold, sbook: np.ndarray, cfg: HPCConfig, prm: CA1CheckParams) -> tuple[list, dict, dict]:
    """Check 1 over prm.sweep_env_sizes. Returns (rows, arrays, K1 result)."""
    grid = sc.grid
    tol = prm.e_zero_tol
    rows, arrays = [], {}
    k1 = {"passed": True, "sizes": [], "fam_e_max": 0.0, "new_e_min": np.inf}
    for size in prm.sweep_env_sizes:
        box = Box(cfg.dim, size, prm.env_lower)
        mem, fam = encode_env(sc, sbook, box)
        ca1 = CA1.from_memory(mem)
        st = _all_stats(ca1, sbook)
        new = ~fam
        n_env = int(fam.sum())
        row = {"size": size, "n_env": n_env, "env_over_Np": n_env / sc.n_place, "n_new": int(new.sum())}
        for k in METRICS:
            row[f"fam_{k}"] = _quantiles(st[k][fam])
            row[f"new_{k}"] = _quantiles(st[k][new])
        row["margin_e"] = float(st["e_mse"][new].min() - st["e_mse"][fam].max())
        row["auc_e"] = auc(st["e_mse"][fam], st["e_mse"][new])
        row["auc_shat_off"] = auc(st["shat_off"][fam], st["shat_off"][new])
        row["auc_shat_sq"] = auc(st["shat_sq"][fam], st["shat_sq"][new])
        if n_env <= sc.n_place:
            e_walk = error_stats(ca1.predict(mem.g_route), mem.items)["e_mse"]
            ok = bool(np.all(e_walk <= tol) and np.all(st["e_mse"][new] > tol))
            k1["passed"] &= ok
            k1["sizes"].append(size)
            k1["fam_e_max"] = max(k1["fam_e_max"], float(e_walk.max()))
            k1["new_e_min"] = min(k1["new_e_min"], float(st["e_mse"][new].min()))
        rows.append(row)
        arrays.update({f"fam/{size}/{k}": st[k].astype(np.float32) for k in METRICS})
        arrays[f"fam/{size}/in_env"] = fam
        arrays[f"fam/{size}/dist_to_env"] = distance_to_box(grid, box, np.arange(grid.n_pos))
    k1["new_e_min"] = float(k1["new_e_min"])
    return rows, arrays, k1


# --- check 2: drift under velocity noise ------------------------------------------------------

def drift(sc: Scaffold, sbook: np.ndarray, mem: EpisodeMemory, in_env: np.ndarray, box: Box,
          prm: CA1CheckParams, rng: Rng) -> tuple[list, dict, dict]:
    """Check 2. Random draws: the walks, then one noise seed per level (prm.drift_levels order).
    Returns (rows, arrays, construction-check results K2-K4)."""
    grid = sc.grid
    ca1 = CA1.from_memory(mem)
    tol = prm.e_zero_tol
    walks = random_walks(box, prm.n_steps, prm.n_trials, rng)
    truth = walk_truth(grid, walks)
    seeds = rng.integers(0, SEED_HIGH, size=len(prm.drift_levels))
    T1, n = prm.n_steps + 1, prm.n_trials
    rows, arrays = [], {"drift/walks": walks}
    chk = {"K2": True, "K3": True, "K4": True, "K4_max_dev": 0.0, "K4_n": 0}
    for q, seed in zip(prm.drift_levels, seeds):
        sim = noisy_integrate(sc, truth["phases"][0], truth["vel"], NoiseModel("velocity", q),
                              np.random.default_rng(seed))
        cur = {k: np.empty((T1, n), dtype=np.float32) for k in ("e_mse", "shat_sq", "shat_off")}
        correct = np.empty((T1, n), dtype=bool)
        est_in_env = np.empty((T1, n), dtype=bool)
        for t in range(T1):
            ph = sim["phases"][t].astype(np.int64)
            s_hat = ca1.predict(encode_phases(grid, ph))
            st = error_stats(s_hat, sbook[:, truth["flat"][t]])
            dec = decode_phases(grid, ph)
            for k in cur:
                cur[k][t] = st[k]
            correct[t] = dec == truth["flat"][t]
            est_in_env[t] = in_env[dec]
            nonzero = st["e_mse"] > tol
            if q == 0.0:
                chk["K2"] &= bool(not nonzero.any())
            chk["K3"] &= bool(np.array_equal(nonzero, ~correct[t]))
            wrong_in = ~correct[t] & est_in_env[t]
            if wrong_in.any():
                dev = float(np.max(np.abs(s_hat[:, wrong_in] - sbook[:, dec[wrong_in]])))
                chk["K4_max_dev"] = max(chk["K4_max_dev"], dev)
                chk["K4_n"] += int(wrong_in.sum())
        nonzero = cur["e_mse"] > tol
        wrong_in, wrong_out = nonzero & est_in_env, nonzero & ~est_in_env
        row = {"q": q, "at": [], "pooled": {
            "e_mse_wrong_in_env": _quantiles(cur["e_mse"][wrong_in]),
            "e_mse_wrong_out_env": _quantiles(cur["e_mse"][wrong_out]),
            "shat_off_wrong_in_env": _quantiles(cur["shat_off"][wrong_in]),
            "shat_off_wrong_out_env": _quantiles(cur["shat_off"][wrong_out]),
            "shat_sq_wrong_out_env": _quantiles(cur["shat_sq"][wrong_out])}}
        for t in prm.checkpoints:
            nz = nonzero[t]
            clean = cur["shat_off"][t] <= tol
            row["at"].append({"t": t, "frac_e_nonzero": float(nz.mean()),
                              "frac_wrong": float((~correct[t]).mean()),
                              "frac_nonzero_est_in_env": float((nz & est_in_env[t]).mean()),
                              "frac_nonzero_est_out_env": float((nz & ~est_in_env[t]).mean()),
                              "frac_nonzero_shat_clean": float((nz & clean).mean())})
        rows.append(row)
        key = f"drift/{q:g}"
        arrays.update({f"{key}/{k}": v for k, v in cur.items()})
        arrays[f"{key}/correct"] = correct
        arrays[f"{key}/est_in_env"] = est_in_env
    chk["K4"] = chk["K4_max_dev"] <= 1e-8
    return rows, arrays, chk


# --- check 3: retrieval ------------------------------------------------------------------------

def shortest_path_velocities(start, goal, dim: int, n_overshoot: int) -> np.ndarray:
    """Unit moves from start to goal (2D: along x first, then y), then n_overshoot more moves in
    the direction of the last one. Shape (k, dim)."""
    d = np.asarray(goal, dtype=np.int64).reshape(dim) - np.asarray(start, dtype=np.int64).reshape(dim)
    if not d.any():
        raise ValueError("start and goal coincide")
    moves = []
    for axis in range(dim):
        step = np.zeros(dim, dtype=np.int64)
        step[axis] = np.sign(d[axis])
        moves += [step] * int(abs(d[axis]))
    moves += [moves[-1]] * n_overshoot
    return np.stack(moves)


def retrieval(sc: Scaffold, sbook: np.ndarray, mem: EpisodeMemory, in_env: np.ndarray,
              prm: CA1CheckParams, rng: Rng) -> tuple[list, dict, dict]:
    """Check 3. Random draws: start indices, goal offsets, then one flip mask per f (Ns, n_goal_trials).
    Returns (rows, arrays, construction-check results K5-K6)."""
    grid = sc.grid
    ca1 = CA1.from_memory(mem)
    tol = prm.e_zero_tol
    ns = sbook.shape[0]
    n_env, n = mem.n_items, prm.n_goal_trials
    start_i = rng.integers(0, n_env, size=n)
    goal_i = (start_i + 1 + rng.integers(0, n_env - 1, size=n)) % n_env
    flips = [rng.random((ns, n)) < f for f in prm.flip_fracs]
    n_flipped = np.stack([m.sum(axis=0) for m in flips])                       # (n_f, n)
    starts, goals = mem.route[start_i], mem.route[goal_i]
    goal_flat = mem.route_flat[goal_i]

    trial, step, rel, at_goal, est_in, e_rows, off_rows = [], [], [], [], [], [], []
    for j in range(n):
        vel = shortest_path_velocities(starts[j], goals[j], grid.dim, prm.n_overshoot)
        g = integrate(grid, grid.encode(starts[j])[:, 0], vel)
        flat = grid.decode_index(g)
        s_hat = ca1.predict(g)
        k = g.shape[1]
        arrival = k - 1 - prm.n_overshoot
        trial.append(np.full(k, j))
        step.append(np.arange(k))
        rel.append(np.arange(k) - arrival)
        at_goal.append(flat == goal_flat[j])
        est_in.append(in_env[flat])
        s_goal = sbook[:, goal_flat[j]]
        x = np.stack([np.where(m[:, j], -s_goal, s_goal) for m in flips], axis=1)   # (Ns, n_f)
        e_rows.append(np.stack([error_stats(s_hat, x[:, [i]])["e_mse"] for i in range(len(flips))]))
        off_rows.append(error_stats(s_hat, s_hat)["shat_off"])
    cat = lambda xs: np.concatenate(xs, axis=-1)
    trial, step, rel, at_goal, est_in = map(cat, (trial, step, rel, at_goal, est_in))
    e = cat(e_rows)                                                              # (n_f, total)

    chk = {"K5": True, "K6": True, "K6_max_dev": 0.0}
    rows = []
    for i, f in enumerate(prm.flip_fracs):
        ei = e[i]
        if f == 0.0:
            chk["K5"] &= bool(np.array_equal(ei <= tol, at_goal))
        else:
            dev = float(np.max(np.abs(ei[at_goal] - 4 * n_flipped[i, trial[at_goal]] / ns)))
            chk["K6_max_dev"] = max(chk["K6_max_dev"], dev)
        other_in, other_out = ~at_goal & est_in, ~at_goal & ~est_in
        other = ~at_goal
        # per trial: the goal step has the strictly smallest e along the imagined path
        best = np.full(n, np.inf)
        np.minimum.at(best, trial[other], ei[other])
        goal_e = np.full(n, np.inf)
        goal_e[trial[at_goal]] = ei[at_goal]
        rows.append({"f": f,
                     "goal_e": _quantiles(ei[at_goal]),
                     "other_in_env_e": _quantiles(ei[other_in]),
                     "other_out_env_e": _quantiles(ei[other_out]),
                     "margin": float(ei[other].min() - ei[at_goal].max()),
                     "auc": auc(ei[at_goal], ei[other]),
                     "frac_goal_is_path_min": float(np.mean(goal_e < best))})
    chk["K6"] = chk["K6_max_dev"] <= 1e-9
    arrays = {"retr/trial": trial.astype(np.int32), "retr/step": step.astype(np.int32),
              "retr/rel": rel.astype(np.int32), "retr/at_goal": at_goal, "retr/est_in_env": est_in,
              "retr/e_mse": e.astype(np.float32), "retr/shat_off": cat(off_rows).astype(np.float32),
              "retr/flip_fracs": np.asarray(prm.flip_fracs), "retr/n_flipped": n_flipped}
    summary = {"n_trials": n, "path_len_median": float(np.median(np.bincount(trial))),
               "frac_steps_out_env": float(np.mean(~est_in)), "rows": rows}
    return summary, arrays, chk


# --- one seed ------------------------------------------------------------------------------------

def run_ca1_check(cfg: HPCConfig, prm: CA1CheckParams, rng: Rng) -> tuple[dict, dict]:
    """One seed. Returns (summary, arrays).

    Random draws, in order: W_pg and its mask, one item per grid position (as T0, so the scaffold
    and the items equal T0's for the same seed), then check 2 (walks, noise seeds), then check 3
    (start / goal pairs, flip masks). Check 1 draws nothing.
    """
    grid = GridCode(cfg.periods, cfg.dim)
    sc = Scaffold.from_config(cfg, rng)
    sc.train_hebbian(grid.all_positions())
    sbook = random_patterns(cfg.n_sensory, grid.n_pos, rng)

    fam_rows, arrays, k1 = familiar_vs_new(sc, sbook, cfg, prm)
    box = Box(cfg.dim, prm.env_size, prm.env_lower)
    mem, in_env = encode_env(sc, sbook, box)
    drift_rows, drift_arrays, k234 = drift(sc, sbook, mem, in_env, box, prm, rng)
    retr, retr_arrays, k56 = retrieval(sc, sbook, mem, in_env, prm, rng)
    arrays.update(drift_arrays)
    arrays.update(retr_arrays)

    main_fits = mem.n_items <= sc.n_place
    checks = {"K1": k1["passed"] if k1["sizes"] else None,
              "K2": k234["K2"], "K3": k234["K3"],
              "K4": (k234["K4"] if main_fits else None) if k234["K4_n"] else None,
              "K5": k56["K5"] if 0.0 in prm.flip_fracs else None,
              "K6": k56["K6"] if any(f > 0 for f in prm.flip_fracs) else None}
    detail = {"K1": k1, "K4_max_dev": k234["K4_max_dev"], "K4_n": k234["K4_n"], "K6_max_dev": k56["K6_max_dev"]}
    summary = {"n_env": mem.n_items, "env_over_Np": mem.n_items / sc.n_place, "in_env_chance": mem.n_items / grid.n_pos,
               "familiar_vs_new": fam_rows, "drift": drift_rows, "retrieval": retr,
               "checks": checks, "check_detail": detail}
    return summary, arrays


CHECK_DESC = {
    "K1": "L <= Np: e = 0 at every familiar position (path-integrated g), e != 0 at every new one",
    "K2": "drift at q = 0: e = 0 at every step of every walk",
    "K3": "drift: e != 0 iff decoded position != true position",
    "K4": "drift: estimate wrong but inside the environment -> s_hat == the item stored there",
    "K5": "retrieval, f = 0: e = 0 iff the imagined position is the goal",
    "K6": "retrieval, f > 0: e_mse at the goal == 4 * flipped bits / Ns",
}


def evaluate(summary: dict) -> list[dict]:
    """Construction checks K1-K6 for one seed (None: not applicable in this config)."""
    d = summary["check_detail"]
    details = {
        "K1": (f"sizes {d['K1']['sizes']}: familiar e max {d['K1']['fam_e_max']:.2e}, "
               f"new e min {d['K1']['new_e_min']:.3g}"),
        "K4": f"{d['K4_n']} wrong-in-environment estimates, max |s_hat - item| {d['K4_max_dev']:.2e}",
        "K6": f"max deviation {d['K6_max_dev']:.2e}",
    }
    return [{"id": cid, "desc": desc, "passed": summary["checks"][cid], "detail": details.get(cid, "")}
            for cid, desc in CHECK_DESC.items()]
