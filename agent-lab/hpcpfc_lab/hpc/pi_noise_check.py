"""Path-integration noise check without training: how the position estimate goes wrong
under each noise model, and whether the scaffold corrects it. No CA1, no binding.

Setting: T0's scaffold (same seed -> same W_pg and W_gp), an environment with L / Np ~ 0.5,
n_trials random walks of unit moves inside it (uniform start). Each trial is path-integrated
from its exact start state under one noise model (pi_noise.NOISE_KINDS) at one level; every
condition uses the same true walks.

Recorded per step t (means over trials; per-trial values at the checkpoints):
    correct        decoded position == true position
    wrong modules  number of modules whose phase differs from the true one
    in_env         decoded position inside the environment
    distance       ring / torus L1 distance between decoded and true position
    scaffold       one pass g -> CAN(W_gp ReLU(W_pg g - theta)) on the noisy state:
                   changed it / changed it to the true state
    ideal          reference decoder, not the model: the environment position with the
                   smallest summed circular phase distance; P(true position) with ties broken
                   at random (ideal_dist at the checkpoints uses the first of the tied positions)

Construction checks (a failure is a bug):
    N1 level 0 is exact path integration (velocity, module_slip, grid_gauss_argmax);
       grid_gauss_scaffold at level 0 is exact on every trial that never visits a non-fixed point
    N2 velocity: the phase error of every module == the accumulated extra moves, and the
       signed position error == the accumulated velocity error
    N3 module_slip: the phase error of every module == that module's accumulated slips
    N4 one scaffold pass changes a noisy state iff it is a non-fixed point (with the scaffold
       trained on the whole range, every other codeword is a fixed point)
    N5 velocity, module_slip: the same noise draws on other true walks give the same signed
       position errors (the noise commutes with the exact shift)
    N6 grid_gauss_argmax: the measured per-module error rate matches argmax_error_rate
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hpcpfc_lab.hpc.config import HPCConfig, config_from_dict
from hpcpfc_lab.hpc.episode import ring_distance, scaffold_fixed_points
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.pi_noise import (MOVE_KINDS, NOISE_KINDS, NoiseModel, argmax_error_rate, axis_phases,
                                     decode_phases, encode_phases, nearest_reference, noisy_integrate,
                                     phases_of_state)
from hpcpfc_lab.hpc.routes import Box, box_route, unit_moves
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold

SEED_HIGH = 2**63 - 1


@dataclass(frozen=True)
class PINoiseParams:
    """One noise-check run.

    env_size:      track length (1D) or room side (2D)
    env_lower:     lower corner of the environment
    n_steps:       steps per random walk
    n_trials:      random walks (trials), shared by all conditions
    noise:         {kind: levels}; q for velocity / module_slip, sigma for grid_gauss_*
    checkpoints:   steps at which per-trial values are kept and the summary is reported
    local_radius:  a wrong position within this L1 distance counts as a local error
    n6_n_se:       N6 tolerance in binomial standard errors (plus 1e-4)
    """

    env_size: int
    env_lower: tuple[int, ...] = (0,)
    n_steps: int = 400
    n_trials: int = 500
    noise: tuple = ()
    checkpoints: tuple[int, ...] = (1, 10, 50, 100, 200, 400)
    local_radius: int = 2
    n6_n_se: float = 4.0

    def __post_init__(self):
        noise = self.noise.items() if isinstance(self.noise, dict) else self.noise
        noise = tuple((str(k), tuple(float(x) for x in v)) for k, v in noise)
        for k, levels in noise:
            for x in levels:
                NoiseModel(k, x)                     # validates kind and level
        object.__setattr__(self, "noise", noise)
        object.__setattr__(self, "env_lower", tuple(self.env_lower))
        object.__setattr__(self, "checkpoints", tuple(int(t) for t in self.checkpoints))
        if any(t < 0 or t > self.n_steps for t in self.checkpoints):
            raise ValueError(f"checkpoints must lie in [0, n_steps = {self.n_steps}]")

    @property
    def conditions(self) -> list[NoiseModel]:
        return [NoiseModel(k, x) for k, levels in self.noise for x in levels]


def load_pi_noise_config(path: str | Path) -> tuple[HPCConfig, PINoiseParams, list[int], dict]:
    """Read {"hpc": ..., "pi_noise": ..., "seeds": [...]}; returns (hpc config, params, seeds, raw)."""
    raw = json.loads(Path(path).read_text())
    unknown = {k for k in raw if not k.startswith("_")} - {"hpc", "pi_noise", "seeds"}
    if unknown:
        raise ValueError(f"unknown top-level keys in {path}: {sorted(unknown)}")
    cfg = config_from_dict(raw["hpc"], source=f"{path}: hpc")
    prm = PINoiseParams(**{k: v for k, v in raw["pi_noise"].items() if not k.startswith("_")})
    return cfg, prm, list(raw.get("seeds", [0])), raw


# --- walks ---------------------------------------------------------------------------------

def random_walks(box: Box, n_steps: int, n_trials: int, rng: Rng) -> np.ndarray:
    """n_trials random walks of unit moves that stay inside the box, from uniform starts.

    Each step picks uniformly among the moves that keep the walker in the box (as
    routes.random_walk, vectorized over trials; a different random stream).
    Returns (n_trials, n_steps + 1) in 1D, (n_trials, n_steps + 1, 2) in 2D.
    """
    if box.size < 2:
        raise ValueError("a random walk needs a box of size >= 2")
    dim = box.dim
    moves = unit_moves(dim).reshape(-1, dim)
    lo = np.asarray(box.lower, dtype=np.int64)
    hi = lo + box.size
    pos = lo + rng.integers(0, box.size, size=(n_trials, dim))
    out = [pos]
    rows = np.arange(n_trials)
    for _ in range(n_steps):
        cand = pos[:, None, :] + moves[None]
        ok = np.all((cand >= lo) & (cand < hi), axis=2)
        r = rng.random(n_trials) * ok.sum(axis=1)
        k = np.argmax(np.cumsum(ok, axis=1) > r[:, None], axis=1)
        pos = cand[rows, k]
        out.append(pos)
    walks = np.stack(out, axis=1)
    return walks[..., 0] if dim == 1 else walks


def walk_truth(grid: GridCode, walks: np.ndarray) -> dict[str, np.ndarray]:
    """True flat index (T+1, n), phases (T+1, M, dim, n) and velocities (T, dim, n) of the walks."""
    n, T1 = walks.shape[:2]
    pos = np.swapaxes(walks, 0, 1)                              # (T+1, n[, 2])
    flat = grid.flatten(pos.reshape(T1 * n, -1) if grid.dim == 2 else pos.reshape(-1)).reshape(T1, n)
    ph = axis_phases(grid, grid.unflatten(flat.reshape(-1)))    # (M, dim, (T+1) n)
    ph = ph.reshape(ph.shape[0], grid.dim, T1, n).transpose(2, 0, 1, 3)
    vel = np.diff(pos, axis=0).reshape(T1 - 1, n, grid.dim).transpose(0, 2, 1)
    return {"flat": flat, "phases": ph, "vel": vel}


def signed_error(grid: GridCode, flat_a, flat_b) -> np.ndarray:
    """Per-axis displacement a - b on the ring / torus, in [-side // 2, side - side // 2); shape (n, dim)."""
    a = grid.unflatten(flat_a).reshape(-1, grid.dim)
    b = grid.unflatten(flat_b).reshape(-1, grid.dim)
    h = grid.side // 2
    return (a - b + h) % grid.side - h


def _wrap(x: np.ndarray, side: int) -> np.ndarray:
    h = side // 2
    return (x + h) % side - h


# --- one condition -------------------------------------------------------------------------

def _mean_or_none(x: np.ndarray):
    return float(np.mean(x)) if x.size else None


def measure(sc: Scaffold, truth: dict, phases: np.ndarray, ctx: dict, prm: PINoiseParams) -> tuple[dict, dict, bool]:
    """Per-step metrics of one simulated condition. Returns (curves, checkpoint arrays, N4 holds)."""
    grid = sc.grid
    T1, n_mod, _, n = phases.shape
    curves = {k: np.full(T1, np.nan) for k in
              ("correct", "in_env", "in_env_given_wrong", "local_given_wrong", "dist_median_given_wrong",
               "scaffold_changed", "scaffold_to_true", "ideal_correct")}
    curves["wrong_modules"] = np.zeros((T1, n_mod + 1))
    cps = {t: i for i, t in enumerate(prm.checkpoints)}
    at = {k: np.zeros((len(cps), n), dtype=np.int32) for k in ("dist", "wrong_modules", "ideal_dist")}
    at["in_env"] = np.zeros((len(cps), n), dtype=bool)
    at["signed_error"] = np.zeros((len(cps), n, grid.dim), dtype=np.int32)
    n4 = True
    for t in range(T1):
        ph = phases[t].astype(np.int64)
        true_ph, true_flat = truth["phases"][t], truth["flat"][t]
        flat = decode_phases(grid, ph)
        correct = flat == true_flat
        wrong_mod = np.any(ph != true_ph, axis=1).sum(axis=0)
        dist = ring_distance(grid, flat, true_flat)
        in_env = ctx["in_env"][flat]
        ph1 = phases_of_state(grid, sc.grid_from_place(sc.place(encode_phases(grid, ph))))
        changed = np.any(ph1 != ph, axis=(0, 1))
        to_true = changed & np.all(ph1 == true_ph, axis=(0, 1))
        n4 &= bool(np.array_equal(changed, ~ctx["fixed"][flat]))
        best, _, p_ideal = nearest_reference(grid, ph, ctx["env_phases"], ctx["env_index"][true_flat])
        ideal_flat = ctx["env_flat"][best]
        wrong = ~correct
        curves["correct"][t] = correct.mean()
        curves["wrong_modules"][t] = np.bincount(wrong_mod, minlength=n_mod + 1) / n
        curves["in_env"][t] = in_env.mean()
        if wrong.any():
            curves["in_env_given_wrong"][t] = in_env[wrong].mean()
            curves["local_given_wrong"][t] = np.mean(dist[wrong] <= prm.local_radius)
            curves["dist_median_given_wrong"][t] = np.median(dist[wrong])
        curves["scaffold_changed"][t] = changed.mean()
        curves["scaffold_to_true"][t] = to_true.mean()
        curves["ideal_correct"][t] = p_ideal.mean()
        if t in cps:
            i = cps[t]
            at["dist"][i] = dist
            at["wrong_modules"][i] = wrong_mod
            at["in_env"][i] = in_env
            at["ideal_dist"][i] = ring_distance(grid, ideal_flat, true_flat)
            at["signed_error"][i] = signed_error(grid, flat, true_flat)
    return curves, at, n4


def _summary_row(model: NoiseModel, curves: dict, sim: dict, grid: GridCode, prm: PINoiseParams) -> dict:
    rate = sim["changed"].mean(axis=(0, 2))
    row = {"kind": model.kind, "level": model.level,
           "noise_rate_per_module": rate.tolist(),
           "argmax_rate_analytic": ([argmax_error_rate(s, model.level) for s in grid.module_sizes]
                                    if model.kind.startswith("grid_gauss") else None),
           "at": []}
    for t in prm.checkpoints:
        def val(k):
            x = curves[k][t]
            return None if np.isnan(x) else float(x)
        row["at"].append({"t": t, "frac_correct": val("correct"),
                          "frac_wrong_modules": curves["wrong_modules"][t].tolist(),
                          "frac_in_env": val("in_env"), "frac_in_env_given_wrong": val("in_env_given_wrong"),
                          "frac_local_given_wrong": val("local_given_wrong"),
                          "dist_median_given_wrong": val("dist_median_given_wrong"),
                          "scaffold_changed": val("scaffold_changed"), "scaffold_to_true": val("scaffold_to_true"),
                          "ideal_correct": val("ideal_correct")})
    return row


def _phase_error_matches(grid: GridCode, sim: dict, truth: dict) -> bool:
    """(noisy - true) phases == accumulated extra moves, mod the period, at every step."""
    P = np.asarray(grid.periods)[None, :, None, None]
    err = (sim["phases"].astype(np.int64) - truth["phases"]) % P
    acc = np.concatenate([np.zeros_like(sim["extra"][:1], dtype=np.int64),
                          np.cumsum(sim["extra"], axis=0, dtype=np.int64)]) % P
    return bool(np.array_equal(err, acc))


def _signed_errors(grid: GridCode, phases: np.ndarray, truth: dict) -> np.ndarray:
    """Signed position error at every step, (T+1, n, dim)."""
    return np.stack([signed_error(grid, decode_phases(grid, phases[t]), truth["flat"][t])
                     for t in range(phases.shape[0])])


# --- one seed ------------------------------------------------------------------------------

def run_pi_noise(cfg: HPCConfig, prm: PINoiseParams, rng: Rng) -> tuple[dict, dict]:
    """One seed. Returns (summary, arrays keyed '<kind>/<level>/<name>').

    Random draws, in order: W_pg and its mask (as T0, so the scaffold equals T0's for the same
    seed), the true walks, one noise seed per condition (config order), one noise seed per kind
    for N1, and a second set of walks for N5.
    """
    grid = GridCode(cfg.periods, cfg.dim)
    sc = Scaffold.from_config(cfg, rng)
    sc.train_hebbian(grid.all_positions())
    box = Box(cfg.dim, prm.env_size, prm.env_lower)
    env_flat = grid.flatten(box_route(box))
    in_env = np.zeros(grid.n_pos, dtype=bool)
    in_env[env_flat] = True
    fixed = scaffold_fixed_points(sc)
    env_index = np.full(grid.n_pos, -1, dtype=np.int64)
    env_index[env_flat] = np.arange(len(env_flat))
    ctx = {"fixed": fixed, "in_env": in_env, "env_flat": env_flat, "env_index": env_index,
           "env_phases": axis_phases(grid, grid.unflatten(env_flat))}
    walks = random_walks(box, prm.n_steps, prm.n_trials, rng)
    truth = walk_truth(grid, walks)
    conditions = prm.conditions
    kinds = [k for k, _ in prm.noise]
    cond_seeds = rng.integers(0, SEED_HIGH, size=len(conditions))
    n1_seeds = rng.integers(0, SEED_HIGH, size=len(kinds))
    walks2 = random_walks(box, prm.n_steps, prm.n_trials, rng)
    truth2 = walk_truth(grid, walks2)

    nonfixed_trial = np.any(~fixed[truth["flat"]], axis=0)       # the walk visits a non-fixed point
    summary: dict = {"n_env": int(len(env_flat)), "env_over_Np": len(env_flat) / sc.n_place,
                     "n_nonfixed_range": int((~fixed).sum()), "n_nonfixed_env": int((~fixed[env_flat]).sum()),
                     "trials_visiting_nonfixed": int(nonfixed_trial.sum()),
                     "in_env_chance": len(env_flat) / grid.n_pos, "conditions": []}
    arrays: dict = {"walks": walks, "checkpoints": np.asarray(prm.checkpoints)}
    checks = {"N2": True, "N3": True, "N4": True, "N5": True, "N6": True}
    detail = {"N6_max_dev_in_se": 0.0}

    for model, seed in zip(conditions, cond_seeds):
        sim = noisy_integrate(sc, truth["phases"][0], truth["vel"], model, np.random.default_rng(seed))
        curves, at, n4 = measure(sc, truth, sim["phases"], ctx, prm)
        checks["N4"] &= n4
        key = f"{model.kind}/{model.level:g}"
        if model.kind in MOVE_KINDS:
            ok = _phase_error_matches(grid, sim, truth)
            if model.kind == "velocity":
                acc = np.concatenate([np.zeros((1, grid.dim, prm.n_trials), dtype=np.int64),
                                      np.cumsum(sim["extra"][:, 0], axis=0, dtype=np.int64)])
                ok &= bool(np.array_equal(_signed_errors(grid, sim["phases"], truth),
                                          _wrap(acc, grid.side).transpose(0, 2, 1)))
                checks["N2"] &= ok
            else:
                checks["N3"] &= ok
            if model.level == max(dict(prm.noise)[model.kind]):
                sim2 = noisy_integrate(sc, truth2["phases"][0], truth2["vel"], model, np.random.default_rng(seed))
                checks["N5"] &= bool(np.array_equal(_signed_errors(grid, sim["phases"], truth),
                                                    _signed_errors(grid, sim2["phases"], truth2)))
        row = _summary_row(model, curves, sim, grid, prm)
        if model.kind == "grid_gauss_argmax":
            N = sim["changed"].shape[0] * sim["changed"].shape[2]
            for meas, p in zip(row["noise_rate_per_module"], row["argmax_rate_analytic"]):
                se = np.sqrt(max(p * (1 - p), 1e-12) / N)
                dev = abs(meas - p)
                detail["N6_max_dev_in_se"] = max(detail["N6_max_dev_in_se"], dev / se)
                checks["N6"] &= bool(dev <= prm.n6_n_se * se + 1e-4)
        summary["conditions"].append(row)
        arrays.update({f"{key}/curve_{k}": v for k, v in curves.items()})
        arrays.update({f"{key}/at_{k}": v for k, v in at.items()})
        arrays[f"{key}/noise_changed_rate_by_step"] = sim["changed"].mean(axis=2)

    n1 = {}
    for kind, seed in zip(kinds, n1_seeds):
        sim = noisy_integrate(sc, truth["phases"][0], truth["vel"], NoiseModel(kind, 0.0), np.random.default_rng(seed))
        exact = np.all(sim["phases"] == truth["phases"], axis=(0, 1, 2))   # per trial
        if kind == "grid_gauss_scaffold":
            n1[kind] = {"passed": bool(np.all(exact[~nonfixed_trial])),
                        "trials_not_exact": int((~exact).sum())}
        else:
            n1[kind] = {"passed": bool(np.all(exact)), "trials_not_exact": int((~exact).sum())}
    summary["n1"] = n1
    summary["checks"] = {**checks, "N1": all(v["passed"] for v in n1.values())}
    summary["check_detail"] = detail
    return summary, arrays


CHECK_DESC = {
    "N1": "level 0 is exact path integration (grid_gauss_scaffold: on walks avoiding non-fixed points)",
    "N2": "velocity: phase error == accumulated moves; signed position error == accumulated velocity error",
    "N3": "module_slip: phase error of every module == its accumulated slips",
    "N4": "one scaffold pass changes a noisy state iff it is a non-fixed point",
    "N5": "velocity, module_slip: same noise on other walks -> same signed position errors",
    "N6": "grid_gauss_argmax: measured per-module error rate == analytic rate",
}


def evaluate(summary: dict, prm: PINoiseParams) -> list[dict]:
    """Construction checks N1-N6 for one seed (None: no condition of that kind in the config)."""
    kinds = {k for k, _ in prm.noise}
    needs = {"N2": "velocity" in kinds, "N3": "module_slip" in kinds, "N5": bool(kinds & set(MOVE_KINDS)),
             "N6": "grid_gauss_argmax" in kinds}
    rows = []
    for cid, desc in CHECK_DESC.items():
        passed = summary["checks"][cid] if needs.get(cid, True) else None
        detail = ""
        if cid == "N1":
            detail = ", ".join(f"{k}: {v['trials_not_exact']} trials not exact" for k, v in summary["n1"].items())
        elif cid == "N4":
            detail = f"non-fixed points: {summary['n_nonfixed_range']} in the range, {summary['n_nonfixed_env']} in the env"
        elif cid == "N6":
            detail = f"max deviation {summary['check_detail']['N6_max_dev_in_se']:.2f} SE"
        rows.append({"id": cid, "desc": desc, "passed": passed, "detail": detail})
    return rows
