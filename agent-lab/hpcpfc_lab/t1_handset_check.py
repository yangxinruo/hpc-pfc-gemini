"""T1 first form with the hand-set PFC (no training): ceiling, controls and imagined-velocity noise.

Setting: T0's scaffold and items (same seed -> same W_pg, W_gp and the same random +-1 item at every
grid position, as ca1_check). The environment (track / room, L / Np ~ 0.5) is walked once with exact
path integration and its items are bound (ca1_check.encode_env). Queries: hpcpfc_lab.t1_task.
Every query runs the closed loop
    reset MEC to the exact grid state of the start (the animal is there)
    k times: HandsetT1.command -> HPCLoop.step -> CA1 output [s_hat; e]
    answer = HandsetT1.answer(CA1 output after step k)
once per readback (full, and random V of each rank r). Controllers that send the same commands
share one HPC run.

Conditions (each one change from "exact"):
    exact          exact path integration
    cut_velocity   control: the controller sends v = 0 (MEC stays at the start)
    cut_readback   control: the decoder receives zeros (full readback)
    q = ...        imagined velocity under the "velocity" noise model (hpc.pi_noise); q = 0 is always
                   run, for H4

Construction checks (a failure is a bug):
    H1 exact: the address after step t is start + t d, for every t <= k and every query
    H2 exact: after every step, s_hat equals the item stored at start + t d (max |diff| <= item_tol)
    H3 exact: every readback (full and each rank) answers every query correctly
    H4 q = 0: the address after every step equals the one in "exact"
    H5 q > 0: final address right -> answer right; final address wrong but inside the environment ->
       answer = the item stored at that wrong address (full readback)
    H6 cut_velocity: the answer is the start's item for every query (so none is correct, k >= 1)

Reported, not checked: accuracy vs k under velocity noise, next to the probability that the noise's
extra unit moves add up to zero after k steps (p_zero_displacement).

Random draws, in order: W_pg and its mask, one item per grid position (as T0), the queries, the
readback matrices (ranks in order), then one seed per velocity-noise level.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import binom

from hpcpfc_lab.ca1 import error_stats
from hpcpfc_lab.ca1_check import encode_env
from hpcpfc_lab.hpc.config import HPCConfig, config_from_dict
from hpcpfc_lab.hpc.episode import EpisodeMemory
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.pi_noise import NoiseModel
from hpcpfc_lab.hpc.routes import Box
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns
from hpcpfc_lab.interface import HPCLoop, Readback
from hpcpfc_lab.pfc.handset import HandsetT1
from hpcpfc_lab.t1_task import T1Params, T1Queries, env_route, route_index, sample_queries

SEED_HIGH = 2**63 - 1


@dataclass(frozen=True)
class T1CheckParams:
    """ranks: ranks of the random readbacks (the full readback is always run);
    velocity_q: imagined-velocity noise levels (q = 0 is always added); item_tol: H2 tolerance."""

    ranks: tuple[int, ...] = (1, 2, 4, 8, 16)
    velocity_q: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
    item_tol: float = 1e-10

    def __post_init__(self):
        r = tuple(int(x) for x in self.ranks)
        if any(x < 1 for x in r):
            raise ValueError(f"ranks must be >= 1, got {r}")
        object.__setattr__(self, "ranks", r)
        q = tuple(float(x) for x in self.velocity_q)
        for x in q:
            NoiseModel("velocity", x)                  # validates the level
        object.__setattr__(self, "velocity_q", q)

    @property
    def noise_levels(self) -> tuple[float, ...]:
        """q = 0 (for H4) followed by the configured levels."""
        return (0.0,) + tuple(q for q in self.velocity_q if q != 0.0)


def load_t1_config(path: str | Path) -> tuple[HPCConfig, T1Params, T1CheckParams, list[int], dict]:
    """Read {"hpc": ..., "t1": ..., "check": ..., "seeds": [...]}."""
    raw = json.loads(Path(path).read_text())
    unknown = {k for k in raw if not k.startswith("_")} - {"hpc", "t1", "check", "seeds"}
    if unknown:
        raise ValueError(f"unknown top-level keys in {path}: {sorted(unknown)}")
    cfg = config_from_dict(raw["hpc"], source=f"{path}: hpc")
    if cfg.n_sensory is None:
        raise ValueError(f"{path}: hpc.n_sensory is required")
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    return (cfg, T1Params(**strip(raw["t1"])), T1CheckParams(**strip(raw.get("check", {}))),
            list(raw.get("seeds", [0])), raw)


def p_zero_displacement(k: int, q: float, dim: int) -> float:
    """P(the extra moves of the velocity noise sum to zero after k steps).

    Each step adds, with probability q, a uniformly chosen unit move (2 in 1D, 4 in 2D). With n extra
    moves (binomial(k, q)) the sum is zero with the return probability of a simple random walk:
    1D C(n, n/2) / 2^n, 2D (C(n, n/2) / 2^n)^2 (n even; 0 for odd n).
    """
    n = np.arange(k + 1)
    log_ret = gammaln(n + 1) - 2 * gammaln(n // 2 + 1) - n * np.log(2.0)
    ret = np.where(n % 2 == 0, np.exp(log_ret), 0.0) ** dim
    return float(np.sum(binom.pmf(n, k, q) * ret))


# --- the closed loop -----------------------------------------------------------------------------

def closed_loop(mem: EpisodeMemory, box: Box, queries: T1Queries, ctrls: dict[str, HandsetT1],
                noise: NoiseModel | None = None, rng: Rng | None = None, check_items: bool = False) -> dict:
    """Run every query through PFC -> HPC -> PFC, grouped by k (the controllers must send the same
    commands). Returns
        answers       {controller: (n,) chosen item index}
        final_flat    (n,) flat address after step k
        paths         {k: (k + 1, n_k) flat address after each step, columns in query order of that k}
        bit_err       (n,) fraction of bits with sign(s_hat) != the destination's item, after step k
        path_ok       (check_items) every step's address is start + t d (H1)
        item_dev      (check_items) max |s_hat - item stored at start + t d| over all steps (H2)
        example       (check_items) overlaps s_hat_t . items / Ns, (k + 1, L), for the first query of
                      the largest k
    """
    cut = {c.cut_velocity for c in ctrls.values()}
    if len(cut) != 1:
        raise ValueError("controllers sharing a run must send the same commands")
    lead = next(iter(ctrls.values()))
    grid = mem.grid
    n = len(queries)
    answers = {name: np.empty(n, dtype=np.int64) for name in ctrls}
    final_flat = np.empty(n, dtype=np.int64)
    bit_err = np.empty(n)
    paths = {}
    path_ok, item_dev, example = True, 0.0, None
    k_max = int(queries.k.max())
    for k in np.unique(queries.k):
        idx = np.flatnonzero(queries.k == k)
        sub = queries.subset(idx)
        loop = HPCLoop(mem, noise, rng)
        out = loop.reset(sub.start)
        flats = [loop.address()]
        traj = [out["s_hat"][:, 0] @ mem.items / loop.n_sensory] if check_items and k == k_max else None
        cmd = lead.command(sub.direction)
        for t in range(1, k + 1):
            out = loop.step(cmd)
            flats.append(loop.address())
            if check_items:
                expect = sub.start + t * sub.direction
                path_ok &= bool(np.array_equal(flats[-1], grid.flatten(expect)))
                ri = route_index(box, expect)
                item_dev = max(item_dev, float(np.max(np.abs(out["s_hat"] - mem.items[:, ri]))))
                if traj is not None:
                    traj.append(out["s_hat"][:, 0] @ mem.items / loop.n_sensory)
        for name, c in ctrls.items():
            answers[name][idx] = c.answer(out["out"])
        final_flat[idx] = flats[-1]
        st = error_stats(out["s_hat"], mem.items[:, sub.answer])
        bit_err[idx] = st["bit_err"]
        paths[int(k)] = np.stack(flats)
        if traj is not None:
            example = np.stack(traj)
    res = {"answers": answers, "final_flat": final_flat, "paths": paths, "bit_err": bit_err}
    if check_items:
        res.update(path_ok=path_ok, item_dev=item_dev, example=example)
    return res


def _by_k(queries: T1Queries, res: dict, mem: EpisodeMemory, names: list[str], q: float | None,
          dim: int) -> list[dict]:
    """Per-k summary of one condition."""
    dest_flat = mem.grid.flatten(queries.dest)
    final_ri = mem.route_index(res["final_flat"])
    rows = []
    for k in np.unique(queries.k):
        m = queries.k == k
        ok = res["final_flat"][m] == dest_flat[m]
        row = {"k": int(k), "n": int(m.sum()),
               "acc": {nm: float(np.mean(res["answers"][nm][m] == queries.answer[m])) for nm in names},
               "addr_ok": float(ok.mean()),
               "addr_wrong_in_env": float(np.mean(~ok & (final_ri[m] >= 0))),
               "addr_wrong_out_env": float(np.mean(~ok & (final_ri[m] < 0))),
               "bit_err_median": float(np.median(res["bit_err"][m])),
               "bit_err_max": float(np.max(res["bit_err"][m])),
               # reference for a decoder without information: the best constant answer for this k
               "best_constant": float(np.bincount(queries.answer[m]).max() / m.sum())}
        if q is not None:
            row["p_zero"] = p_zero_displacement(int(k), q, dim)
        rows.append(row)
    return rows


# --- one seed ------------------------------------------------------------------------------------

def run_t1_handset(cfg: HPCConfig, t1p: T1Params, prm: T1CheckParams, rng: Rng) -> tuple[dict, dict]:
    """One seed. Returns (summary, arrays)."""
    grid = GridCode(cfg.periods, cfg.dim)
    sc = Scaffold.from_config(cfg, rng)
    sc.train_hebbian(grid.all_positions())
    sbook = random_patterns(cfg.n_sensory, grid.n_pos, rng)
    box = t1p.box(cfg.dim)
    mem, _ = encode_env(sc, sbook, box)
    if not np.array_equal(grid.flatten(env_route(box)), mem.route_flat):
        raise RuntimeError("the task's route order differs from the encoding route")
    queries = sample_queries(box, t1p.k_values, t1p.n_per_k, rng)
    readbacks = {"full": Readback.full()}
    readbacks.update({f"r{r}": Readback.random(cfg.n_sensory, r, rng) for r in prm.ranks})
    noise_seeds = rng.integers(0, SEED_HIGH, size=len(prm.noise_levels))
    names = list(readbacks)

    ctrls = {nm: HandsetT1(rb, mem.items) for nm, rb in readbacks.items()}
    ctrls["cut_readback"] = HandsetT1(readbacks["full"], mem.items, cut_readback=True)
    exact = closed_loop(mem, box, queries, ctrls, check_items=True)
    cutv = closed_loop(mem, box, queries, {"full": HandsetT1(readbacks["full"], mem.items, cut_velocity=True)})

    conditions = [
        {"name": "exact", "q": None, "by_k": _by_k(queries, exact, mem, names, None, cfg.dim)},
        {"name": "cut_velocity", "q": None, "by_k": _by_k(queries, cutv, mem, ["full"], None, cfg.dim)},
        {"name": "cut_readback", "q": None,
         "by_k": _by_k(queries, {**exact, "answers": {"full": exact["answers"]["cut_readback"]}}, mem, ["full"],
                       None, cfg.dim)},
    ]
    arrays = {"queries/start": queries.start, "queries/direction": queries.direction, "queries/k": queries.k,
              "queries/answer": queries.answer, "queries/start_idx": queries.start_idx,
              "env/route": env_route(box), "exact/example_overlap": exact["example"].astype(np.float32),
              "exact/correct": np.stack([exact["answers"][nm] == queries.answer for nm in names], axis=1),
              "cut_velocity/answer": cutv["answers"]["full"],
              "cut_readback/answer": exact["answers"]["cut_readback"]}
    k_max = int(queries.k.max())
    arrays[f"exact/path_flat_k{k_max}"] = exact["paths"][k_max]           # columns: the queries with k = k_max

    chk = {"H1": exact["path_ok"], "H2": exact["item_dev"] <= prm.item_tol,
           "H3": all(bool(np.all(exact["answers"][nm] == queries.answer)) for nm in names),
           "H4": True, "H5": True,
           "H6": bool(np.array_equal(cutv["answers"]["full"], queries.start_idx))}
    detail = {"H2_item_dev": exact["item_dev"], "H5_n_wrong_in_env": 0, "H5_n_wrong_out_env": 0,
              "H5_out_env_answer_correct": 0}
    for q, seed in zip(prm.noise_levels, noise_seeds):
        res = closed_loop(mem, box, queries, {nm: ctrls[nm] for nm in names}, NoiseModel("velocity", q),
                          np.random.default_rng(seed))
        if q == 0.0:
            chk["H4"] = all(np.array_equal(res["paths"][k], exact["paths"][k]) for k in exact["paths"])
            continue
        ok = res["final_flat"] == mem.grid.flatten(queries.dest)
        ri = mem.route_index(res["final_flat"])
        ans = res["answers"]["full"]
        wrong_in = ~ok & (ri >= 0)
        chk["H5"] &= bool(np.all(ans[ok] == queries.answer[ok]) and np.all(ans[wrong_in] == ri[wrong_in]))
        detail["H5_n_wrong_in_env"] += int(wrong_in.sum())
        detail["H5_n_wrong_out_env"] += int((~ok & (ri < 0)).sum())
        detail["H5_out_env_answer_correct"] += int(np.sum((~ok & (ri < 0)) & (ans == queries.answer)))
        conditions.append({"name": f"q={q:g}", "q": q, "by_k": _by_k(queries, res, mem, names, q, cfg.dim)})
        key = f"q{q:g}"
        arrays[f"{key}/correct"] = np.stack([res["answers"][nm] == queries.answer for nm in names], axis=1)
        arrays[f"{key}/final_route_idx"] = ri
        arrays[f"{key}/path_flat_k{k_max}"] = res["paths"][k_max]

    summary = {"n_env": mem.n_items, "env_over_Np": mem.n_items / sc.n_place, "n_queries": len(queries),
               "readbacks": names, "conditions": conditions, "checks": chk, "check_detail": detail,
               "chance": 1.0 / mem.n_items}
    return summary, arrays


CHECK_DESC = {
    "H1": "exact: address after step t = start + t d (every t, every query)",
    "H2": "exact: s_hat after every step = the item stored at start + t d",
    "H3": "exact: every readback (full and each rank) answers every query correctly",
    "H4": "q = 0: addresses identical to exact at every step",
    "H5": "q > 0: address right -> answer right; wrong but inside env -> answer = item at that address",
    "H6": "cut_velocity: answer = the start's item for every query",
}


def evaluate(summary: dict) -> list[dict]:
    """Construction checks H1-H6 for one seed."""
    d = summary["check_detail"]
    details = {"H2": f"max |s_hat - item| {d['H2_item_dev']:.2e}",
               "H5": (f"{d['H5_n_wrong_in_env']} wrong-in-env and {d['H5_n_wrong_out_env']} out-of-env final "
                      f"addresses; out-of-env answers that happen to be right: {d['H5_out_env_answer_correct']}")}
    return [{"id": cid, "desc": desc, "passed": bool(summary["checks"][cid]), "detail": details.get(cid, "")}
            for cid, desc in CHECK_DESC.items()]
