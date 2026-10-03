"""T1 second form with hand-set PFCs (no training): two ways of finding a landmark X.

Setting: as t1_handset_check (T0's scaffold and items, environment L / Np ~ 0.5, exact encoding).
Both variants use t1_task's queries (start, d, k); the settings are in docs/decisions.md (2026-10-03,
T1 second form):
    variant 1, jump    landmark A = start, X = the item at A; answer = the item at A + k d.
                       The animal is at an unrelated current position P (uniform in the environment).
                       step 0: X (or X with a fraction f of its bits flipped) in LEC with pattern
                       completion -> MEC jumps to the recalled address; CA1 compares s_hat there with
                       the LEC content (so a right recall gives ||e||^2 / Ns = 4 * flipped bits / Ns)
                       steps 1..k: v = d, LEC cleared; answer read from s_hat (HandsetT1's decoder)
    variant 2, seek    current position P = start, X = the item at start + k d; answer = k.
                       every step: v = d with X (or flipped X) in LEC as CA1's target, no pattern
                       completion; stop at the first step whose mismatch estimate <= theta; at most
                       max_steps steps, else "not found"

Conditions (each one change from "exact"):
    variant 1   exact (f = 0); cue noise f; control cut_cue (no pattern completion: MEC stays at P)
    variant 2   exact (f = 0, q = 0); target noise f; imagined-velocity noise q ("velocity" model);
                control: a target that was never stored (a fresh random item)
Every condition runs every readback (full and random V of each rank); controllers that send the
same commands share one HPC run. In variant 2 a query leaves the batch once every controller has
stopped; the velocity noise is drawn for the queries still in the batch, so its realisation is
deterministic for a given config but changes when the set of readbacks changes.

Construction checks (a failure is a bug):
    C1 v1 exact: the recalled address is A iff A is a fixed point of the scaffold
    C2 v1 exact: the jump's mismatch (full readback) is 0 for every correct recall
    C3 v1 exact: every readback answers every query whose recall is right
    C4 v1 f > 0: correct recall -> right answer (full readback), and the jump's mismatch equals
       4 * (flipped bits) / Ns
    C5 v1 cut_cue: the answer is the item at P + k d whenever P + k d is in the environment
    C6 v2 exact, full readback: stops exactly at step k for every query
    C7 v2, every condition: the full readback's mismatch estimate equals ||e||^2 / Ns at every step
    C8 v2 exact, every readback: stops at some step in [1, k] (never late: the estimate is exactly 0
       at the target)
    C9 v1 every f: recall wrong but the walk ends inside the environment -> the answer (full readback)
       is the item stored there

Reported, not checked:
    v1   recall accuracy vs f (to compare with T0's noisy cues), answers that are right although the
         recall was wrong, and how well the jump's mismatch separates right from wrong recalls (AUC)
    v2   outcomes (V2_OUTCOMES) by k, next to predictions:
           p_v2_right        q = 0, any f and readback: P(stop exactly at the target), from the
                             statistics of the estimate (see its docstring)
           p_v2_right_indep  the same at f = 0 if the steps were independent (draft approximation)
           p_first_hit_at_k  full readback, velocity noise q: P(the walk first reaches the target at
                             step k)
         a never-stored target (should not stop with the full readback); the best constant answer
         (1 / number of k)

Random draws, in order: W_pg and its mask, one item per grid position (as T0), the queries, the
current positions of variant 1, the readback matrices (ranks in order), one flip mask per f (shared
by both variants), the never-stored targets, then one seed per velocity-noise level.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import binom, chi2, ncx2

from hpcpfc_lab.ca1_check import auc, encode_env
from hpcpfc_lab.hpc.config import HPCConfig, config_from_dict
from hpcpfc_lab.hpc.episode import EpisodeMemory, scaffold_fixed_points
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.pi_noise import NoiseModel
from hpcpfc_lab.hpc.scaffold import Rng, Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns
from hpcpfc_lab.interface import HPCLoop, Readback
from hpcpfc_lab.pfc.handset import HandsetT1Cue, HandsetT1Seek
from hpcpfc_lab.t1_task import T1Params, T1Queries, env_route, route_index, sample_queries

SEED_HIGH = 2**63 - 1
V2_OUTCOMES = ("right", "target_wrong_count", "false_in_env", "false_out_env", "not_found")


@dataclass(frozen=True)
class T1GoalParams:
    """ranks: random readback ranks (full is always run); flip_fracs: cue / target noise levels f
    (f = 0 is the exact condition, always run); velocity_q: variant 2's imagined-velocity noise levels;
    theta: variant 2's stopping threshold on the mismatch estimate; max_steps: variant 2's step limit
    (None: the environment size); tol: zero tolerance of the construction checks."""

    ranks: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    flip_fracs: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4)
    velocity_q: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
    theta: float = 1.0
    max_steps: int | None = None
    tol: float = 1e-9

    def __post_init__(self):
        r = tuple(int(x) for x in self.ranks)
        if any(x < 1 for x in r):
            raise ValueError(f"ranks must be >= 1, got {r}")
        object.__setattr__(self, "ranks", r)
        f = tuple(float(x) for x in self.flip_fracs)
        if any(x <= 0 or x >= 1 for x in f):
            raise ValueError(f"flip_fracs must lie in (0, 1) (f = 0 is always run), got {f}")
        object.__setattr__(self, "flip_fracs", f)
        q = tuple(float(x) for x in self.velocity_q)
        for x in q:
            NoiseModel("velocity", x)
        object.__setattr__(self, "velocity_q", q)

    def steps_limit(self, t1p: T1Params) -> int:
        return t1p.env_size if self.max_steps is None else int(self.max_steps)


def load_t1_goal_config(path: str | Path) -> tuple[HPCConfig, T1Params, T1GoalParams, list[int], dict]:
    """Read {"hpc": ..., "t1": ..., "check": ..., "seeds": [...]}."""
    raw = json.loads(Path(path).read_text())
    unknown = {k for k in raw if not k.startswith("_")} - {"hpc", "t1", "check", "seeds"}
    if unknown:
        raise ValueError(f"unknown top-level keys in {path}: {sorted(unknown)}")
    cfg = config_from_dict(raw["hpc"], source=f"{path}: hpc")
    if cfg.n_sensory is None:
        raise ValueError(f"{path}: hpc.n_sensory is required")
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    return (cfg, T1Params(**strip(raw["t1"])), T1GoalParams(**strip(raw.get("check", {}))),
            list(raw.get("seeds", [0])), raw)


# --- predictions (variant 2) -----------------------------------------------------------------------

def p_v2_right(k_values, rank: int | None, theta: float, f: float, n_sensory: int,
               n_quad: int = 4000) -> list[float]:
    """Predicted P(variant 2 stops exactly at the target, at step k) for each k, with exact velocity.

    Steps 1..k-1 visit bound non-target positions j (e = x - s_j), step k the target (e = x - X); x is
    the LEC content (X, or X with each bit flipped with probability f).
    Full readback: the estimate is exactly ||e||^2 / Ns = 4 (differing bits) / Ns, with
    Binomial(Ns, 1/2) differing bits at a non-target and Binomial(Ns, f) at the target.
    Random V of rank r: the estimate is ||W^T e||^2 / r with W = V_lower - V_upper (entries N(0, 1/Ns)).
    a = W^T x ~ N(0, I_r) is the same at every step of a walk (x stays in LEC), so the steps are not
    independent; given a,
        non-target   W^T e = a - W^T s_j ~ N(a, I_r)                    -> r est ~ ncx2(r, |a|^2)
        target       W^T e = W^T (x - X) ~ N(2 f a, 4 f (1 - f) I_r)   (at f = 0 the estimate is 0)
    and P(right) = E_a[(1 - P(stop at a non-target | a))^(k - 1) P(stop at the target | a)], averaged
    over |a|^2 ~ chi2_r on n_quad quantile midpoints.
    """
    ks = np.asarray(k_values, dtype=np.int64)
    if rank is None:
        m = np.floor(theta * n_sensory / 4 + 1e-9)
        p_other = binom.cdf(m, n_sensory, 0.5)
        p_target = binom.cdf(m, n_sensory, f)
        return [float((1 - p_other) ** (k - 1) * p_target) for k in ks]
    r = int(rank)
    u = chi2.ppf((np.arange(n_quad) + 0.5) / n_quad, r)
    p_other = ncx2.cdf(r * theta, r, u)
    if f > 0:
        s2 = 4 * f * (1 - f)
        p_target = ncx2.cdf(r * theta / s2, r, f * u / (1 - f))
    else:
        p_target = np.ones_like(u)
    return [float(np.mean((1 - p_other) ** (k - 1) * p_target)) for k in ks]


def p_v2_right_indep(k_values, rank: int | None, theta: float) -> list[float]:
    """The same at f = 0 if every step's estimate were independent: e_other chi2_r / r with
    e_other = 2 (two random +-1 items differ in half the bits), so (1 - chi2_r.cdf(r theta / 2))^(k-1).
    The full readback is exact: no false stop for theta < 2."""
    ks = np.asarray(k_values, dtype=np.int64)
    if rank is None:
        return [1.0 if theta < 2.0 else 0.0 for _ in ks]
    p = chi2.cdf(rank * theta / 2.0, rank)
    return [float((1 - p) ** (k - 1)) for k in ks]


def p_first_hit_at_k(k: int, q: float, dim: int) -> float:
    """P(the noisy imagined walk first reaches the target at step k): variant 2 with the full readback,
    f = 0, velocity noise q (each step, with probability q, one extra unit move out of the 2 dim).

    The walk is at start + t d + D_t and reaches the target at step t iff D_t = (k - t) d. A visit at
    t < k stops the walk with a wrong count. Ignores false stops outside the environment (partial
    matches), so it is an upper bound when those happen.
    """
    n = 2 * k + 3
    c = k + 1                               # index of offset 0
    P = np.zeros((n,) * dim)
    P[(c,) * dim] = 1.0
    for t in range(1, k + 1):
        new = (1 - q) * P
        for axis in range(dim):
            new += q / (2 * dim) * (np.roll(P, 1, axis) + np.roll(P, -1, axis))
        P = new
        if t < k:
            P[(c + k - t,) + (c,) * (dim - 1)] = 0.0       # offset (k - t) along d, 0 across
    return float(P[(c,) * dim])


def flip(items: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, -items, items)


# --- variant 1: jump by content ----------------------------------------------------------------------

def jump_loop(mem: EpisodeMemory, queries: T1Queries, current: np.ndarray, cues: np.ndarray,
              pfcs: dict[str, HandsetT1Cue], n_iter: int) -> dict:
    """Variant 1 for every query, grouped by k. Returns answers {name: (n,)}, recalled (n,) flat
    address after the jump, final_flat (n,), mismatch {name: (n,)} at the jump (None with cut_cue)."""
    cut = {p.cut_cue for p in pfcs.values()}
    if len(cut) != 1:
        raise ValueError("controllers sharing a run must send the same commands")
    lead = next(iter(pfcs.values()))
    dim = mem.grid.dim
    n = len(queries)
    answers = {nm: np.empty(n, dtype=np.int64) for nm in pfcs}
    mismatch = None if lead.cut_cue else {nm: np.empty(n) for nm in pfcs}
    recalled = np.empty(n, dtype=np.int64)
    final_flat = np.empty(n, dtype=np.int64)
    for k in np.unique(queries.k):
        idx = np.flatnonzero(queries.k == k)
        loop = HPCLoop(mem, n_iter=n_iter)
        loop.reset(current[idx])
        out = loop.step(lead.cue_command(cues[:, idx], dim))
        recalled[idx] = loop.address()
        if mismatch is not None:
            for nm, p in pfcs.items():
                mismatch[nm][idx] = p.recall_mismatch(out["out"], cues[:, idx])
        cmd = lead.walk_command(queries.direction[idx])
        for _ in range(int(k)):
            out = loop.step(cmd)
        for nm, p in pfcs.items():
            answers[nm][idx] = p.answer(out["out"])
        final_flat[idx] = loop.address()
    return {"answers": answers, "recalled": recalled, "final_flat": final_flat, "mismatch": mismatch}


def _quant(x: np.ndarray) -> list[float] | None:
    return None if x.size == 0 else [float(v) for v in np.quantile(x, [0, 0.5, 1])]


def _v1_summary(res: dict, queries: T1Queries, mem: EpisodeMemory, names: list[str], A_flat: np.ndarray) -> dict:
    ok = res["recalled"] == A_flat
    ri = mem.route_index(res["recalled"])
    ks = np.unique(queries.k)
    right = {nm: res["answers"][nm] == queries.answer for nm in names}
    row = {"recall_ok": float(ok.mean()),
           "recall_wrong_in_env": float(np.mean(~ok & (ri >= 0))),
           "recall_wrong_out_env": float(np.mean(~ok & (ri < 0))),
           "n_recall_wrong": int((~ok).sum()),
           "acc": {nm: float(right[nm].mean()) for nm in names},
           # share of all queries whose answer is right although the recalled address was wrong
           "right_despite_wrong_recall": {nm: float(np.mean(right[nm] & ~ok)) for nm in names},
           "acc_by_k": {nm: [float(right[nm][queries.k == k].mean()) for k in ks] for nm in names}}
    if res["mismatch"] is not None:
        mm = res["mismatch"]
        row["mismatch_ok"] = {nm: _quant(mm[nm][ok]) for nm in names}
        row["mismatch_wrong"] = {nm: _quant(mm[nm][~ok]) for nm in names}
        row["auc_detect_wrong"] = {nm: (auc(mm[nm][ok], mm[nm][~ok]) if ok.any() and (~ok).any() else None)
                                   for nm in names}
    return row


# --- variant 2: walk until the target matches -----------------------------------------------------------

def seek_loop(mem: EpisodeMemory, queries: T1Queries, targets: np.ndarray, pfcs: dict[str, HandsetT1Seek],
              max_steps: int, noise: NoiseModel | None = None, rng: Rng | None = None,
              example: int | None = None) -> dict:
    """Variant 2 for all queries in one batch; a query leaves the batch once every controller has
    stopped. Returns stop_t {name: (n,)} (-1: not found), stop_flat {name: (n,)}, full_dev (max
    |full estimate - ||e||^2 / Ns|), est_at_k (n,) the full estimate at step k (nan if the query left
    earlier), and with `example` the estimates of every controller along that query's walk,
    (n_controllers, max_steps)."""
    n = len(queries)
    names = list(pfcs)
    stop_t = {nm: np.full(n, -1, dtype=np.int64) for nm in names}
    stop_flat = {nm: np.full(n, -1, dtype=np.int64) for nm in names}
    est_at_k = np.full(n, np.nan)
    trace = None if example is None else np.full((len(names), max_steps), np.nan)
    full_dev = 0.0
    refs = {nm: p.reference(targets) for nm, p in pfcs.items()}       # PFC holds r* for the whole walk
    loop = HPCLoop(mem, noise, rng)
    loop.reset(queries.start)
    active = np.arange(n)
    lead = pfcs[names[0]]
    for t in range(1, max_steps + 1):
        tgt = targets[:, active]
        out = loop.step(lead.command(queries.direction[active], tgt))
        flat = loop.address()
        e_mse = np.einsum("ij,ij->j", out["e"], out["e"]) / out["e"].shape[0]
        done = np.ones(len(active), dtype=bool)
        at_k = queries.k[active] == t
        ex = None if trace is None else np.flatnonzero(active == example)
        for i, nm in enumerate(names):
            est = pfcs[nm].mismatch(out["out"], ref=refs[nm][:, active])
            if nm == "full":
                full_dev = max(full_dev, float(np.max(np.abs(est - e_mse))))
                est_at_k[active[at_k]] = est[at_k]
            new = (stop_t[nm][active] < 0) & (est <= pfcs[nm].theta)
            stop_t[nm][active[new]] = t
            stop_flat[nm][active[new]] = flat[new]
            done &= stop_t[nm][active] >= 0
            if ex is not None and ex.size:
                trace[i, t - 1] = est[ex[0]]
        if done.any():
            loop.select(~done)
            active = active[~done]
        if active.size == 0:
            break
    return {"stop_t": stop_t, "stop_flat": stop_flat, "full_dev": full_dev, "est_at_k": est_at_k, "trace": trace}


def v2_outcomes(stop_t: np.ndarray, stop_flat: np.ndarray, queries: T1Queries, mem: EpisodeMemory) -> dict:
    """Boolean masks of the exclusive outcomes of variant 2 (V2_OUTCOMES)."""
    dest_flat = mem.grid.flatten(queries.dest)
    found = stop_t >= 0
    at_target = found & (stop_flat == dest_flat)
    right = at_target & (stop_t == queries.k)
    false = found & ~at_target
    in_env = mem.route_index(np.where(found, stop_flat, 0)) >= 0
    return {"right": right, "target_wrong_count": at_target & ~right, "false_in_env": false & in_env,
            "false_out_env": false & ~in_env, "not_found": ~found}


def _v2_summary(res: dict, queries: T1Queries, mem: EpisodeMemory, names: list[str]) -> dict:
    outcomes = {nm: v2_outcomes(res["stop_t"][nm], res["stop_flat"][nm], queries, mem) for nm in names}
    by_k = []
    for k in np.unique(queries.k):
        m = queries.k == k
        by_k.append({"k": int(k), "n": int(m.sum()),
                     **{o: {nm: float(outcomes[nm][o][m].mean()) for nm in names} for o in V2_OUTCOMES}})
    total = {o: {nm: float(outcomes[nm][o].mean()) for nm in names} for o in V2_OUTCOMES}
    return {"by_k": by_k, "total": total}


# --- one seed ----------------------------------------------------------------------------------------

def run_t1_goal(cfg: HPCConfig, t1p: T1Params, prm: T1GoalParams, rng: Rng) -> tuple[dict, dict]:
    """One seed. Returns (summary, arrays)."""
    grid = GridCode(cfg.periods, cfg.dim)
    sc = Scaffold.from_config(cfg, rng)
    sc.train_hebbian(grid.all_positions())
    sbook = random_patterns(cfg.n_sensory, grid.n_pos, rng)
    box = t1p.box(cfg.dim)
    mem, _ = encode_env(sc, sbook, box)
    route = env_route(box)
    if not np.array_equal(grid.flatten(route), mem.route_flat):
        raise RuntimeError("the task's route order differs from the encoding route")
    queries = sample_queries(box, t1p.k_values, t1p.n_per_k, rng)
    n = len(queries)
    current = route[rng.integers(0, len(route), size=n)]
    readbacks = {"full": Readback.full()}
    readbacks.update({f"r{r}": Readback.random(cfg.n_sensory, r, rng) for r in prm.ranks})
    flips = {f: rng.random((cfg.n_sensory, n)) < f for f in prm.flip_fracs}
    novel = random_patterns(cfg.n_sensory, n, rng)
    noise_seeds = rng.integers(0, SEED_HIGH, size=len(prm.velocity_q))
    names = list(readbacks)
    max_steps = prm.steps_limit(t1p)
    X1 = mem.items[:, queries.start_idx]          # variant 1: the landmark's item
    X2 = mem.items[:, queries.answer]             # variant 2: the target's item
    A_flat = grid.flatten(queries.start)
    env_fixed = scaffold_fixed_points(sc, mem.route_flat)
    fixed = env_fixed[queries.start_idx]
    ks = np.unique(queries.k)
    tol = prm.tol
    chk = {}
    detail = {"n_env_not_fixed": int((~env_fixed).sum()), "C4_max_dev": 0.0, "C7_max_dev": 0.0,
              "C9_n_wrong_inside": 0}
    arrays = {"queries/start": queries.start, "queries/direction": queries.direction, "queries/k": queries.k,
              "queries/answer": queries.answer, "queries/start_idx": queries.start_idx, "v1/current": current,
              "env/route": route}

    # variant 1 -------------------------------------------------------------------
    jumpers = {nm: HandsetT1Cue(rb, mem.items) for nm, rb in readbacks.items()}
    v1 = []
    chk["C4"] = True
    chk["C9"] = True
    for f in (0.0,) + prm.flip_fracs:
        cues = X1 if f == 0.0 else flip(X1, flips[f])
        res = jump_loop(mem, queries, current, cues, jumpers, cfg.n_iter)
        ok = res["recalled"] == A_flat
        name = "exact" if f == 0.0 else f"f={f:g}"
        v1.append({"name": name, "f": f, **_v1_summary(res, queries, mem, names, A_flat)})
        key = "v1/" + name.replace("=", "")
        arrays[f"{key}/recall_ok"] = ok
        arrays[f"{key}/mismatch"] = np.stack([res["mismatch"][nm] for nm in names]).astype(np.float32)
        arrays[f"{key}/correct"] = np.stack([res["answers"][nm] == queries.answer for nm in names])
        arrays[f"{key}/recalled_route_idx"] = mem.route_index(res["recalled"])
        final_ri = mem.route_index(res["final_flat"])
        wrong_inside = ~ok & (final_ri >= 0)
        chk["C9"] &= bool(np.array_equal(res["answers"]["full"][wrong_inside], final_ri[wrong_inside]))
        detail["C9_n_wrong_inside"] += int(wrong_inside.sum())
        if f == 0.0:
            chk["C1"] = bool(np.array_equal(ok, fixed))
            chk["C2"] = bool(np.all(res["mismatch"]["full"][ok] <= tol))
            chk["C3"] = all(bool(np.all(res["answers"][nm][ok] == queries.answer[ok])) for nm in names)
        elif ok.any():
            nflip = flips[f].sum(axis=0)
            dev = float(np.max(np.abs(res["mismatch"]["full"][ok] - 4 * nflip[ok] / cfg.n_sensory)))
            detail["C4_max_dev"] = max(detail["C4_max_dev"], dev)
            chk["C4"] &= bool(np.all(res["answers"]["full"][ok] == queries.answer[ok])) and dev <= tol
    cut = jump_loop(mem, queries, current, X1, {"full": HandsetT1Cue(readbacks["full"], mem.items, cut_cue=True)},
                    cfg.n_iter)
    v1.append({"name": "cut_cue", "f": None, **_v1_summary(cut, queries, mem, ["full"], A_flat)})
    land = route_index(box, current + queries.k[:, None] * queries.direction)
    inside = land >= 0
    chk["C5"] = bool(np.array_equal(cut["answers"]["full"][inside], land[inside]))
    detail["C5_n_inside"] = int(inside.sum())

    # variant 2 -------------------------------------------------------------------
    seekers = {nm: HandsetT1Seek(rb, prm.theta) for nm, rb in readbacks.items()}
    k_max = int(ks.max())
    example = int(np.flatnonzero(queries.k == k_max)[0])
    conds = ([("exact", 0.0, X2, None)] + [(f"f={f:g}", f, flip(X2, flips[f]), None) for f in prm.flip_fracs]
             + [(f"q={q:g}", 0.0, X2, (q, s)) for q, s in zip(prm.velocity_q, noise_seeds)]
             + [("novel_target", None, novel, None)])
    v2 = []
    for name, f, targets, noise in conds:
        model, nrng = (None, None) if noise is None else (NoiseModel("velocity", noise[0]),
                                                          np.random.default_rng(noise[1]))
        res = seek_loop(mem, queries, targets, seekers, max_steps, model, nrng,
                        example=example if name == "exact" else None)
        detail["C7_max_dev"] = max(detail["C7_max_dev"], res["full_dev"])
        row = {"name": name, "f": f, "q": None if noise is None else noise[0],
               **_v2_summary(res, queries, mem, names)}
        if noise is None and f is not None:
            row["est_at_target"] = _quant(res["est_at_k"][~np.isnan(res["est_at_k"])])
            row["pred_right"] = {nm: p_v2_right(ks, readbacks[nm].rank, prm.theta, f, cfg.n_sensory)
                                 for nm in names}
        elif noise is not None:
            row["pred_right"] = {"full": [p_first_hit_at_k(int(k), noise[0], cfg.dim) for k in ks]}
        if name == "exact":
            row["pred_right_indep"] = {nm: p_v2_right_indep(ks, readbacks[nm].rank, prm.theta) for nm in names}
        v2.append(row)
        key = "v2/" + name.replace("=", "")
        arrays[f"{key}/stop_t"] = np.stack([res["stop_t"][nm] for nm in names]).astype(np.int16)
        arrays[f"{key}/stop_flat"] = np.stack([res["stop_flat"][nm] for nm in names]).astype(np.int32)
        if name == "exact":
            arrays["v2/exact/example_trace"] = res["trace"].astype(np.float32)
            arrays["v2/exact/example_index"] = np.array(example)
            chk["C6"] = bool(np.array_equal(res["stop_t"]["full"], queries.k))
            chk["C8"] = all(bool(np.all((res["stop_t"][nm] >= 1) & (res["stop_t"][nm] <= queries.k)))
                            for nm in names)
    chk["C7"] = detail["C7_max_dev"] <= tol

    summary = {"n_env": mem.n_items, "env_over_Np": mem.n_items / sc.n_place, "n_queries": n,
               "readbacks": names, "ranks": {nm: readbacks[nm].rank for nm in names},
               "k_values": [int(k) for k in ks], "max_steps": max_steps, "theta": prm.theta,
               "variant1": v1, "variant2": v2,
               "v2_best_constant": 1.0 / len(ks), "chance": 1.0 / mem.n_items,
               "checks": chk, "check_detail": detail}
    return summary, arrays


CHECK_DESC = {
    "C1": "v1 exact: recalled address = A iff A is a scaffold fixed point",
    "C2": "v1 exact: the jump's mismatch (full readback) = 0 for every correct recall",
    "C3": "v1 exact: every readback answers every query whose recall is right",
    "C4": "v1 f > 0: correct recall -> right answer; jump mismatch = 4 * flipped bits / Ns",
    "C5": "v1 cut_cue: answer = the item at P + k d whenever it is in the environment",
    "C6": "v2 exact, full readback: stops exactly at step k",
    "C7": "v2: full-readback mismatch estimate = ||e||^2 / Ns at every step",
    "C8": "v2 exact, every readback: stops within [1, k] (never late)",
    "C9": "v1: recall wrong, walk ends inside env -> answer (full) = the item there",
}


def evaluate(summary: dict) -> list[dict]:
    """Construction checks C1-C9 for one seed."""
    d = summary["check_detail"]
    details = {"C1": f"{d['n_env_not_fixed']} environment positions are not fixed points",
               "C4": f"max deviation {d['C4_max_dev']:.2e}",
               "C5": f"{d['C5_n_inside']} queries land inside the environment",
               "C7": f"max deviation {d['C7_max_dev']:.2e}",
               "C9": f"{d['C9_n_wrong_inside']} wrong recalls end inside the environment"}
    return [{"id": cid, "desc": desc, "passed": bool(summary["checks"][cid]), "detail": details.get(cid, "")}
            for cid, desc in CHECK_DESC.items()]
