"""v2-M0 checks without training (docs/PLAN.md "v2.0 探索线"), per code (one-hot v1.2 or phasor v2.0) and seed.

Every check runs through the same functions for both MEC kinds, so v1.2 and v2.0 are measured the same way.
Rooms lie inside the 60 x 60 square for both codes (the plane does not wrap).

1  path integration: random walks of unit moves inside the square (real moves and one-hot commands through step())
   and closed loops (rectangles, a walk and its reverse); g equals encode(true position) to tol_path
2  place fields: per cell, the 4-connected fields in a room_side room, the single-field and silent fractions, the
   population-vector cosine vs distance over the square; ratemaps of a few cells
3  writes and reads: online RLS equals the ridge solution for the same delta; recall (address -> object) and
   jumps (object -> address) vs the number of bindings, RLS and Hebbian
4  blank detection: the address novelty nu = delta h^T P h / |h|^2 (fastweights.novelty) on four write patterns of a
   15 x 15 room (as the 11-08 numpy check), under three address conditions:
     exact     reads at the lattice addresses
     offset    reads after the model's own soft move command with weight r on a unit move (phasor: r cells along
               it; one-hot: (1 - r) g + r shift(g)), the worst of the four directions per cell; writes exact
     noise     v1.2's "velocity" noise (hpc.pi_noise): with probability q per step one extra unit move. A snake
               through the room writes the pattern's cells, a second snake reads every cell; each pass starts
               exactly at the corner, with its own noise; cells are labelled by their true position
5  jumps: every bound object as a cue jumps to its cell (decode = nearest lattice point), then a random commanded
   walk; the jump's error in g, the CA1 mismatch n at the target vs an unbound cue, and (phasor) the jumped state's
   position error and distance from the code manifold. Also the scaffold's self-consistency, decode(jump(W_gh h(x)))
   == x over all lattice points, and for the phasor its dependence on the CA3 active fraction
6  gradients (as M0 check 5): "jump to X, then +x", answer read from x_rec; relaxed forward: autograd vs finite
   differences; hard forward: the size of the gradient on each logit, compared across codes (report only)
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage

from hpcpfc_lab.hpc.pi_noise import random_moves
from hpcpfc_lab.hpc.routes import snake_2d
from hpcpfc_lab.hpc.sensory import pinv
from hpcpfc_lab.model import fastweights as fwm
from hpcpfc_lab.model.build import PhasorFixed, draw_seed, phasor_ca3
from hpcpfc_lab.model.config import ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.fastweights import FastWeight
from hpcpfc_lab.model.m0_check import _rel, _room_objects, answer_loss, query, room_routes, study
from hpcpfc_lab.model.mec import JUMP, MOVES, N_COMMANDS, N_MOVES, STAY, move_index
from hpcpfc_lab.model.mec_phasor import phasor_code, wave_vectors
from hpcpfc_lab.model.pfc import IdlePFC, StubPFC, onehot_logits
from hpcpfc_lab.model.step import HPCModel, StepInput, step

UNIT_MOVES = tuple(k for k, v in enumerate(MOVES) if v != (0, 0))


# --- parameters ----------------------------------------------------------------

@dataclass(frozen=True)
class V2M0Params:
    """Sizes and tolerances of the v2-M0 checks (module docstring).

    pi_*:            check 1: walkers and steps of the random walks; loops as (a, b, repeats) rectangles walked
                     +x a, +y b, -x a, -y b; pi_reverse steps of a walk followed by its exact reverse
    room_side:       check 2 room (and check 4, whose patterns are those of the 11-08 numpy check for a 15 room)
    pv_distances:    check 2 distances of the population-vector cosine; n_ratemaps cells saved per code and seed
    rls_*, capacity_*, jump_sides: check 3 as M0's checks 2 and 3
    blank_*:         check 4: deltas, offsets r, noise levels q, noise trials, cells of the "half" pattern
    jump_room_sides: check 5 rooms (distinct objects); jump_walk commanded steps after each jump;
                     jump_active_sweep: phasor active fractions of the scaffold self-consistency diagnostic
    grad_*:          check 6 as M0 check 5
    ref_tol_*:       check 2: |seed value - reference| allowed for the codes that have reference numbers
    tol_*:           pass thresholds
    """

    pi_walkers: int = 8
    pi_steps: int = 1000
    pi_loops: tuple[tuple[int, int, int], ...] = ((1, 1, 250), (5, 3, 60), (12, 7, 25))
    pi_reverse: int = 500
    room_side: int = 15
    pv_distances: tuple[int, ...] = (1, 2, 3, 5, 10)
    n_ratemaps: int = 6
    rls_sides: tuple[int, ...] = (5, 9, 10, 14)
    rls_deltas: tuple[float, ...] = (1e-2, 1e-4, 1e-6)
    capacity_sides: tuple[int, ...] = (3, 5, 7, 9, 10, 12, 14, 17, 20, 24, 30)
    capacity_rooms: int = 4
    jump_sides: tuple[int, ...] = (3, 5, 7, 9, 10)
    blank_deltas: tuple[float, ...] = (1e-4, 1e-2)
    blank_offsets: tuple[float, ...] = (0.1, 0.25, 0.5)
    blank_noise_q: tuple[float, ...] = (0.001, 0.003, 0.01)
    blank_noise_trials: int = 20
    blank_half: int = 112
    jump_room_sides: tuple[int, ...] = (5, 9, 10)
    jump_walk: int = 6
    jump_active_sweep: tuple[float, ...] = (0.03, 0.05, 0.1, 0.2)
    grad_side: int = 5
    grad_batch: int = 2
    grad_logit_scale: float = 3.0
    grad_fd_eps: float = 1e-6
    grad_answer_beta: float = 10.0
    ref_tol_fields: float = 0.2
    ref_tol_single: float = 0.1
    ref_tol_pv: float = 0.04
    tol_path: float = 1e-10
    tol_ridge: float = 1e-8
    tol_n_target: float = 1e-6
    tol_walk_growth: float = 1e-10
    tol_fd: float = 1e-6

    def __post_init__(self):
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, list):
                object.__setattr__(self, f.name, tuple(tuple(x) if isinstance(x, list) else x for x in v))


@dataclass(frozen=True)
class Code:
    """One code of the comparison: a name, its ModelConfig and optional reference numbers (decisions 2026-11-08)."""

    name: str
    cfg: ModelConfig
    reference: dict


def load_v2_m0_config(path) -> tuple[list[Code], V2M0Params, list[int], dict]:
    raw = load_json(path)
    base = {k: v for k, v in raw["model"].items() if not k.startswith("_")}
    codes = [Code(c["name"], model_config_from_dict({**base, **c.get("model", {})}, source=f"{path}:{c['name']}"),
                  {k: v for k, v in c.get("reference", {}).items() if not k.startswith("_")})
             for c in raw["codes"]]
    fields = {f.name for f in dataclasses.fields(V2M0Params)}
    kwargs = {k: v for k, v in raw.get("v2_m0", {}).items() if not k.startswith("_")}
    unknown = set(kwargs) - fields
    if unknown:
        raise ValueError(f"unknown v2_m0 keys in {path}: {sorted(unknown)}")
    return codes, V2M0Params(**kwargs), list(raw["seeds"]), raw


# --- helpers -------------------------------------------------------------------

def make_model(cfg: ModelConfig, seed: int, **changes) -> HPCModel:
    fixed, E = draw_seed(cfg, seed)
    return HPCModel(cfg.replace(**changes) if changes else cfg, fixed, E, seed=seed)


def side_of(model: HPCModel) -> int:
    return model.mec.lattice.side


def inside_lower(rng: np.random.Generator, side_len: int, room: int, n: int | None = None) -> np.ndarray:
    """Lower corner(s) of room x room rooms inside the square."""
    return rng.integers(0, side_len - room + 1, 2 if n is None else (n, 2))


def addresses(model: HPCModel, pos) -> torch.Tensor:
    return model.ca3.address(model.mec.encode(pos))


def flat(model: HPCModel, pos) -> np.ndarray:
    return model.mec.lattice.flatten(np.asarray(pos).reshape(-1, 2))


def walk_inside(rng: np.random.Generator, start: np.ndarray, T: int, side: int,
                moves=UNIT_MOVES + (STAY,)) -> tuple[np.ndarray, np.ndarray]:
    """Random walk choosing uniformly among `moves` that stay inside the square: moves (T, B), positions (T + 1, B, 2)."""
    V = np.asarray(MOVES)
    moves = np.asarray(moves)
    p = np.asarray(start).copy()
    pos, out = [p], np.empty((T, len(p)), dtype=np.int64)
    for t in range(T):
        nxt = p[:, None, :] + V[moves][None]
        ok = np.all((nxt >= 0) & (nxt < side), axis=-1)
        k = moves[np.argmax(rng.random(ok.shape) * ok, axis=1)]
        out[t], p = k, p + V[k]
        pos.append(p)
    return out, np.stack(pos)


def run_moves(model: HPCModel, start, moves: np.ndarray, commanded: bool) -> list[torch.Tensor]:
    """g after each of moves (T, B) through step(): real moves, or one-hot commands of an empty-memory model."""
    T, B = moves.shape
    dt = model.cfg.torch_dtype
    st = model.init_state(start)
    if commanded:
        pfc = StubPFC(onehot_logits(torch.as_tensor(moves), N_COMMANDS, 3.0, dt),
                      torch.zeros(T, B, model.cortex.n_vocab, dtype=dt))
    else:
        pfc = IdlePFC(B, model.cortex.n_vocab, dt)
    gs = []
    for t in range(T):
        inp = StepInput.make(t, B) if commanded else StepInput.make(t, B, move=torch.as_tensor(moves[t]))
        st, _ = step(model, pfc, st, inp)
        gs.append(st.g)
    return gs


def refine_position(model: HPCModel, g: torch.Tensor, start: np.ndarray, iters: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Phasor only: the real position p minimizing |g - encode(p)| (Gauss-Newton from `start`), and that distance
    (how far g is from any position's code). J^T J = sum_j K_j K_j^T is constant for unit pairs."""
    mec = model.mec
    K, off = mec.K.numpy(), mec.offset.numpy()
    G = g.detach().numpy().reshape(len(g), -1, 2)
    p = np.asarray(start, dtype=np.float64).copy()
    A = np.linalg.inv(K.T @ K)
    for _ in range(iters):
        phi = p @ K.T + off
        c, s = np.cos(phi), np.sin(phi)
        r_c, r_s = G[..., 0] - c, G[..., 1] - s
        p = p + (-s * r_c + c * r_s) @ K @ A
    resid = np.linalg.norm(G.reshape(len(g), -1) - phasor_code(p, K, off), axis=1)
    return p, resid


# --- check 1: path integration -------------------------------------------------

def _loop_moves(a: int, b: int, reps: int) -> list[int]:
    one = [move_index((1, 0))] * a + [move_index((0, 1))] * b + [move_index((-1, 0))] * a + [move_index((0, -1))] * b
    return one * reps


def check_path(model: HPCModel, prm: V2M0Params, seed: int) -> dict:
    side = side_of(model)
    rng = np.random.default_rng([seed, 1])
    start = rng.integers(0, side, (prm.pi_walkers, 2))
    moves, pos = walk_inside(rng, start, prm.pi_steps, side)
    out = {}
    for kind, commanded in (("real", False), ("commanded", True)):
        gs = run_moves(model, start, moves, commanded)
        err = np.array([float((g - model.mec.encode(pos[t + 1])).abs().max()) for t, g in enumerate(gs)])
        dec = np.array([np.mean(model.mec.decode(g) == flat(model, pos[t + 1])) for t, g in enumerate(gs)])
        out[kind] = {"max_err": float(err.max()), "err_by_step": err.tolist(), "decode_acc": float(dec.min()),
                     "g_final": gs[-1]}
    same = bool(torch.equal(out["real"].pop("g_final"), out["commanded"].pop("g_final")))
    # closed loops, padded with "stay" to a common length; one batch element each
    seqs = [_loop_moves(*lp) for lp in prm.pi_loops]
    names = [f"rect {a}x{b} x{r}" for a, b, r in prm.pi_loops]
    w, _ = walk_inside(rng, np.array([[side // 2, side // 2]]), prm.pi_reverse, side, UNIT_MOVES)
    inverse = {move_index(v): move_index(tuple(-c for c in v)) for v in MOVES}
    seqs.append(list(w[:, 0]) + [inverse[k] for k in w[::-1, 0]])
    names.append(f"walk {prm.pi_reverse} + reverse")
    T = max(len(s) for s in seqs)
    loop_moves = np.array([s + [STAY] * (T - len(s)) for s in seqs]).T
    loop_start = np.array([[20, 20]] * (len(seqs) - 1) + [[side // 2, side // 2]])
    gl = run_moves(model, loop_start, loop_moves, commanded=False)
    g0 = model.mec.encode(loop_start)
    out["loops"] = [{"loop": n, "steps": len(s), "return_err": float((gl[-1][i] - g0[i]).abs().max())}
                    for i, (n, s) in enumerate(zip(names, seqs))]
    out["real_equals_commanded"] = same
    return out


# --- check 2: place fields -----------------------------------------------------

def field_stats(act: np.ndarray) -> dict:
    """act (X, Y, N_h) bool: fields (4-connected components) per cell."""
    n = np.array([ndimage.label(act[..., i])[1] for i in range(act.shape[-1])])
    on = n > 0
    return {"active_frac": float(act.mean()), "fields_per_active_cell": float(n[on].mean()) if on.any() else 0.0,
            "single_frac": float(np.mean(n[on] == 1)) if on.any() else 0.0, "silent_frac": float(np.mean(~on)),
            "fields_hist": np.bincount(n, minlength=6)[:6].tolist() + [int(np.sum(n >= 6))]}


def pv_cosine(H: np.ndarray, d: int, axis: int) -> float:
    """Mean cosine between population vectors d cells apart along axis (all pairs inside the square)."""
    a = H[:-d] if axis == 0 else H[:, :-d]
    b = H[d:] if axis == 0 else H[:, d:]
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
    return float((num / den).mean())


def check_fields(model: HPCModel, prm: V2M0Params, seed: int) -> dict:
    side = side_of(model)
    H = addresses(model, model.mec.lattice.all_positions()).numpy().reshape(side, side, -1)
    rng = np.random.default_rng([seed, 2])
    lo = inside_lower(rng, side, prm.room_side)
    room = H[lo[0]:lo[0] + prm.room_side, lo[1]:lo[1] + prm.room_side]
    in_room = np.flatnonzero((room > 0).any(axis=(0, 1)))
    cells = rng.choice(in_room, min(prm.n_ratemaps, len(in_room)), replace=False)
    return {"room_lower": lo.tolist(), "room": field_stats(room > 0), "square": field_stats(H > 0),
            "active_per_position": float((H > 0).sum(-1).mean()),
            "silent_positions": int(np.sum((H > 0).sum(-1) == 0)),
            "pv_x": {d: pv_cosine(H, d, 0) for d in prm.pv_distances},
            "pv_y": {d: pv_cosine(H, d, 1) for d in prm.pv_distances},
            "ratemap_cells": cells.tolist(), "ratemaps": H[..., cells]}


# --- check 3: RLS vs ridge, recall vs bindings ---------------------------------

def check_memory(cfg: ModelConfig, prm: V2M0Params, seed: int) -> dict:
    fixed, E = draw_seed(cfg, seed)
    side_len = make_model(cfg, seed).mec.lattice.side
    rows = []
    for side in prm.rls_sides:
        rng = np.random.default_rng([seed, 3, side])
        L = side * side
        distinct = L <= cfg.n_items
        lower = inside_lower(rng, side_len, side)
        objs = _room_objects(rng, cfg.n_items, (1, L), distinct)
        for delta in prm.rls_deltas:
            model = HPCModel(cfg.replace(write_rule="rls", rls_delta=delta), fixed, E, seed=seed)
            st, tr = study(model, [lower], side, objs)
            H = tr.h[0].T
            S = model.cortex.E[torch.as_tensor(objs[0])].T
            W_sh, W_hs = st.W_sh.W[0].numpy(), st.W_hs.W[0].numpy()
            Hn, Sn = H.numpy(), S.numpy()
            rows.append({"side": side, "L": L, "distinct": distinct, "delta": delta,
                         "rank_H": int(np.linalg.matrix_rank(Hn)), "cond_HtH": float(np.linalg.cond(Hn.T @ Hn)),
                         "ridge_sh": _rel(W_sh, fwm.ridge(H, S, delta).numpy()),
                         "ridge_hs": _rel(W_hs, fwm.ridge(S, H, delta).numpy()),
                         "pinv_sh": _rel(W_sh, Sn @ pinv(Hn, "rank")), "pinv_hs": _rel(W_hs, Hn @ pinv(Sn, "rank"))})
    recall, jump = [], []
    R = prm.capacity_rooms
    for rule in ("rls", "hebb"):
        model = HPCModel(cfg.replace(write_rule=rule), fixed, E, seed=seed)
        for side in prm.capacity_sides:
            rng = np.random.default_rng([seed, 3, 100 + side])
            lowers = inside_lower(rng, side_len, side, R)
            objs = _room_objects(rng, cfg.n_items, (R, side * side), distinct=False)
            st, _ = study(model, lowers, side, objs)
            H = addresses(model, room_routes(lowers, side).reshape(-1, 2)).view(R, side * side, -1)
            s_hat = torch.matmul(st.W_sh.W, H.transpose(1, 2)).transpose(1, 2)
            pred = model.cortex.nearest(s_hat).numpy()
            recall.append({"rule": rule, "L": side * side, "acc": float(np.mean(pred == objs))})
        for side in prm.jump_sides:
            rng = np.random.default_rng([seed, 3, 1000 + side])
            lowers = inside_lower(rng, side_len, side, R)
            objs = _room_objects(rng, cfg.n_items, (R, side * side), distinct=True)
            st, _ = study(model, lowers, side, objs)
            target = flat(model, room_routes(lowers, side)).reshape(R, -1)
            ok = []
            for r in range(R):
                x_cue = model.cortex.E[torch.as_tensor(objs[r])]
                W_hs = FastWeight(st.W_hs.W[r:r + 1]).expand(len(x_cue))
                g = model.mec.jump(model.ca3.grid_input(torch.relu(W_hs.read(x_cue))), cfg.beta_wta)
                ok.append(model.mec.decode(g) == target[r])
            jump.append({"rule": rule, "L": side * side, "acc": float(np.mean(ok))})
    return {"rls": rows, "recall": recall, "jump": jump}


# --- check 4: blank detection --------------------------------------------------

def blank_patterns(room: int, rng: np.random.Generator, n_half: int) -> dict:
    """The write patterns of the 11-08 numpy check (room 15): name -> (written (room, room), {category: mask}).
    Index order [x, y]: the tape is a row along x at y = 7."""
    if room != 15:
        raise ValueError("the blank patterns are defined for a 15 x 15 room")

    def dist_to(mask):
        idx = np.argwhere(mask)
        xs, ys = np.meshgrid(np.arange(room), np.arange(room), indexing="ij")
        return (np.abs(xs[..., None] - idx[:, 0]) + np.abs(ys[..., None] - idx[:, 1])).min(-1)

    z = lambda: np.zeros((room, room), bool)
    tape = z()
    tape[1:13, 7] = True
    end, side = z(), z()
    end[[0, 13], 7] = True
    side[1:13, [6, 8]] = True
    gap = tape.copy()
    gap[6, 7] = False
    hole = z()
    hole[6, 7] = True
    block = z()
    block[4:11, 4:11] = True
    half = np.zeros(room * room, bool)
    half[rng.choice(room * room, n_half, replace=False)] = True
    half = half.reshape(room, room)
    return {"tape": (tape, {"end": end, "side": side, "far": dist_to(tape) >= 4}),
            "gap": (gap, {"gap": hole}),
            "block": (block, {"ring": dist_to(block) == 1, "far": dist_to(block) >= 4}),
            "half": (half, {"other": ~half})}


def _P_after(model: HPCModel, Hw: torch.Tensor, mask: torch.Tensor, delta: float) -> FastWeight:
    """W_sh-shaped RLS state after writing the addresses Hw (B, T, N_h) where mask (B, T) (only P matters for nu)."""
    B, T, n_h = Hw.shape
    fw = fwm.empty(B, 1, n_h, "rls", delta, Hw.dtype)
    zero = torch.zeros(B, 1, dtype=Hw.dtype)
    for t in range(T):
        if bool(mask[:, t].any()):
            fw = fwm.write(fw, Hw[:, t], zero, mask[:, t])
    return fw


def _nu(fw: FastWeight, H: torch.Tensor, delta: float) -> torch.Tensor:
    """nu of addresses H (B, n, N_h) under the RLS state of each batch element, (B, n)."""
    xPx = torch.einsum("bni,bij,bnj->bn", H, fw.P, H)
    return delta * xPx / (H * H).sum(-1).clamp(min=1e-12)


def _separation(nu_w: np.ndarray, nu_blank: np.ndarray) -> dict:
    return {"written_max": float(nu_w.max()), "blank_min": float(nu_blank.min()),
            "blank_median": float(np.median(nu_blank)), "separable": bool(nu_blank.min() > nu_w.max())}


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a blank cell's nu > a written cell's nu), ties count half."""
    d = pos[:, None] - neg[None, :]
    return float(np.mean(d > 0) + 0.5 * np.mean(d == 0))


def check_blank(model: HPCModel, prm: V2M0Params, seed: int) -> dict:
    side_len, R = side_of(model), prm.room_side
    rng = np.random.default_rng([seed, 4])
    lo = inside_lower(rng, side_len, R)
    pats = blank_patterns(R, rng, prm.blank_half)
    xs, ys = np.meshgrid(np.arange(R), np.arange(R), indexing="ij")
    local = np.stack([xs.ravel(), ys.ravel()], 1)                         # cell c = x * R + y
    g_room = model.mec.encode(local + lo)
    H_room = model.ca3.address(g_room)
    # offset reads: the model's own soft move, weight r on a unit move, for each of the four directions
    H_off = {}
    for r in prm.blank_offsets:
        hs = []
        for k in UNIT_MOVES:
            p = torch.zeros(len(local), N_MOVES, dtype=g_room.dtype)
            p[:, STAY], p[:, k] = 1 - r, r
            hs.append(model.ca3.address(model.mec.move(g_room, p)))
        H_off[r] = torch.stack(hs)                                         # (4, n_cells, N_h)
    route = snake_2d(R)
    cell_of_step = route[:, 0] * R + route[:, 1]
    out = {"room_lower": lo.tolist(), "exact": {}, "offset": {}, "noise": {}, "maps": {}}
    for delta in prm.blank_deltas:
        dk = f"{delta:g}"
        out["exact"][dk], out["offset"][dk], out["noise"][dk] = {}, {}, {}
        for name, (written, cats) in pats.items():
            w = written.ravel()
            fw = _P_after(model, H_room[None, w], torch.ones(1, int(w.sum()), dtype=torch.bool), delta)
            nu = _nu(fw, H_room[None], delta)[0].numpy()
            out["exact"][dk][name] = {c: _separation(nu[w], nu[m.ravel()]) for c, m in cats.items()}
            if dk == f"{prm.blank_deltas[0]:g}":
                out["maps"][name] = nu.reshape(R, R)
            out["offset"][dk][name] = {}
            for r, H in H_off.items():
                nu_o = _nu(fw.expand(len(UNIT_MOVES)) if fw.batch == 1 else fw, H, delta).numpy()
                worst_w, worst_b = nu_o.max(0), nu_o.min(0)
                out["offset"][dk][name][f"{r:g}"] = {c: _separation(worst_w[w], worst_b[m.ravel()])
                                                     for c, m in cats.items()}
            out["noise"][dk][name] = {}
            for q in prm.blank_noise_q:
                nrng = np.random.default_rng([seed, 4, int(round(q * 1e4)), int(round(-np.log10(delta)))])
                n_tr = prm.blank_noise_trials
                drift = [np.concatenate([np.zeros((1, 2, n_tr), np.int64),
                                         np.cumsum(random_moves(2, (len(route) - 1, n_tr), q, nrng).transpose(1, 0, 2),
                                                   axis=0)]) for _ in range(2)]   # (T, 2, trials) per pass
                internal = [(route[:, :, None] + d + lo[None, :, None]).transpose(2, 0, 1) for d in drift]
                Hw = addresses(model, internal[0].reshape(-1, 2)).view(n_tr, len(route), -1)
                Hr = addresses(model, internal[1].reshape(-1, 2)).view(n_tr, len(route), -1)
                wmask = torch.as_tensor(np.broadcast_to(w[cell_of_step], (n_tr, len(route))).copy())
                nu_n = np.empty((n_tr, R * R))
                nu_n[:, cell_of_step] = _nu(_P_after(model, Hw, wmask, delta), Hr, delta).numpy()
                res = {}
                for c, m in cats.items():
                    mb = m.ravel()
                    res[c] = {"auc": float(np.mean([_auc(nu_n[i, mb], nu_n[i, w]) for i in range(n_tr)])),
                              "separable_frac": float(np.mean([nu_n[i, mb].min() > nu_n[i, w].max()
                                                               for i in range(n_tr)])),
                              "written_median": float(np.median(nu_n[:, w])),
                              "blank_median": float(np.median(nu_n[:, mb]))}
                res["moved_frac"] = float(np.mean([np.any(d[1:] != d[:-1], axis=1).mean() for d in drift]))
                out["noise"][dk][name][f"{q:g}"] = res
    return out


# --- check 5: jumps ------------------------------------------------------------

def scaffold_consistency(model: HPCModel) -> dict:
    """decode(jump(W_gh h(x))) == x over all lattice points; the per-position error |jump - g| (L2)."""
    g = model.mec.encode(model.mec.lattice.all_positions())
    g1 = model.mec.jump(model.ca3.grid_input(model.ca3.address(g)), model.cfg.beta_wta)
    ok = model.mec.decode(g1) == np.arange(len(g))
    err = (g1 - g).norm(dim=1).numpy()
    return {"ok": ok, "frac": float(ok.mean()), "n_bad": int((~ok).sum()), "err_median": float(np.median(err)),
            "err_max": float(err.max())}


def active_sweep(cfg: ModelConfig, seed: int, fractions) -> list[dict]:
    """Phasor only: scaffold self-consistency when theta and W_gh are refit for other CA3 active fractions (same
    offsets and W_hg)."""
    fixed, _ = draw_seed(cfg, seed)
    out = []
    for a in fractions:
        theta, W_gh, _ = phasor_ca3(phasor_code(fixed.lattice.all_positions(), wave_vectors(fixed.periods),
                                                fixed.offsets), fixed.W_hg, a, cfg.phasor_ridge)
        f = PhasorFixed(fixed.periods, fixed.offsets, fixed.side, fixed.W_hg, theta, W_gh)
        m = HPCModel(cfg.replace(phasor_active=a), f, draw_seed(cfg, seed)[1], seed=seed)
        sc = scaffold_consistency(m)
        out.append({"active": a, "frac": sc["frac"], "err_median": sc["err_median"]})
    return out


def check_jumps(model: HPCModel, prm: V2M0Params, seed: int) -> dict:
    cfg = model.cfg
    side_len = side_of(model)
    sc = scaffold_consistency(model)
    phasor = cfg.mec == "phasor"
    rooms = []
    for side in prm.jump_room_sides:
        rng = np.random.default_rng([seed, 5, side])
        lower = inside_lower(rng, side_len, side)
        L = side * side
        objs = _room_objects(rng, cfg.n_items, (1, L), distinct=True)[0]
        st, _ = study(model, [lower], side, objs[None])
        cells = room_routes([lower], side)[0]
        target = flat(model, cells)
        wmoves, wpos = walk_inside(rng, cells, prm.jump_walk, side_len, UNIT_MOVES)
        cmds = np.vstack([np.full((1, L), JUMP), wmoves])
        steps = query(model, st.expand(L), cmds, np.tile(objs, (len(cmds), 1)))
        g_j, n_j = steps[0][0].g, steps[0][0].n.numpy()
        right = model.mec.decode(g_j) == target
        err_j = (g_j - model.mec.encode(cells)).norm(dim=1).numpy()
        g_w = steps[-1][0].g
        err_w = (g_w - model.mec.encode(wpos[-1])).norm(dim=1).numpy()
        walk_right = model.mec.decode(g_w) == flat(model, wpos[-1])
        unbound = np.setdiff1d(np.arange(model.cortex.n_vocab), objs)
        (st_u, _), = query(model, st.expand(len(unbound)), np.full((1, len(unbound)), JUMP), unbound[None])
        row = {"side": side, "L": L, "n_wrong": int((~right).sum()),
               "n_inconsistent_bound": int((~sc["ok"][target]).sum()),
               "wrong_is_inconsistent": bool(np.array_equal(~right, ~sc["ok"][target])),
               "wrong_within_inconsistent": bool(np.all(~sc["ok"][target][~right])),
               "err_jump_median": float(np.median(err_j)), "err_jump_max": float(err_j.max()),
               "err_growth_max": float(np.abs(err_w - err_j).max()),
               "walk_right_given_jump_right": float(walk_right[right].mean()) if right.any() else 0.0,
               "n_target_median": float(np.median(n_j[right])) if right.any() else float("nan"),
               "n_target_max": float(n_j[right].max()) if right.any() else float("nan"),
               "n_unbound_median": float(st_u.n.median()), "n_unbound_min": float(st_u.n.min())}
        if phasor:   # position error over the jumps that landed on their cell; distance from the code manifold over all
            p_est, resid = refine_position(model, g_j, model.mec.lattice.unflatten(model.mec.decode(g_j)))
            pe = np.linalg.norm(p_est - cells, axis=1)
            row.update(pos_err_median=float(np.median(pe[right])) if right.any() else float("nan"),
                       pos_err_max=float(pe[right].max()) if right.any() else float("nan"),
                       off_manifold_median=float(np.median(resid)), off_manifold_max=float(resid.max()),
                       pos_err=pe.tolist(), off_manifold=resid.tolist(), right=right.tolist())
        row.update(n_target=n_j.tolist(), n_unbound=st_u.n.numpy().tolist(), err_jump=err_j.tolist())
        rooms.append(row)
    out = {"scaffold": {k: v for k, v in sc.items() if k != "ok"}, "rooms": rooms}
    if phasor:
        out["active_sweep"] = active_sweep(cfg, seed, prm.jump_active_sweep)
    return out


# --- check 6: gradients --------------------------------------------------------

def _grad_setup(model: HPCModel, prm: V2M0Params, seed: int):
    """As m0_check._grad_setup, with the room inside the square: study a room, then B queries "jump to X_b, then +x";
    the answer is the object one cell to +x."""
    cfg = model.cfg
    side, B = prm.grad_side, prm.grad_batch
    rng = np.random.default_rng([seed, 6])
    lower = inside_lower(rng, side_of(model), side)
    objs = _room_objects(rng, cfg.n_items, (1, side * side), distinct=True)[0]
    st, _ = study(model, [lower], side, objs[None])
    route = room_routes([lower], side)[0] - lower
    cell = {tuple(p): i for i, p in enumerate(route)}
    starts = rng.choice([i for i, p in enumerate(route) if p[0] < side - 1], B, replace=False)
    x = objs[starts]
    answer = np.array([objs[cell[(route[i][0] + 1, route[i][1])]] for i in starts])
    dt = cfg.torch_dtype
    noise = torch.as_tensor(rng.standard_normal((2, B, N_COMMANDS + model.cortex.n_vocab)) * 0.3, dtype=dt)
    s = prm.grad_logit_scale
    cmd = torch.stack([onehot_logits(torch.full((B,), JUMP), N_COMMANDS, s, dt),
                       onehot_logits(torch.full((B,), move_index((1, 0))), N_COMMANDS, s, dt)])
    cue = torch.stack([onehot_logits(torch.as_tensor(x), model.cortex.n_vocab, s, dt),
                       onehot_logits(torch.as_tensor(answer), model.cortex.n_vocab, s, dt)])
    logits = {"cmd0": cmd[0] + noise[0, :, :N_COMMANDS], "cue0": cue[0] + noise[0, :, N_COMMANDS:],
              "cmd1": cmd[1] + noise[1, :, :N_COMMANDS], "cue1": cue[1] + noise[1, :, N_COMMANDS:]}
    return st.expand(B), logits, torch.as_tensor(answer)


def check_gradients(model: HPCModel, prm: V2M0Params, seed: int) -> dict:
    st0, logits0, answer = _grad_setup(model, prm, seed)
    beta = prm.grad_answer_beta
    names = list(logits0)

    def grads(relaxed: bool, readout: str = "x_rec"):
        lg = {k: v.clone().requires_grad_(True) for k, v in logits0.items()}
        model.zero_grad()
        loss, pred = answer_loss(model, st0, lg, answer, beta, relaxed, readout)
        loss.backward()
        return loss.item(), pred, {k: lg[k].grad for k in names}

    _, _, g_relax = grads(relaxed=True)
    eps = prm.grad_fd_eps
    fd_err = {}
    with torch.no_grad():
        for k in names:
            fd = torch.zeros_like(logits0[k])
            for idx in np.ndindex(*logits0[k].shape):
                lp = {kk: v.clone() for kk, v in logits0.items()}
                lm = {kk: v.clone() for kk, v in logits0.items()}
                lp[k][idx] += eps
                lm[k][idx] -= eps
                fd[idx] = (answer_loss(model, st0, lp, answer, beta, True)[0]
                           - answer_loss(model, st0, lm, answer, beta, True)[0]) / (2 * eps)
            scale = max(float(g_relax[k].abs().max()), float(fd.abs().max()), 1e-300)
            err = float((g_relax[k] - fd).abs().max())
            fd_err[k] = {"max_abs_err": err, "max_abs_grad": float(fd.abs().max()), "rel_err": err / scale}
    loss, pred, g_hard = grads(relaxed=False)
    buffers_grad = sorted(n for n, b in model.named_buffers() if b.requires_grad or b.grad is not None)
    _, _, g_shat = grads(relaxed=False, readout="s_hat")
    return {"answer": answer.tolist(), "predicted": pred.tolist(), "loss_hard": loss, "fd": fd_err,
            "hard": {k: {"norm": float(g_hard[k].norm()), "finite": bool(torch.isfinite(g_hard[k]).all())}
                     for k in names},
            "hard_s_hat_readout_norm": {k: float(g_shat[k].norm()) for k in names},
            "parameters": [n for n, _ in model.named_parameters()], "buffers_with_grad": buffers_grad}


# --- all checks ----------------------------------------------------------------

CHECKS = ("path", "fields", "memory", "blank", "jumps", "gradients")


def run_v2_m0(cfg: ModelConfig, prm: V2M0Params, seed: int, checks=None) -> dict:
    torch.set_grad_enabled(True)
    model = make_model(cfg, seed)
    out = {}
    for name in checks or CHECKS:
        if name == "memory":
            out[name] = check_memory(cfg, prm, seed)
        else:
            out[name] = {"path": check_path, "fields": check_fields, "blank": check_blank, "jumps": check_jumps,
                         "gradients": check_gradients}[name](model, prm, seed)
    return out


def evaluate(res: dict, prm: V2M0Params, cfg: ModelConfig, reference: dict) -> dict[str, bool]:
    """Pass / fail of each criterion present in res (one code, one seed)."""
    out = {}
    if "path" in res:
        r = res["path"]
        out["1_path_exact"] = (max(r["real"]["max_err"], r["commanded"]["max_err"]) <= prm.tol_path
                               and r["real"]["decode_acc"] == 1.0 and r["commanded"]["decode_acc"] == 1.0
                               and all(lp["return_err"] <= prm.tol_path for lp in r["loops"]))
        out["1_commanded_equals_real"] = r["real_equals_commanded"]
    if "fields" in res and reference:
        r = res["fields"]["room"]
        out["2_fields_match_reference"] = (
            abs(r["fields_per_active_cell"] - reference["fields_per_cell"]) <= prm.ref_tol_fields
            and abs(r["single_frac"] - reference["single_frac"]) <= prm.ref_tol_single
            and abs(res["fields"]["pv_x"][1] - reference["pv_cos_d1"]) <= prm.ref_tol_pv)
    if "memory" in res:
        out["3_rls_equals_ridge"] = all(max(r["ridge_sh"], r["ridge_hs"]) < prm.tol_ridge for r in res["memory"]["rls"])
    if "blank" in res:
        r = res["blank"]
        r0 = min(prm.blank_offsets)
        for dk in r["exact"]:
            ok = True
            for name, cat in (("tape", "end"), ("gap", "gap")):
                ok &= r["exact"][dk][name][cat]["separable"] and r["offset"][dk][name][f"{r0:g}"][cat]["separable"]
            out[f"4_blank_separable_tape_end_gap_delta_{dk}"] = ok
    if "jumps" in res:
        rows = res["jumps"]["rooms"]
        out["5_all_jumps_land_on_own_cell"] = all(r["n_wrong"] == 0 for r in rows)
        out["5_wrong_only_where_scaffold_inconsistent"] = all(r["wrong_within_inconsistent"] for r in rows)
        out["5_mismatch_zero_at_target"] = all(r["n_target_max"] < prm.tol_n_target for r in rows)
        out["5_walk_after_jump_exact"] = all(r["err_growth_max"] <= prm.tol_walk_growth
                                             and r["walk_right_given_jump_right"] == 1.0 for r in rows)
    if "gradients" in res:
        r = res["gradients"]
        out["6_fd_matches_autograd"] = all(v["rel_err"] < prm.tol_fd for v in r["fd"].values())
        h = r["hard"]
        out["6_grad_reaches_logits"] = (all(h[k]["finite"] for k in h)
                                        and all(h[k]["norm"] > 0 for k in ("cmd0", "cue0", "cmd1"))
                                        and h["cue1"]["norm"] == 0)
        out["6_no_grad_in_buffers"] = not r["buffers_with_grad"] and r["parameters"] == ["exit1.weight"]
        out["6_answer_correct"] = r["predicted"] == r["answer"]
    return out
