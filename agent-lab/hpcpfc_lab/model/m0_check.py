"""M0 checks without training (docs/PLAN.md, 里程碑 M0), on the 2D torus, per seed.

1  numpy match (lab settings: N_s = 3600, +-1 items, the lab's W_pg and items for the seed, a 14 x 14
   room walked as a snake): g, h, s_hat, e and the jump results of the torch model equal the numpy
   hpc/ + ca1.py ones.
     a  the numpy binding (W_sp, W_ps by pseudo-inverse) loaded into torch: forward equality
     b  torch writes the binding itself (online RLS): same jumps and same sign(s_hat), s_hat close
2  online RLS equals the one-shot solution: exactly the ridge solution for the same delta, and the
   pseudo-inverse in the limit delta -> 0 (agent-lab/handoffs/2026-11-01_v11-m0-hpc-torch.md)
3  recall vs number of bindings (snake rooms of growing side, objects drawn with replacement),
   RLS vs Hebbian: address -> object (argmax_j E_j . s_hat), and object -> address (jump) with
   distinct objects
4  jumps through step(): every bound object as a cue jumps to its own address, except at the
   scaffold's non-fixed points (by construction, as T0's A3); the CA1 mismatch is ~0 at the target
5  gradients: an answer loss after "jump to X, then +x" reaches the command and cue logits.
     a  relaxed forward (softmax everywhere): autograd equals central finite differences
     b  hard forward (straight-through): finite, nonzero gradients on the logits that matter,
        exactly zero on the one that cannot matter, none on the buffers
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.ca1 import CA1 as NumpyCA1
from hpcpfc_lab.hpc.episode import EpisodeMemory
from hpcpfc_lab.hpc.path_integration import shift as np_shift
from hpcpfc_lab.hpc.routes import snake_2d, velocities
from hpcpfc_lab.hpc.scaffold import Scaffold
from hpcpfc_lab.hpc.sensory import pinv, random_patterns
from hpcpfc_lab.model import fastweights as fwm
from hpcpfc_lab.model.build import draw_seed, fixed_from_scaffold, hpc_config
from hpcpfc_lab.model.config import ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.fastweights import FastWeight
from hpcpfc_lab.model.mec import JUMP, MOVES, N_COMMANDS, N_MOVES, STAY, move_index
from hpcpfc_lab.model.pfc import IdlePFC, StubPFC, onehot_logits
from hpcpfc_lab.model.step import HPCModel, State, StepInput, step


# --- parameters ----------------------------------------------------------------

@dataclass(frozen=True)
class M0Params:
    """Sizes and tolerances of the M0 checks (see the module docstring).

    lab_*:           check 1; lab_n_walk commanded steps after the jumps, lab_n_outside positions
                     anywhere on the torus for the s_hat comparison
    rls_sides:       check 2 room sides; objects distinct while side**2 <= n_items
    deltas:          check 2 values of rls_delta
    capacity_sides:  check 3 room sides (bindings L = side**2); capacity_rooms rooms per side
    jump_sides:      check 3 room sides of the jump panel (distinct objects)
    jump_check_sides check 4 room sides (distinct objects), at random places; plus one room of side
                     jump_nonfixed_side centered on each non-fixed scaffold point
    grad_*:          check 5: room side, batch, logit scale of the scripted commands, finite-difference
                     step, inverse temperature of the answer readout logits = beta E x_rec
    tol_*:           pass thresholds (see evaluate)
    """

    lab_n_sensory: int = 3600
    lab_env_size: int = 14
    lab_env_lower: tuple[int, int] = (0, 0)
    lab_n_walk: int = 40
    lab_n_outside: int = 200
    rls_sides: tuple[int, ...] = (5, 9, 10, 14)
    deltas: tuple[float, ...] = (1e-2, 1e-4, 1e-6)
    capacity_sides: tuple[int, ...] = (3, 5, 7, 9, 10, 12, 14, 17, 20, 24, 30)
    capacity_rooms: int = 4
    jump_sides: tuple[int, ...] = (3, 5, 7, 9, 10)
    jump_check_sides: tuple[int, ...] = (5, 9, 10)
    jump_nonfixed_side: int = 9
    grad_side: int = 5
    grad_batch: int = 2
    grad_logit_scale: float = 3.0
    grad_fd_eps: float = 1e-6
    grad_answer_beta: float = 10.0
    tol_forward: float = 1e-9
    tol_rls_lab_shat: float = 1e-2
    tol_ridge: float = 1e-8
    tol_pinv: float = 1e-3
    tol_n_target: float = 1e-6
    tol_fd: float = 1e-6

    def __post_init__(self):
        for name in ("lab_env_lower", "rls_sides", "deltas", "capacity_sides", "jump_sides", "jump_check_sides"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


def load_m0_config(path) -> tuple[ModelConfig, M0Params, list[int], dict]:
    raw = load_json(path)
    cfg = model_config_from_dict(raw["model"], source=f"{path}:model")
    fields = {f.name for f in dataclasses.fields(M0Params)}
    kwargs = {k: v for k, v in raw.get("m0", {}).items() if not k.startswith("_")}
    unknown = set(kwargs) - fields
    if unknown:
        raise ValueError(f"unknown m0 keys in {path}: {sorted(unknown)}")
    return cfg, M0Params(**kwargs), list(raw["seeds"]), raw


# --- episodes ------------------------------------------------------------------

def snake_moves(side: int) -> np.ndarray:
    """Move indices of a snake walk: "stay" at the start, then one unit move per room cell."""
    return np.array([STAY] + [move_index(v) for v in velocities(snake_2d(side))])


def room_routes(lowers, side: int) -> np.ndarray:
    """Snake route of every room, (R, side**2, 2)."""
    return np.stack([snake_2d(side, lower) for lower in np.asarray(lowers).reshape(-1, 2)])


@dataclass
class Trace:
    g: torch.Tensor       # (B, T, N_g)
    h: torch.Tensor       # (B, T, N_h)
    s_hat: torch.Tensor   # (B, T, N_s), before the write of that step
    e: torch.Tensor       # (B, T, N_s)


def study(model: HPCModel, lowers, side: int, objects, write: bool = True,
          fast: tuple[FastWeight, FastWeight] | None = None) -> tuple[State, Trace]:
    """Walk a snake through each room (one per batch element), observing objects[b, t] at step t.

    fast replaces the cleared fast weights (e.g. a binding computed elsewhere, with write=False).
    """
    routes = room_routes(lowers, side)
    B, L = routes.shape[:2]
    objects = torch.as_tensor(np.asarray(objects).reshape(B, L), dtype=torch.long)
    st = model.init_state(routes[:, 0])
    if fast is not None:
        st = dataclasses.replace(st, W_sh=fast[0], W_hs=fast[1])
    pfc = IdlePFC(B, model.cortex.n_vocab, model.cfg.torch_dtype)
    rec = {k: [] for k in ("g", "h", "s_hat", "e")}
    for t, mv in enumerate(snake_moves(side)):
        st, out = step(model, pfc, st, StepInput.make(t, B, obs=objects[:, t], move=int(mv), write=write))
        for k, v in (("g", st.g), ("h", st.h), ("s_hat", out.s_hat), ("e", out.e)):
            rec[k].append(v)
    return st, Trace(**{k: torch.stack(v, dim=1) for k, v in rec.items()})


def flat_routes(model: HPCModel, routes: np.ndarray) -> np.ndarray:
    return model.mec.grid.flatten(routes.reshape(-1, 2)).reshape(routes.shape[:2])


def scaffold_fixed_points(model: HPCModel) -> np.ndarray:
    """Boolean per flat position: g is a fixed point of g -> h -> WTA(W_gh h)."""
    g = model.mec.encode(model.mec.grid.all_positions())
    g1 = model.mec.wta(model.ca3.grid_input(model.ca3.address(g)), model.cfg.beta_wta)
    return torch.all(g1 == g, dim=1).numpy()


def query(model: HPCModel, st: State, cmds, cues) -> list[tuple[State, object]]:
    """Run the scripted query steps cmds[t] (B,), cues[t] (B,) from st (no observations, no writes)."""
    cmds = torch.as_tensor(np.asarray(cmds), dtype=torch.long)
    cues = torch.as_tensor(np.asarray(cues), dtype=torch.long)
    dt = model.cfg.torch_dtype
    pfc = StubPFC(onehot_logits(cmds, N_COMMANDS, dtype=dt), onehot_logits(cues, model.cortex.n_vocab, dtype=dt))
    B = cmds.shape[1]
    out = []
    for t in range(cmds.shape[0]):
        st, o = step(model, pfc, st, StepInput.make(t, B))
        out.append((st, o))
    return out


def _maxabs(a, b) -> float:
    a = a.detach().numpy() if torch.is_tensor(a) else np.asarray(a)
    b = b.detach().numpy() if torch.is_tensor(b) else np.asarray(b)
    return float(np.max(np.abs(a - b)))


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# --- check 1: numpy match ------------------------------------------------------

def check_numpy_match(cfg: ModelConfig, prm: M0Params, seed: int) -> dict:
    """Torch vs numpy hpc/ with the lab settings: same W_pg and items for the seed (T0 / CA1 order)."""
    ns = prm.lab_n_sensory
    lab = cfg.replace(n_s=ns)
    rng = np.random.default_rng(seed)
    sc = Scaffold.from_config(hpc_config(lab, n_sensory=ns), rng)
    sc.train_hebbian(sc.grid.all_positions())
    sbook = random_patterns(ns, sc.grid.n_pos, rng)
    grid = sc.grid
    side, lower = prm.lab_env_size, prm.lab_env_lower
    route = snake_2d(side, lower)
    L = len(route)
    items = sbook[:, grid.flatten(route)]                      # (Ns, L); item i bound at route[i]
    mem = EpisodeMemory.encode_walk(sc, route[0], velocities(route), items)
    ca1 = NumpyCA1.from_memory(mem)
    model = HPCModel(lab, fixed_from_scaffold(lab, sc), items.T.copy(), seed=seed)
    dt = lab.torch_dtype
    objs = np.arange(L)[None]
    rec = mem.recall(items, n_iter=1)                         # numpy jump from every bound item
    walk_rng = np.random.default_rng([seed, 1])
    walk = walk_rng.integers(0, N_MOVES, (prm.lab_n_walk, L))
    outside = walk_rng.integers(0, grid.side, (prm.lab_n_outside, 2))
    g_out = model.mec.encode(outside)
    s_out_np = ca1.predict(grid.encode(outside))

    def queries(st_end: State) -> dict:
        """Jump from every bound item, then the commanded walk; max deviation from numpy."""
        steps = query(model, st_end.expand(L), np.vstack([np.full((1, L), JUMP), walk]),
                      np.tile(np.arange(L), (1 + prm.lab_n_walk, 1)))
        st_j = steps[0][0]
        d = {"jump_same": int(np.sum(model.mec.decode(st_j.g) == rec["flat"])),
             "jump_g": _maxabs(st_j.g, rec["g"].T)}
        g_np = rec["g"]
        dev = {"g": 0.0, "h": 0.0, "s_hat": 0.0, "e": 0.0}
        for t, (st_t, out_t) in enumerate(steps):
            if t > 0:
                g_next = np.empty_like(g_np)
                for k, v in enumerate(MOVES):
                    cols = walk[t - 1] == k
                    g_next[:, cols] = np_shift(grid, g_np[:, cols], v)
                g_np = g_next
            c = ca1.compare(g_np, items)
            dev["g"] = max(dev["g"], _maxabs(st_t.g, g_np.T))
            dev["h"] = max(dev["h"], _maxabs(st_t.h, sc.place(g_np).T))
            dev["s_hat"] = max(dev["s_hat"], _maxabs(out_t.s_hat, c["s_hat"].T))
            dev["e"] = max(dev["e"], _maxabs(out_t.e, c["e"].T))
        d.update({f"walk_{k}": v for k, v in dev.items()})
        return d

    # a: the numpy binding loaded into torch (no writes)
    t = lambda a: torch.as_tensor(a, dtype=dt)[None]
    fast = (FastWeight(t(mem.binding.W_sp)), FastWeight(t(mem.binding.W_ps)))
    st_a, tr = study(model, [lower], side, objs, write=False, fast=fast)
    c_route = ca1.compare(mem.g_route, items)
    a = {"route_g": _maxabs(tr.g[0], mem.g_route.T), "route_h": _maxabs(tr.h[0], mem.p_route.T),
         "route_s_hat": _maxabs(tr.s_hat[0], c_route["s_hat"].T), "route_e": _maxabs(tr.e[0], c_route["e"].T),
         "outside_s_hat": _maxabs(model.recall_at(st_a, g_out), s_out_np.T), **queries(st_a)}

    # b: torch writes the binding itself (online RLS, delta = cfg.rls_delta)
    st_b, _ = study(model, [lower], side, objs, write=True)
    s_b = model.recall_at(st_b, model.mec.encode(route))
    s_np = ca1.predict(mem.g_route)
    q = queries(st_b)
    b = {"bound_s_hat": _maxabs(s_b, s_np.T),
         "bound_sign_same": int(np.sum(np.all(np.sign(s_b.numpy()) == np.sign(s_np.T), axis=1))),
         "outside_s_hat": _maxabs(model.recall_at(st_b, g_out), s_out_np.T),
         "jump_same": q["jump_same"], "jump_g": q["jump_g"], "walk_s_hat": q["walk_s_hat"]}
    return {"n_bound": L, "n_sensory": ns, "numpy_jump_correct": int(np.sum(rec["route_idx"] == np.arange(L))),
            "a_numpy_binding": a, "b_rls": b}


# --- check 2: RLS equals the one-shot solution ---------------------------------

def _room_objects(rng: np.random.Generator, n_items: int, shape, distinct: bool) -> np.ndarray:
    R, L = shape
    if distinct:
        return np.stack([rng.permutation(n_items)[:L] for _ in range(R)])
    return rng.integers(0, n_items, (R, L))


def check_rls(cfg: ModelConfig, prm: M0Params, seed: int) -> dict:
    fixed, E = draw_seed(cfg, seed)
    side_len = fixed.grid.side
    rows = []
    for side in prm.rls_sides:
        rng = np.random.default_rng([seed, 2, side])
        L = side * side
        distinct = L <= cfg.n_items
        lower = rng.integers(0, side_len, 2)
        objs = _room_objects(rng, cfg.n_items, (1, L), distinct)
        for delta in prm.deltas:
            model = HPCModel(cfg.replace(write_rule="rls", rls_delta=delta), fixed, E, seed=seed)
            st, tr = study(model, [lower], side, objs)
            H = tr.h[0].T                                          # (N_h, L)
            S = model.cortex.E[torch.as_tensor(objs[0])].T         # (N_s, L)
            W_sh, W_hs = st.W_sh.W[0], st.W_hs.W[0]
            Hn, Sn = H.numpy(), S.numpy()
            rows.append({
                "side": side, "L": L, "distinct": distinct, "delta": delta,
                "rank_H": int(np.linalg.matrix_rank(Hn)), "rank_S": int(np.linalg.matrix_rank(Sn)),
                "ridge_sh": _rel(W_sh.numpy(), fwm.ridge(H, S, delta).numpy()),
                "ridge_hs": _rel(W_hs.numpy(), fwm.ridge(S, H, delta).numpy()),
                "pinv_sh": _rel(W_sh.numpy(), Sn @ pinv(Hn, "rank")),
                "pinv_hs": _rel(W_hs.numpy(), Hn @ pinv(Sn, "rank")),
                "recall_sh": float(np.max(np.abs(W_sh.numpy() @ Hn - Sn))),
                "recall_hs": _rel(W_hs.numpy() @ Sn, Hn),
            })
    return {"rows": rows}


# --- check 3: recall vs number of bindings -------------------------------------

def check_capacity(cfg: ModelConfig, prm: M0Params, seed: int) -> dict:
    fixed, E = draw_seed(cfg, seed)
    side_len = fixed.grid.side
    R = prm.capacity_rooms
    recall, jump = [], []
    for rule in ("rls", "hebb"):
        model = HPCModel(cfg.replace(write_rule=rule), fixed, E, seed=seed)
        for side in prm.capacity_sides:
            rng = np.random.default_rng([seed, 3, side])           # the same rooms for both rules
            lowers = rng.integers(0, side_len, (R, 2))
            objs = _room_objects(rng, cfg.n_items, (R, side * side), distinct=False)
            st, _ = study(model, lowers, side, objs)
            H = model.ca3.address(model.mec.encode(room_routes(lowers, side).reshape(-1, 2)))
            s_hat = torch.matmul(st.W_sh.W, H.view(R, side * side, -1).transpose(1, 2)).transpose(1, 2)
            pred = model.cortex.nearest(s_hat).numpy()
            target = model.cortex.E[torch.as_tensor(objs)]
            n = ((target - s_hat) ** 2).sum(-1) / model.n_s
            recall.append({"rule": rule, "side": side, "L": side * side,
                           "acc": float(np.mean(pred == objs)),
                           "acc_rooms": np.mean(pred == objs, axis=1).tolist(),
                           "n_bound_median": float(n.median())})
        for side in prm.jump_sides:
            rng = np.random.default_rng([seed, 3, 1000 + side])
            lowers = rng.integers(0, side_len, (R, 2))
            objs = _room_objects(rng, cfg.n_items, (R, side * side), distinct=True)
            st, _ = study(model, lowers, side, objs)
            target = flat_routes(model, room_routes(lowers, side))
            ok = []
            for r in range(R):
                x_cue = model.cortex.E[torch.as_tensor(objs[r])]
                W_hs = FastWeight(st.W_hs.W[r:r + 1]).expand(len(x_cue))
                g = model.mec.wta(model.ca3.grid_input(torch.relu(W_hs.read(x_cue))), cfg.beta_wta)
                ok.append(model.mec.decode(g) == target[r])
            ok = np.stack(ok)
            jump.append({"rule": rule, "side": side, "L": side * side, "acc": float(ok.mean()),
                         "acc_rooms": ok.mean(axis=1).tolist()})
    return {"recall": recall, "jump": jump}


# --- check 4: jumps through step() ---------------------------------------------

def check_jumps(cfg: ModelConfig, prm: M0Params, seed: int) -> dict:
    fixed, E = draw_seed(cfg, seed)
    model = HPCModel(cfg, fixed, E, seed=seed)
    fixed_pts = scaffold_fixed_points(model)
    grid = fixed.grid
    rooms = []
    for side in prm.jump_check_sides:
        rng = np.random.default_rng([seed, 4, side])
        rooms.append((side, rng.integers(0, grid.side, 2), rng, "random"))
    # a room centered on each non-fixed point, so that the criterion is not met trivially
    for f in np.flatnonzero(~fixed_pts):
        side = prm.jump_nonfixed_side
        rng = np.random.default_rng([seed, 4, 1000 + int(f)])
        rooms.append((side, grid.unflatten([f])[0] - side // 2, rng, f"centered on non-fixed {int(f)}"))
    rows = []
    for side, lower, rng, kind in rooms:
        L = side * side
        objs = _room_objects(rng, cfg.n_items, (1, L), distinct=True)[0]
        st, _ = study(model, [lower], side, objs[None])
        target = flat_routes(model, room_routes([lower], side))[0]
        (st_j, _), = query(model, st.expand(L), np.full((1, L), JUMP), objs[None])
        wrong = model.mec.decode(st_j.g) != target
        nonfixed = ~fixed_pts[target]
        unbound = np.setdiff1d(np.arange(model.cortex.n_vocab), objs)
        (st_u, _), = query(model, st.expand(len(unbound)), np.full((1, len(unbound)), JUMP), unbound[None])
        n = st_j.n.numpy()
        rows.append({"room": kind, "side": side, "L": L, "n_wrong": int(wrong.sum()),
                     "n_nonfixed_bound": int(nonfixed.sum()),
                     "wrong_is_nonfixed": bool(np.array_equal(wrong, nonfixed)),
                     "n_target_max": float(n[~wrong].max()), "n_target_median": float(np.median(n[~wrong])),
                     "n_unbound_min": float(st_u.n.min()), "n_unbound_median": float(st_u.n.median()),
                     "n_unbound": int(len(unbound))})
    return {"n_nonfixed_torus": int((~fixed_pts).sum()), "rows": rows}


# --- check 5: gradients --------------------------------------------------------

def _grad_setup(cfg: ModelConfig, prm: M0Params, seed: int, model: HPCModel | None = None):
    """Study one room, then B queries "jump to X_b, then +x"; the answer is the object one cell to +x."""
    if model is None:
        fixed, E = draw_seed(cfg, seed)
        model = HPCModel(cfg, fixed, E, seed=seed)
    side, B = prm.grad_side, prm.grad_batch
    rng = np.random.default_rng([seed, 5])
    lower = rng.integers(0, model.mec.grid.side, 2)
    objs = _room_objects(rng, cfg.n_items, (1, side * side), distinct=True)[0]
    st, _ = study(model, [lower], side, objs[None])
    route = room_routes([lower], side)[0] - lower                  # room coordinates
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
    return model, st.expand(B), logits, torch.as_tensor(answer)


def answer_loss(model: HPCModel, st0: State, logits: dict, answer: torch.Tensor, beta: float,
                relaxed: bool, readout: str = "x_rec") -> tuple[torch.Tensor, torch.Tensor]:
    """Two query steps from st0, then cross-entropy of beta E x against the answer, with x = x_rec
    (the model's exit 2) or s_hat (before clean; a comparison only). Also returns the predicted answers."""
    pfc = StubPFC(torch.stack([logits["cmd0"], logits["cmd1"]]), torch.stack([logits["cue0"], logits["cue1"]]))
    st = st0
    B = answer.shape[0]
    for t in range(2):
        st, out = step(model, pfc, st, StepInput.make(t, B), relaxed=relaxed)
    x = st.x_rec if readout == "x_rec" else out.s_hat
    y = beta * x @ model.cortex.E.T
    return torch.nn.functional.cross_entropy(y, answer), torch.argmax(y, dim=-1)


def check_gradients(cfg: ModelConfig, prm: M0Params, seed: int) -> dict:
    model, st0, logits0, answer = _grad_setup(cfg, prm, seed)
    beta = prm.grad_answer_beta
    names = list(logits0)

    def grads(relaxed: bool, readout: str = "x_rec"):
        lg = {k: v.clone().requires_grad_(True) for k, v in logits0.items()}
        loss, pred = answer_loss(model, st0, lg, answer, beta, relaxed, readout)
        loss.backward()
        return loss.item(), pred, {k: lg[k].grad for k in names}

    # a: relaxed forward, autograd vs central finite differences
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
            fd_err[k] = {"max_abs_err": _maxabs(g_relax[k], fd), "max_abs_grad": float(fd.abs().max()),
                         "rel_err": _maxabs(g_relax[k], fd) / scale}

    # b: hard forward with straight-through gradients
    model.zero_grad()
    loss, pred, g_hard = grads(relaxed=False)
    buffers_grad = {name: b.requires_grad or b.grad is not None for name, b in model.named_buffers()}
    hard = {k: {"norm": float(g_hard[k].norm()), "finite": bool(torch.isfinite(g_hard[k]).all())} for k in names}
    # the same read from s_hat instead of x_rec = clean(s_hat): how much clean() shrinks the gradient
    _, _, g_shat = grads(relaxed=False, readout="s_hat")
    hard_s_hat = {k: float(g_shat[k].norm()) for k in names}

    # the same with raw jump inputs (wta_scale "none"): how much of the cue gradient survives
    raw_model = HPCModel(cfg.replace(wta_scale="none"), *draw_seed(cfg.replace(wta_scale="none"), seed), seed=seed)
    raw_model, st_raw, lg_raw, ans_raw = _grad_setup(cfg, prm, seed, model=raw_model)
    lg = {k: v.clone().requires_grad_(True) for k, v in lg_raw.items()}
    answer_loss(raw_model, st_raw, lg, ans_raw, beta, False)[0].backward()
    return {"answer": answer.tolist(), "predicted": pred.tolist(), "loss_hard": loss,
            "fd": fd_err, "hard": hard, "hard_s_hat_readout_norm": hard_s_hat,
            "parameters": [n for n, _ in model.named_parameters()],
            "exit1_grad_norm": float(model.exit1.weight.grad.norm()) if model.exit1.weight.grad is not None else 0.0,
            "buffers_with_grad": sorted(n for n, v in buffers_grad.items() if v),
            "buffer_names": sorted(n for n, _ in model.named_buffers()),
            "raw_wta_cue0_norm": float(lg["cue0"].grad.norm())}


# --- all checks ----------------------------------------------------------------

CHECKS = {"numpy_match": check_numpy_match, "rls": check_rls, "capacity": check_capacity,
          "jumps": check_jumps, "gradients": check_gradients}


def run_m0(cfg: ModelConfig, prm: M0Params, seed: int, checks=None) -> dict:
    torch.set_grad_enabled(True)
    return {name: CHECKS[name](cfg, prm, seed) for name in (checks or CHECKS)}


def evaluate(res: dict, prm: M0Params) -> dict[str, bool]:
    """Pass / fail of each check present in res (one seed)."""
    out = {}
    if "numpy_match" in res:
        r = res["numpy_match"]
        a, b, L = r["a_numpy_binding"], r["b_rls"], r["n_bound"]
        out["1a_forward_equal"] = (a["route_g"] == 0 and a["jump_g"] == 0 and a["walk_g"] == 0 and a["jump_same"] == L
                                   and max(a[k] for k in ("route_h", "route_s_hat", "route_e", "outside_s_hat",
                                                          "walk_h", "walk_s_hat", "walk_e")) < prm.tol_forward)
        out["1b_rls_same_results"] = (b["jump_same"] == L and b["jump_g"] == 0 and b["bound_sign_same"] == L
                                      and b["bound_s_hat"] < prm.tol_rls_lab_shat)
    if "rls" in res:
        rows = res["rls"]["rows"]
        out["2_rls_equals_ridge"] = all(max(r["ridge_sh"], r["ridge_hs"]) < prm.tol_ridge for r in rows)
        dmin = min(prm.deltas)
        ok = True
        for side in {r["side"] for r in rows}:
            rs = sorted((r for r in rows if r["side"] == side), key=lambda r: -r["delta"])
            for key in ("pinv_sh", "pinv_hs"):
                errs = [r[key] for r in rs]
                ok &= all(e1 < e0 for e0, e1 in zip(errs, errs[1:]))
                ok &= [r for r in rs if r["delta"] == dmin][0][key] < prm.tol_pinv
        out["2_rls_to_pinv_as_delta_to_0"] = ok
    if "capacity" in res:
        rec = res["capacity"]["recall"]
        out["3_rls_exact_while_L_le_N_h"] = all(r["acc"] == 1.0 for r in rec if r["rule"] == "rls" and r["L"] <= 400)
    if "jumps" in res:
        rows = res["jumps"]["rows"]
        out["4_jump_errors_are_nonfixed_points"] = all(r["wrong_is_nonfixed"] for r in rows)
        out["4_mismatch_zero_at_target"] = all(r["n_target_max"] < prm.tol_n_target for r in rows)
    if "gradients" in res:
        r = res["gradients"]
        out["5a_fd_matches_autograd"] = all(v["rel_err"] < prm.tol_fd for v in r["fd"].values())
        h = r["hard"]
        out["5b_grad_reaches_logits"] = (all(h[k]["finite"] for k in h)
                                         and all(h[k]["norm"] > 0 for k in ("cmd0", "cue0", "cmd1"))
                                         and h["cue1"]["norm"] == 0)
        out["5b_no_grad_in_buffers"] = not r["buffers_with_grad"] and r["parameters"] == ["exit1.weight"]
        out["5_answer_correct"] = r["predicted"] == r["answer"]
    return out
