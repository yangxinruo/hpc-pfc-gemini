"""Two-environment Stage B spatial tasks (B1, B3, B4) on the sparse landmark lattice (v3.5 exit1_source='ca3').

Extends tasks.route_space (v3-M4) to two-environment episodes (study 1 in E1 along R1, study 2 in E2 along R2 with
R2[0] == R1[-1], then delay and query in e_q in {E1, E2}). Because exit 1 reads CA3 h directly (without CA1 gains),
r = P_r h is identical across environments and supports both same-environment and cross-environment spatial reasoning:

    same_env   X (and Y for B3, B4) are objects of e_q (may sit on own_only or shared sites).
    cross_env  B1: X is an object of e_other sitting on an other_only (non-shared) site.
               B3, B4: one of (X, Y) is an object of e_q (own_only or shared) and the other is an object of e_other
               sitting on an other_only (non-shared) site (balanced 50/50 between X-in-own and Y-in-own).
    mixed      50/50 mixture of same_env and cross_env (falls back to same_env under overlap='reverse', where all
               object sites are shared).

Under fixed query env = e_q, restricting e_other query items to other_only sites guarantees that after JUMP(item) lands
on the site (via reverse_rls), position readout in e_q retrieves the carryover pattern (~rho * item, blank < 0.5), so
SpaceOracle and zero-shot v3-M4 checkpoints can verify arrival cleanly while reading CA3's invariant r.

Unified dual-environment token (TOKEN_DIM_DUAL = 18):
    [phase 3 | route rules 6 | k / k_scale 1 | d 4 | space rules 3 (B1, B3, B4) | scope 1]
The first 17 entries match TOKEN_DIM_SPACE (v3-M4) bit-for-bit; entry 17 is scope (always 0 = 'any' for B1, B3, B4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.model.step import StepInput
from hpcpfc_lab.tasks.mixed import episode_embeddings
from hpcpfc_lab.tasks.route import PHASES, TOKEN_DIM, RouteParams, _move_of, carried_walk
from hpcpfc_lab.tasks.route_context import (
    SITE_CLASSES,
    TOKEN_DIM_CONTEXT,
    ContextParams,
    _draw_env_pairs,
    _draw_two_env_objects,
    classify_site,
    draw_route_pair,
    site_maps,
)
from hpcpfc_lab.tasks.route_cue import mask_cue
from hpcpfc_lab.tasks.route_space import (
    ME_RULES,
    N_SHOWN,
    ORACLE_STEPS,
    SPACE_RULES,
    TOKEN_DIM_SPACE,
    SpaceParams,
    answer_offsets,
    direction_of,
    disp_max,
    manhattan,
)
from hpcpfc_lab.tasks.train import trainable

PAIRINGS = ("same_env", "cross_env", "mixed")
DUAL_SCOPE_INDEX = TOKEN_DIM_SPACE
TOKEN_DIM_DUAL = TOKEN_DIM_SPACE + 1

assert TOKEN_DIM_DUAL == 18


def to_dual_token(token: np.ndarray) -> np.ndarray:
    """Convert a (T, B, 14 / 15 / 17 / 18) token array to the unified TOKEN_DIM_DUAL = 18 layout:
    [TOKEN_DIM (14) | SPACE_RULES (3) | scope (1)].
    """
    d = token.shape[-1]
    if d == TOKEN_DIM_DUAL:
        return token
    out = np.zeros((*token.shape[:-1], TOKEN_DIM_DUAL), dtype=token.dtype)
    if d == TOKEN_DIM:
        out[..., :TOKEN_DIM] = token
    elif d == TOKEN_DIM_CONTEXT:
        out[..., :TOKEN_DIM] = token[..., :TOKEN_DIM]
        out[..., DUAL_SCOPE_INDEX] = token[..., TOKEN_DIM]
    elif d == TOKEN_DIM_SPACE:
        out[..., :TOKEN_DIM_SPACE] = token
    else:
        raise ValueError(f"unsupported token dim {d}; expected one of 14, 15, 17, 18")
    return out


def load_dual_widened(path: Path, model, pfc) -> dict:
    """Losslessly load a v3-M3 (tok 14), Stage II-2a (tok 15), or v3-M4 (tok 17) checkpoint into a GRUPFC with
    TOKEN_DIM_DUAL = 18 (or 15 / 17) and optional blank_strict, zero-initializing any newly added input columns.
    """
    ck = torch.load(path, weights_only=False)
    old = ck["params"]
    params = dict(trainable(model, pfc))
    cfg = model.cfg
    base_non_tok = (
        2 * cfg.d_read + cfg.d_r
        + (1 + int(cfg.blank_to_pfc) + (4 if cfg.heading == "landmark" else 0))
    )
    new_tok = pfc.token_dim
    info = {"path": str(path), "step": int(ck["step"]), "copied": [], "widened": [],
            "skipped": sorted(set(old) - set(params)), "new": sorted(set(params) - set(old))}
    with torch.no_grad():
        for name, value in old.items():
            if name not in params:
                continue
            p = params[name]
            if p.shape == value.shape:
                p.copy_(value)
                info["copied"].append(name)
            elif name == "pfc.gru.weight_ih" and p.shape[0] == value.shape[0]:
                old_in = value.shape[1]
                # Deduce old token_dim and whether old checkpoint had blank_strict
                old_tok = None
                old_has_bs = False
                for bs_flag in (False, True):
                    cand = old_in - (base_non_tok + int(bs_flag))
                    if cand in (TOKEN_DIM, TOKEN_DIM_CONTEXT, TOKEN_DIM_SPACE, TOKEN_DIM_DUAL):
                        old_tok = cand
                        old_has_bs = bs_flag
                        break
                if old_tok is None:
                    raise ValueError(f"{path}: unexpected weight_ih input dim {old_in} (base_non_tok={base_non_tok})")
                p.zero_()
                # Map token columns cleanly between layouts
                p[:, :TOKEN_DIM] = value[:, :TOKEN_DIM]
                if old_tok == TOKEN_DIM_CONTEXT:
                    if new_tok == TOKEN_DIM_CONTEXT:
                        p[:, TOKEN_DIM] = value[:, TOKEN_DIM]
                    elif new_tok == TOKEN_DIM_DUAL:
                        p[:, DUAL_SCOPE_INDEX] = value[:, TOKEN_DIM]
                elif old_tok == TOKEN_DIM_SPACE:
                    if new_tok >= TOKEN_DIM_SPACE:
                        p[:, TOKEN_DIM:TOKEN_DIM_SPACE] = value[:, TOKEN_DIM:TOKEN_DIM_SPACE]
                elif old_tok == TOKEN_DIM_DUAL:
                    if new_tok == TOKEN_DIM_DUAL:
                        p[:, TOKEN_DIM:TOKEN_DIM_DUAL] = value[:, TOKEN_DIM:TOKEN_DIM_DUAL]
                # Copy shared HPC readout columns
                p[:, new_tok:new_tok + base_non_tok] = value[:, old_tok:old_tok + base_non_tok]
                if old_has_bs and cfg.blank_strict:
                    p[:, new_tok + base_non_tok] = value[:, old_tok + base_non_tok]
                info["widened"].append(name)
            else:
                raise ValueError(f"{path}: {name} shape {tuple(value.shape)} incompatible with {tuple(p.shape)}")
    return info


@dataclass
class ContextSpaceBatch:
    """B two-environment episodes of one (rule in B1/B3/B4, L, delay, pairing). Compatible with SpaceOracle,
    route_space_oracle.run_and_score, route_space.score, and route_rollout.rollout."""

    rule: str
    L: int
    D: int
    segments: int
    n_items: int
    prm: RouteParams
    ctx_prm: ContextParams
    cols: tuple
    route1: np.ndarray          # (B, L + 2, 2)
    route2: np.ndarray          # (B, L + 2, 2)
    tokens1: np.ndarray         # (B, L + 2)
    tokens2: np.ndarray         # (B, L + 2)
    env_pair: np.ndarray        # (B, 2) [E1, E2]
    env_q: np.ndarray           # (B,) queried environment id
    query_is_e2: np.ndarray     # (B,) bool
    walk: np.ndarray            # (B, segments + 1, 2) carried walk from R2[-1]
    x_item: np.ndarray          # (B,) queried item X id
    y_item: np.ndarray          # (B,) queried item Y id (-1 for B1)
    x_site: np.ndarray          # (B, 2) site index of X
    y_site: np.ndarray          # (B, 2) site index of Y (-1 for B1)
    x_in_own: np.ndarray        # (B,) bool: whether X belongs to e_q
    y_in_own: np.ndarray        # (B,) bool: whether Y belongs to e_q (True for B1)
    cross_env: np.ndarray       # (B,) bool: whether episode is cross-env
    x_site_class: np.ndarray    # (B,) int64 index into SITE_CLASSES
    y_site_class: np.ndarray    # (B,) int64 index into SITE_CLASSES (-1 for B1)
    me_site_class: np.ndarray   # (B,) int64 index into SITE_CLASSES
    me_slot: np.ndarray         # (B,) slot in own route if on own route, else -1
    disp: np.ndarray            # (B, 2) in sites; B1, B3: X - me; B4: X - Y
    disp_y: np.ndarray          # (B, 2) B3: Y - me; else 0
    shortcut: np.ndarray        # (B,) bool (always False for cross_env)
    n_redraws: np.ndarray       # (B,) int64
    answers: np.ndarray         # (B, 2) answer classes (answer_offsets); col 1 is B1 dy, -1 otherwise
    T_q: int
    obs: np.ndarray             # (T, B)
    move: np.ndarray            # (T, B)
    write: np.ndarray           # (T, B) bool
    env: np.ndarray             # (T, B) int64
    token: np.ndarray           # (T, B, TOKEN_DIM_DUAL)
    n_from_set: int
    E: np.ndarray | None = None
    _E_tensor: torch.Tensor | None = field(default=None, repr=False)

    is_space: bool = True

    @property
    def oracle_cls(self):
        from hpcpfc_lab.tasks.route_space_oracle import SpaceOracle
        return SpaceOracle

    @property
    def B(self) -> int:
        return self.route1.shape[0]

    @property
    def n_study1(self) -> int:
        return 1 + self.prm.site_gap * (self.L + 1)

    @property
    def n_study(self) -> int:
        return 2 * self.n_study1

    @property
    def t_query(self) -> int:
        return self.n_study + self.D

    @property
    def n_show(self) -> int:
        return N_SHOWN[self.rule]

    @property
    def t_act(self) -> int:
        return self.t_query + self.n_show

    @property
    def T(self) -> int:
        return self.t_query + self.T_q

    @property
    def start(self) -> np.ndarray:
        return self.prm.cells(self.route1[:, 0])

    @property
    def me(self) -> np.ndarray:
        return self.prm.cells(self.walk[:, -1])

    def visit_cells(self) -> np.ndarray:
        """(B, n, 2) cells whose r PFC reads under SpaceOracle: [me, X] (B1) or [me, X, Y] (B3, B4)."""
        cells = [self.me, self.prm.cells(self.x_site)]
        if self.rule != "B1":
            cells.append(self.prm.cells(self.y_site))
        return np.stack(cells, axis=1)

    def E_tensor(self, dtype=torch.float64, device=None) -> torch.Tensor | None:
        if self.E is None:
            return None
        if self._E_tensor is None or self._E_tensor.dtype != dtype:
            self._E_tensor = torch.as_tensor(self.E, dtype=dtype, device=device)
        return self._E_tensor

    def step_input(self, t: int, dtype=torch.float64, device=None) -> StepInput:
        def ten(a, dt):
            return torch.as_tensor(a, dtype=dt, device=device)
        return StepInput(
            t, ten(self.obs[t], torch.long), ten(self.move[t], torch.long), ten(self.write[t], torch.bool),
            ten(self.token[t], dtype), torch.full((self.B,), t >= self.t_query, dtype=torch.bool, device=device),
            self.E_tensor(dtype, device), env=ten(self.env[t], torch.long),
        )


def _walk_from(rng: np.random.Generator, ends: np.ndarray, segments: int, cols: tuple, n_rows: int) -> np.ndarray:
    if segments == 0:
        return ends[:, None, :].copy()
    return carried_walk(rng, ends, segments, cols, n_rows)


def make_context_space_batch(
    rule: str, L: int, delay: int, B: int, rng: np.random.Generator, n_items: int,
    rp: RouteParams, sp: SpaceParams = SpaceParams(), ctx_prm: ContextParams = ContextParams(),
    region: str = "train", items: str = "train", env_set: str = "train", pairing: str = "mixed",
    E: np.ndarray | None = None, extra_slack: int = 0, token_dim: int = TOKEN_DIM_DUAL,
) -> ContextSpaceBatch:
    """Generate B two-environment episodes of `rule` in ('B1', 'B3', 'B4') under `pairing` in PAIRINGS.

    token_dim: TOKEN_DIM_DUAL (18, default) or TOKEN_DIM_SPACE (17, for direct zero-shot v3-M4 evaluation).
    """
    if rule not in SPACE_RULES:
        raise ValueError(f"unknown space rule {rule!r}; expected one of {SPACE_RULES}")
    if pairing not in PAIRINGS:
        raise ValueError(f"unknown pairing {pairing!r}; expected one of {PAIRINGS}")
    if pairing == "cross_env" and ctx_prm.overlap == "reverse":
        raise ValueError("pairing='cross_env' is impossible under overlap='reverse' (all object sites are shared)")
    if L < (1 if rule == "B1" else 2):
        raise ValueError(f"{rule} needs L >= {1 if rule == 'B1' else 2} objects")
    if delay < 0:
        raise ValueError("delay >= 0")
    if token_dim not in (TOKEN_DIM_SPACE, TOKEN_DIM_DUAL):
        raise ValueError(f"token_dim must be {TOKEN_DIM_SPACE} or {TOKEN_DIM_DUAL}, got {token_dim}")

    cols = rp.regions[region]
    item_set = rp.item_sets[items]
    env_range = ctx_prm.env_sets[env_set]
    gap, n_rows = rp.site_gap, rp.n_sites
    sp_tok = special_tokens(n_items)
    off = answer_offsets(n_items, rp)
    mx, my = disp_max(rp)

    env_pair = _draw_env_pairs(rng, B, env_range)
    query_is_e2 = rng.random(B) < 0.5
    env_q = np.where(query_is_e2, env_pair[:, 1], env_pair[:, 0]).astype(np.int64)

    obj1, obj2, n_from_set = _draw_two_env_objects(rng, B, L, item_set, n_items, ctx_prm.shared_items)
    begin_col = np.full((B, 1), sp_tok["BEGIN"], dtype=np.int64)
    end_col = np.full((B, 1), sp_tok["END"], dtype=np.int64)
    tokens1 = np.concatenate([begin_col, obj1, end_col], axis=1)
    tokens2 = np.concatenate([begin_col, obj2, end_col], axis=1)

    segments = int(delay) if rule in ME_RULES else 0
    if pairing == "same_env" or ctx_prm.overlap == "reverse":
        want_cross = np.zeros(B, dtype=bool)
    elif pairing == "cross_env":
        want_cross = np.ones(B, dtype=bool)
    else:
        want_cross = rng.random(B) < 0.5

    route1 = np.zeros((B, L + 2, 2), dtype=np.int64)
    route2 = np.zeros((B, L + 2, 2), dtype=np.int64)
    walk = np.zeros((B, segments + 1, 2), dtype=np.int64)
    x_item = np.full(B, -1, dtype=np.int64)
    y_item = np.full(B, -1, dtype=np.int64)
    x_site = np.zeros((B, 2), dtype=np.int64)
    y_site = np.full((B, 2), -1, dtype=np.int64)
    x_in_own = np.ones(B, dtype=bool)
    y_in_own = np.ones(B, dtype=bool)
    x_site_class = np.zeros(B, dtype=np.int64)
    y_site_class = np.full(B, -1, dtype=np.int64)
    me_site_class = np.zeros(B, dtype=np.int64)
    me_slot = np.full(B, -1, dtype=np.int64)
    disp = np.zeros((B, 2), dtype=np.int64)
    disp_y = np.zeros((B, 2), dtype=np.int64)
    shortcut = np.zeros(B, dtype=bool)
    n_redraws = np.zeros(B, dtype=np.int64)
    answers = np.full((B, 2), -1, dtype=np.int64)

    for b in range(B):
        is_e2 = bool(query_is_e2[b])
        cross = bool(want_cross[b])
        chosen = None
        for attempt in range(sp.max_redraw):
            r1, r2, nr = draw_route_pair(rng, L, cols, n_rows, ctx_prm.overlap, ctx_prm.max_redraw)
            n_redraws[b] += nr + (1 if attempt > 0 else 0)
            w = _walk_from(rng, r2[-1:], segments, cols, n_rows)[0]
            me_pos = w[-1]
            rq, tq = (r2, tokens2[b]) if is_e2 else (r1, tokens1[b])
            ro, to = (r1, tokens1[b]) if is_e2 else (r2, tokens2[b])
            map_own, map_other = site_maps(r1, tokens1[b], r2, tokens2[b], is_e2)

            own_objs = [(rq[s], int(tq[s]), s, True) for s in range(1, L + 1)]
            # Under fixed env = e_q, cross-env items from e_other must sit on other_only (non-shared) sites
            oth_objs = [
                (ro[s], int(to[s]), s, False) for s in range(1, L + 1)
                if (int(ro[s, 0]), int(ro[s, 1])) not in map_own
            ]

            if rule == "B1":
                pool = oth_objs if cross else own_objs
                if not pool:
                    continue
                px, ix, sx, own_x = pool[int(rng.integers(len(pool)))]
                chosen = (r1, r2, w, map_own, map_other, rq, (px, ix, sx, own_x), None)
                break
            elif rule == "B3":
                if not cross:
                    pool = [
                        (o1, o2) for o1 in own_objs for o2 in own_objs
                        if o1[2] != o2[2] and manhattan(o1[0] - me_pos) != manhattan(o2[0] - me_pos)
                    ]
                else:
                    pool = [
                        (o1, o2) for o1 in own_objs for o2 in oth_objs
                        if manhattan(o1[0] - me_pos) != manhattan(o2[0] - me_pos)
                    ] + [
                        (o2, o1) for o1 in own_objs for o2 in oth_objs
                        if manhattan(o2[0] - me_pos) != manhattan(o1[0] - me_pos)
                    ]
                if not pool:
                    continue
                ox, oy = pool[int(rng.integers(len(pool)))]
                chosen = (r1, r2, w, map_own, map_other, rq, ox, oy)
                break
            else:  # B4
                if not cross:
                    pool = [
                        (o1, o2) for o1 in own_objs for o2 in own_objs
                        if o1[2] != o2[2] and abs(int(o1[0][0] - o2[0][0])) != abs(int(o1[0][1] - o2[0][1]))
                    ]
                else:
                    pool = [
                        (o1, o2) for o1 in own_objs for o2 in oth_objs
                        if abs(int(o1[0][0] - o2[0][0])) != abs(int(o1[0][1] - o2[0][1]))
                    ] + [
                        (o2, o1) for o1 in own_objs for o2 in oth_objs
                        if abs(int(o2[0][0] - o1[0][0])) != abs(int(o2[0][1] - o1[0][1]))
                    ]
                if not pool:
                    continue
                ox, oy = pool[int(rng.integers(len(pool)))]
                chosen = (r1, r2, w, map_own, map_other, rq, ox, oy)
                break

        if chosen is None:
            raise RuntimeError(
                f"no dual-env {rule} question after {sp.max_redraw} attempts "
                f"(L={L}, pairing={pairing!r}, overlap={ctx_prm.overlap!r})"
            )

        r1, r2, w, map_own, map_other, rq, ox, oy = chosen
        route1[b], route2[b], walk[b] = r1, r2, w
        me_pos = w[-1]
        me_xy = (int(me_pos[0]), int(me_pos[1]))
        me_site_class[b] = SITE_CLASSES.index(classify_site(me_xy, map_own, map_other))
        hit_own = (rq == me_pos[None, :]).all(axis=-1)
        me_slot[b] = int(hit_own.argmax()) if hit_own.any() else -1

        px, ix, sx, own_x = ox
        x_site[b], x_item[b], x_in_own[b] = px, ix, own_x
        x_site_class[b] = SITE_CLASSES.index(classify_site((int(px[0]), int(px[1])), map_own, map_other))

        if rule == "B1":
            d = px - me_pos
            disp[b] = d
            answers[b, 0] = off["dx"] + int(d[0]) + mx
            answers[b, 1] = off["dy"] + int(d[1]) + my
            shortcut[b] = False
        elif rule == "B3":
            py, iy, sy, own_y = oy
            y_site[b], y_item[b], y_in_own[b] = py, iy, own_y
            y_site_class[b] = SITE_CLASSES.index(classify_site((int(py[0]), int(py[1])), map_own, map_other))
            dx, dy = px - me_pos, py - me_pos
            disp[b], disp_y[b] = dx, dy
            x_near = int(manhattan(dx)) < int(manhattan(dy))
            answers[b, 0] = off["near"] + (0 if x_near else 1)
            shortcut[b] = (not cross) and bool(x_near == (sx > sy))
        else:  # B4
            py, iy, sy, own_y = oy
            y_site[b], y_item[b], y_in_own[b] = py, iy, own_y
            y_site_class[b] = SITE_CLASSES.index(classify_site((int(py[0]), int(py[1])), map_own, map_other))
            d = px - py
            disp[b] = d
            answers[b, 0] = off["dirs"] + int(direction_of(d))
            shortcut[b] = (not cross) and (abs(sx - sy) == 1)

    D = gap * segments if rule in ME_RULES else int(delay)
    n_study1 = 1 + gap * (L + 1)
    n_study = 2 * n_study1
    t_query = n_study + D
    n_show = N_SHOWN[rule]
    T_q = n_show + ORACLE_STEPS[rule] + rp.query_slack + int(extra_slack)
    T = t_query + T_q

    obs = np.full((T, B), -1, dtype=np.int64)
    move = np.full((T, B), -1, dtype=np.int64)
    write = np.zeros((T, B), dtype=bool)
    env = np.zeros((T, B), dtype=np.int64)

    # Study 1 (E1)
    env[:n_study1] = env_pair[:, 0][None, :]
    obs[0] = tokens1[:, 0]
    move[0] = STAY
    write[:n_study] = True
    seg1 = _move_of(np.diff(route1, axis=1))
    for l in range(1, L + 2):
        t0 = 1 + gap * (l - 1)
        move[t0:t0 + gap] = seg1[:, l - 1]
        obs[t0 + gap - 1] = tokens1[:, l]

    # Study 2 (E2), starting in place on R1's END site
    env[n_study1:n_study] = env_pair[:, 1][None, :]
    obs[n_study1] = tokens2[:, 0]
    move[n_study1] = STAY
    seg2 = _move_of(np.diff(route2, axis=1))
    for l in range(1, L + 2):
        t0 = n_study1 + 1 + gap * (l - 1)
        move[t0:t0 + gap] = seg2[:, l - 1]
        obs[t0 + gap - 1] = tokens2[:, l]

    # Delay and Query (e_q)
    env[n_study:] = env_q[None, :]
    if segments:
        walk_moves = _move_of(np.diff(walk, axis=1))
        for s in range(segments):
            move[n_study + gap * s:n_study + gap * (s + 1)] = walk_moves[:, s]
    else:
        move[n_study:t_query] = STAY

    obs[t_query] = x_item
    if n_show == 2:
        obs[t_query + 1] = y_item
    move[t_query:t_query + n_show] = STAY

    token = np.zeros((T, B, token_dim), dtype=np.float64)
    token[:n_study, :, PHASES.index("study")] = 1.0
    token[n_study:t_query, :, PHASES.index("delay")] = 1.0
    token[t_query:, :, PHASES.index("query")] = 1.0
    token[t_query:, :, TOKEN_DIM + SPACE_RULES.index(rule)] = 1.0
    # Scope bit (when token_dim == TOKEN_DIM_DUAL) stays 0.0 ('any')
    mask_cue(token, t_query, rp.cue_steps)

    E_ep = None
    if items in rp.resample_sets:
        if E is None:
            raise ValueError(f"item set {items!r} is resampled per episode: pass the model's embedding E")
        E_ep = episode_embeddings(E, n_items, B, rng)

    return ContextSpaceBatch(
        rule=rule, L=L, D=D, segments=segments, n_items=n_items, prm=rp, ctx_prm=ctx_prm, cols=tuple(cols),
        route1=route1, route2=route2, tokens1=tokens1, tokens2=tokens2, env_pair=env_pair, env_q=env_q,
        query_is_e2=query_is_e2, walk=walk, x_item=x_item, y_item=y_item, x_site=x_site, y_site=y_site,
        x_in_own=x_in_own, y_in_own=y_in_own, cross_env=want_cross, x_site_class=x_site_class,
        y_site_class=y_site_class, me_site_class=me_site_class, me_slot=me_slot, disp=disp, disp_y=disp_y,
        shortcut=shortcut, n_redraws=n_redraws, answers=answers, T_q=T_q, obs=obs, move=move, write=write,
        env=env, token=token, n_from_set=n_from_set, E=E_ep,
    )
