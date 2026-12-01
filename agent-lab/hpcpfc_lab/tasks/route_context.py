"""Task spec v2.1 (model spec v3.5 section 5.6): two-environment context route tasks (A2, B0, B2).

One episode visits two environments (E1, E2) on the same landmark lattice within one region (left half = train,
right half = test). The arena sites do not change; only the discrete environment id given to CA1 changes:

    study 1 (E1)  self-avoiding route R1 of L + 2 sites: BEGIN, o_1 .. o_L, END (1 + site_gap * (L + 1) steps)
    study 2 (E2)  starts on R1's END site (step 0: real "stay", env switches to E2, sees BEGIN), then self-avoiding
                  route R2 of L + 2 sites: BEGIN, p_1 .. p_L, END (1 + site_gap * (L + 1) steps; 2L distinct objects)
    delay (e_q)   env switches to the queried environment e_q (half E1, half E2). A2, B2: D steps of real "stay" on
                  R2's END (if D = 0, env switches on the first query step). B0: carried over `segments` random
                  neighbouring sites of the region (site_gap moves each), balanced across the reachable site classes.
    query (e_q)   token carries [phase 3 | rule 6 | k / k_scale | d 4 | scope 1] (TOKEN_DIM_CONTEXT = 15), where
                  scope = 0 ("any": either environment counts, current takes priority) or 1 ("this": current
                  environment only; A2 always has scope = 0). A2, B2 show X on the first query step (held by "stay").

Rules (all reads take place under e_q):
    A2   X is an object of e_q, not the last object (answer is an object of e_q, never END)
    B0   what is stored at the stop site? ("any": e_q's item, else carryover from other env, else "nothing";
         "this": e_q's item, else "nothing")
    B2   from X towards d, the first normal object (0 .. n_items - 1) visible under (e_q, scope). Under Plan A
         (Stage I decision), BEGIN and END sites encountered along the ray are skipped without jumping so
         multi-site markers never trigger ambiguous content recall.

Site classes relative to e_q:
    shared      written in both E1 and E2
    own_only    written only in e_q
    other_only  written only in the other environment
    empty       written in neither environment
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.model.step import StepInput
from hpcpfc_lab.tasks.mixed import episode_embeddings
from hpcpfc_lab.tasks.route import (
    DIR_OFFSET,
    DIR_VEC,
    K_INDEX,
    PHASES,
    REPLAY_RULES,
    RULE_OFFSET,
    RULES,
    SHOWN_RULES,
    TOKEN_DIM,
    RouteParams,
    _move_of,
    none_index,
    oracle_steps,
    random_route,
)
from hpcpfc_lab.tasks.route_cue import mask_cue
from hpcpfc_lab.tasks.seq import _draw_items

CONTEXT_RULES = ("A2", "B0", "B2")
ALL_CONTEXT_RULES = RULES                      # ("A1", "A2", "A3", "A5", "B0", "B2")
SCOPES = ("any", "this")
OVERLAPS = ("random", "reverse", "disjoint")
SITE_CLASSES = ("shared", "own_only", "other_only", "empty")
SCOPE_INDEX = TOKEN_DIM
TOKEN_DIM_CONTEXT = TOKEN_DIM + 1

assert TOKEN_DIM_CONTEXT == 15


@dataclass(frozen=True)
class ContextParams:
    """Settings specific to the two-environment context task (model spec v3.5 section 5.6).

    env_sets:           half-open [lo, hi) environment id ranges ("train": 0..15, "test": 16..31)
    overlap:            how R2 relates to R1: "random" (default), "reverse" (R2 = R1[::-1]), "disjoint" (only R2[0] = R1[-1] shared)
    b2_diff_scope_frac: target fraction of B2 episodes where "any" and "this" give different answers (when possible)
    max_redraw:         maximum route/walk redraw attempts when satisfying overlap / B2 / B0 constraints
    """

    env_sets: dict = field(default_factory=lambda: {"train": (0, 16), "test": (16, 32)})
    overlap: str = "random"
    b2_diff_scope_frac: float = 0.5
    max_redraw: int = 100
    shared_items: int = 0

    def __post_init__(self):
        if self.overlap not in OVERLAPS:
            raise ValueError(f"unknown overlap {self.overlap!r}; expected one of {OVERLAPS}")
        if not 0.0 <= self.b2_diff_scope_frac <= 1.0:
            raise ValueError("need 0 <= b2_diff_scope_frac <= 1")
        if self.max_redraw < 1:
            raise ValueError("need max_redraw >= 1")
        if self.shared_items < 0:
            raise ValueError("need shared_items >= 0")
        for name, (lo, hi) in self.env_sets.items():
            if hi - lo < 2:
                raise ValueError(f"env set {name!r} = {(lo, hi)} needs at least 2 environments")

    @classmethod
    def from_dict(cls, d: dict) -> ContextParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "env_sets" in kw:
            kw["env_sets"] = {name: tuple(int(c) for c in v) for name, v in kw["env_sets"].items()}
        return cls(**kw)


def context_oracle_steps(rule: str, L: int, prm: RouteParams, region: tuple | None = None) -> int:
    """Worst-case steps from t_act until the last answer (inclusive) for the two-environment scripted controller.

    A1, A2, A3, A5 and B0 match v2.0. For B2, two routes end-to-end can span up to min(2 * (L + 1), max_dim - 1) sites,
    and in "this" scope up to (span - 1) intermediate other-environment landmarks may be jumped onto and skipped.
    """
    if rule in ("A1", "A2", "A3", "A5", "B0"):
        return oracle_steps(rule, L, prm, region)
    if rule == "B2":
        lo, hi = region if region is not None else (0, prm.n_sites)
        span = min(2 * (L + 1), max(hi - lo, prm.n_sites) - 1)
        return prm.site_gap * span - prm.read_radius + 3 + max(0, span - 1)
    raise ValueError(f"unknown context rule {rule!r}; expected one of {ALL_CONTEXT_RULES}")


# ---- route & site helpers -------------------------------------------------------------------------------------------

def _random_route_from(rng: np.random.Generator, n: int, start: np.ndarray, cols: tuple, n_rows: int,
                       forbidden: set[tuple[int, int]] | None = None, max_tries: int = 200) -> np.ndarray | None:
    """Self-avoiding walk of n sites starting at `start`, avoiding `forbidden` sites (except start). None if stuck."""
    lo, hi = cols
    s_xy = (int(start[0]), int(start[1]))
    forb = set() if forbidden is None else set(forbidden)
    forb.discard(s_xy)
    for _ in range(max_tries):
        cur = np.array([s_xy[0], s_xy[1]], dtype=np.int64)
        route, seen = [cur], {s_xy} | forb
        while len(route) < n:
            opts = [cur + step for step in DIR_VEC]
            opts = [o for o in opts if lo <= o[0] < hi and 0 <= o[1] < n_rows and (int(o[0]), int(o[1])) not in seen]
            if not opts:
                break
            cur = opts[int(rng.integers(len(opts)))]
            route.append(cur)
            seen.add((int(cur[0]), int(cur[1])))
        if len(route) == n:
            return np.array(route, dtype=np.int64)
    return None


def draw_route_pair(rng: np.random.Generator, L: int, cols: tuple, n_rows: int, overlap: str,
                    max_redraw: int = 100) -> tuple[np.ndarray, np.ndarray, int]:
    """Draw (R1, R2, n_redraws) with R2[0] == R1[-1] under `overlap` in OVERLAPS."""
    n = L + 2
    for attempt in range(max_redraw):
        r1 = random_route(rng, n, cols, n_rows)
        if overlap == "reverse":
            return r1, r1[::-1].copy(), attempt
        if overlap == "random":
            r2 = _random_route_from(rng, n, r1[-1], cols, n_rows)
            if r2 is not None:
                return r1, r2, attempt
        elif overlap == "disjoint":
            forb = {(int(p[0]), int(p[1])) for p in r1[:-1]}
            r2 = _random_route_from(rng, n, r1[-1], cols, n_rows, forbidden=forb, max_tries=40)
            if r2 is not None:
                return r1, r2, attempt
        else:
            raise ValueError(f"unknown overlap {overlap!r}")
    raise RuntimeError(f"could not draw route pair (L={L}, overlap={overlap!r}) after {max_redraw} attempts")


def site_maps(route1: np.ndarray, tokens1: np.ndarray, route2: np.ndarray, tokens2: np.ndarray,
              query_is_e2: bool) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    """(map_own, map_other): dict mapping site (i, j) -> stored item index for the queried and other environments."""
    m1 = {(int(p[0]), int(p[1])): int(tok) for p, tok in zip(route1, tokens1)}
    m2 = {(int(p[0]), int(p[1])): int(tok) for p, tok in zip(route2, tokens2)}
    return (m2, m1) if query_is_e2 else (m1, m2)


def classify_site(pos: tuple[int, int], map_own: dict, map_other: dict) -> str:
    """One of SITE_CLASSES ('shared', 'own_only', 'other_only', 'empty')."""
    in_own = pos in map_own
    in_other = pos in map_other
    if in_own and in_other:
        return "shared"
    if in_own:
        return "own_only"
    if in_other:
        return "other_only"
    return "empty"


def region_site_counts(route1: np.ndarray, route2: np.ndarray, query_is_e2: bool,
                       cols: tuple, n_rows: int) -> dict[str, int]:
    """Counts of the four site classes across all sites in the region."""
    s1 = {(int(p[0]), int(p[1])) for p in route1}
    s2 = {(int(p[0]), int(p[1])) for p in route2}
    own, other = (s2, s1) if query_is_e2 else (s1, s2)
    shared = len(own & other)
    own_only = len(own - other)
    other_only = len(other - own)
    total = (cols[1] - cols[0]) * n_rows
    return {"shared": shared, "own_only": own_only, "other_only": other_only,
            "empty": total - shared - own_only - other_only}


def _sample_walk_to_class(rng: np.random.Generator, start: np.ndarray, segments: int, cols: tuple, n_rows: int,
                          map_own: dict, map_other: dict) -> tuple[np.ndarray, str, int]:
    """Sample a B0 carried walk balanced across the site classes reachable from `start` in `segments` moves.

    Uses exact reachability to find which site classes can be reached in `segments` moves (accounting for lattice
    parity), picks one reachable class uniformly, and samples a valid walk ending at a site of that class.
    Returns (walk (segments + 1, 2), site_class, n_redraws).
    """
    lo, hi = cols
    # Forward reachability layers: layer[s] = set of sites reachable in s moves from start
    layers: list[set[tuple[int, int]]] = [{(int(start[0]), int(start[1]))}]
    for _ in range(segments):
        nxt: set[tuple[int, int]] = set()
        for x, y in layers[-1]:
            for dx, dy in DIR_VEC:
                nx, ny = x + int(dx), y + int(dy)
                if lo <= nx < hi and 0 <= ny < n_rows:
                    nxt.add((nx, ny))
        layers.append(nxt)

    by_class: dict[str, list[tuple[int, int]]] = {c: [] for c in SITE_CLASSES}
    for pos in layers[segments]:
        by_class[classify_site(pos, map_own, map_other)].append(pos)
    avail = [c for c in SITE_CLASSES if by_class[c]]
    target_cls = avail[int(rng.integers(len(avail)))]
    target_set = set(by_class[target_cls])

    # Backward DP sets: can_reach[s] = sites at step s from which `target_set` is reachable in (segments - s) steps
    can_reach: list[set[tuple[int, int]]] = [set() for _ in range(segments + 1)]
    can_reach[segments] = target_set
    for s in range(segments - 1, -1, -1):
        prev: set[tuple[int, int]] = set()
        for x, y in layers[s]:
            for dx, dy in DIR_VEC:
                if (x + int(dx), y + int(dy)) in can_reach[s + 1]:
                    prev.add((x, y))
                    break
        can_reach[s] = prev

    walk = np.zeros((segments + 1, 2), dtype=np.int64)
    cur = (int(start[0]), int(start[1]))
    walk[0] = cur
    for s in range(segments):
        opts = []
        for dx, dy in DIR_VEC:
            nxt = (cur[0] + int(dx), cur[1] + int(dy))
            if nxt in can_reach[s + 1]:
                opts.append(nxt)
        cur = opts[int(rng.integers(len(opts)))]
        walk[s + 1] = cur
    return walk, target_cls, 0


def context_b2_questions(route_q: np.ndarray, map_own: dict, map_other: dict, cols: tuple, n_rows: int,
                         n_items: int, scope: str) -> list[dict]:
    """Every valid Plan-A B2 question for one episode under `scope` ('any' or 'this').

    Scans along direction d from each object X of route_q (slots 1 .. L). Under Plan A, sites whose visible item under
    (e_q, scope) is BEGIN or END (>= n_items) are skipped without jumping; the answer is the first normal object
    (< n_items) encountered. Also computes `diff_scope`: whether 'any' and 'this' produce different answers.
    """
    lo, hi = cols

    def scan(x_pos: tuple[int, int], d: int, sc: str) -> tuple[int | None, str | None, int]:
        px, py = x_pos[0] + int(DIR_VEC[d][0]), x_pos[1] + int(DIR_VEC[d][1])
        sites = 1
        while lo <= px < hi and 0 <= py < n_rows:
            pos = (px, py)
            if pos in map_own:
                item = map_own[pos]
                if item < n_items:
                    cls = "shared" if pos in map_other else "own_only"
                    return item, cls, sites
            elif sc == "any" and pos in map_other:
                item = map_other[pos]
                if item < n_items:
                    return item, "other_only", sites
            px += int(DIR_VEC[d][0])
            py += int(DIR_VEC[d][1])
            sites += 1
        return None, None, 0

    out = []
    for x_slot in range(1, len(route_q) - 1):
        x_pos = (int(route_q[x_slot, 0]), int(route_q[x_slot, 1]))
        for d in range(4):
            ans_any, cls_any, sites_any = scan(x_pos, d, "any")
            ans_this, cls_this, sites_this = scan(x_pos, d, "this")
            ans, cls, sites = (ans_any, cls_any, sites_any) if scope == "any" else (ans_this, cls_this, sites_this)
            if ans is None:
                continue
            out.append({
                "x_slot": x_slot,
                "d": d,
                "answer": int(ans),
                "site_class": cls,
                "sites": sites,
                "diff_scope": ans_any != ans_this,
            })
    return out


# ---- batch ----------------------------------------------------------------------------------------------------------

@dataclass
class ContextBatch:
    """B two-environment episodes of one (rule, L, delay, scope). Compatible with RouteBatch / merge_routes / score."""

    rule: str
    L: int
    D: int
    segments: int
    n_items: int
    prm: RouteParams
    ctx_prm: ContextParams
    cols: tuple
    route1: np.ndarray          # (B, L + 2, 2) study 1 route (E1)
    route2: np.ndarray          # (B, L + 2, 2) study 2 route (E2), route2[:, 0] == route1[:, -1]
    tokens1: np.ndarray         # (B, L + 2) items on R1
    tokens2: np.ndarray         # (B, L + 2) items on R2
    env_pair: np.ndarray        # (B, 2) [E1, E2] per episode
    env_q: np.ndarray           # (B,) queried environment id (E1 or E2)
    query_is_e2: np.ndarray     # (B,) bool: whether env_q == E2
    scope: np.ndarray           # (B,) int64: 0 = "any", 1 = "this"
    walk: np.ndarray            # (B, segments + 1, 2) B0 carried walk from R2[-1]; (B, 1, 2) otherwise
    x_slot: np.ndarray          # (B,) slot of X in the queried route (A2, B2), else -1
    d: np.ndarray               # (B,) B2 direction index, else -1
    site_class: np.ndarray      # (B,) int64 index into SITE_CLASSES of the target/stop site
    diff_scope: np.ndarray      # (B,) bool: B2 where "any" and "this" answers differ
    n_redraws: np.ndarray       # (B,) int64 redraw count during generation (T-A diagnostic)
    answers: np.ndarray         # (B, n_max) correct answer class(es); L + 2 for A1/A5, 1 otherwise
    n_ans: np.ndarray           # (B,) number of answers
    T_q: int
    obs: np.ndarray             # (T, B)
    move: np.ndarray            # (T, B)
    write: np.ndarray           # (T, B) bool
    env: np.ndarray             # (T, B) int64 environment id per step
    token: np.ndarray           # (T, B, TOKEN_DIM_CONTEXT)
    n_from_set: int
    k: np.ndarray | None = None # (B,) A3's k, else 0
    E: np.ndarray | None = None
    _E_tensor: torch.Tensor | None = field(default=None, repr=False)

    @property
    def oracle_cls(self):
        from hpcpfc_lab.tasks.route_context_oracle import ContextOracle
        return ContextOracle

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
        return int(self.rule in SHOWN_RULES)

    @property
    def replay(self) -> bool:
        return self.rule in REPLAY_RULES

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


# ---- generation -----------------------------------------------------------------------------------------------------

def _draw_env_pairs(rng: np.random.Generator, B: int, env_range: tuple[int, int]) -> np.ndarray:
    """Draw B pairs [E1, E2] with E1 != E2 uniformly from [lo, hi)."""
    lo, hi = int(env_range[0]), int(env_range[1])
    n = hi - lo
    e1 = rng.integers(lo, hi, size=B)
    offset = rng.integers(1, n, size=B)
    e2 = lo + (e1 - lo + offset) % n
    return np.stack([e1, e2], axis=1).astype(np.int64)


def _draw_two_env_objects(rng: np.random.Generator, B: int, L: int, item_set: tuple, n_items: int,
                          shared_items: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    """Draw (obj1, obj2, n_from_set) of shapes (B, L), each distinct within its env, with `min(shared_items, L)`
    duplicate object ids shared across E1 and E2 (default 0: 2L distinct objects, matching Stage II-2a bitwise)."""
    m = min(int(shared_items), L)
    if m <= 0:
        objects, n_from_set = _draw_items(rng, B, 2 * L, item_set, n_items)
        return objects[:, :L], objects[:, L:], n_from_set
    objects, n_from_set = _draw_items(rng, B, 2 * L - m, item_set, n_items)
    obj1 = objects[:, :L].copy()
    fresh2 = objects[:, L:]
    obj2 = np.empty((B, L), dtype=objects.dtype)
    for b in range(B):
        dup = obj1[b, rng.choice(L, size=m, replace=False)]
        row = np.concatenate([dup, fresh2[b]])
        rng.shuffle(row)
        obj2[b] = row
    return obj1, obj2, n_from_set


def make_context_batch(rule: str, L: int, delay: int, B: int, rng: np.random.Generator, n_items: int,
                       prm: RouteParams, ctx_prm: ContextParams = ContextParams(), region: str = "train",
                       items: str = "train", env_set: str = "train", scope: str = "any",
                       E: np.ndarray | None = None, extra_slack: int = 0,
                       n_diff: int | None = None, k_range: tuple | None = None) -> ContextBatch:
    """Generate B two-environment episodes of `rule` in ALL_CONTEXT_RULES under `scope` in SCOPES.

    A1, A2, A3, A5 ignore `scope` (always scope = "any" = 0, querying e_q's own route).
    A2 keeps X in slots 1 .. L - 1 (answer is an object of e_q, never END, matching Stage II-2a).
    B0 uses `delay` as the number of carried segments (>= 1) and balances stop sites across reachable site classes.
    B2 draws a Plan-A valid question; when overlap != "reverse", targets `b2_diff_scope_frac` episodes where "any"
    and "this" answers differ (falls back cleanly if unavailable within `max_redraw` routes).
    """
    if rule not in ALL_CONTEXT_RULES:
        raise ValueError(f"unknown context rule {rule!r}; expected one of {ALL_CONTEXT_RULES}")
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; expected one of {SCOPES}")
    if L < 2 and rule == "A2":
        raise ValueError("context A2 needs L >= 2 (X is an object and cannot be the last object)")
    if L < 1:
        raise ValueError("L >= 1")
    eff_scope = "any" if rule in ("A1", "A2", "A3", "A5") else scope
    scope_id = SCOPES.index(eff_scope)

    cols = prm.regions[region]
    item_set = prm.item_sets[items]
    env_range = ctx_prm.env_sets[env_set]
    gap, n_rows = prm.site_gap, prm.n_sites
    sp = special_tokens(n_items)
    none = none_index(n_items)
    rows = np.arange(B)

    env_pair = _draw_env_pairs(rng, B, env_range)
    query_is_e2 = rng.random(B) < 0.5
    env_q = np.where(query_is_e2, env_pair[:, 1], env_pair[:, 0]).astype(np.int64)

    obj1, obj2, n_from_set = _draw_two_env_objects(rng, B, L, item_set, n_items, ctx_prm.shared_items)
    begin_col = np.full((B, 1), sp["BEGIN"], dtype=np.int64)
    end_col = np.full((B, 1), sp["END"], dtype=np.int64)
    tokens1 = np.concatenate([begin_col, obj1, end_col], axis=1)
    tokens2 = np.concatenate([begin_col, obj2, end_col], axis=1)

    route1 = np.zeros((B, L + 2, 2), dtype=np.int64)
    route2 = np.zeros((B, L + 2, 2), dtype=np.int64)
    n_redraws = np.zeros(B, dtype=np.int64)
    for b in range(B):
        r1, r2, nr = draw_route_pair(rng, L, cols, n_rows, ctx_prm.overlap, ctx_prm.max_redraw)
        route1[b], route2[b], n_redraws[b] = r1, r2, nr

    x_slot = np.full(B, -1, dtype=np.int64)
    k_arr = np.zeros(B, dtype=np.int64)
    d_arr = np.full(B, -1, dtype=np.int64)
    site_class = np.zeros(B, dtype=np.int64)
    diff_scope = np.zeros(B, dtype=bool)
    n_max = (L + 2) if rule in REPLAY_RULES else 1
    answers = np.full((B, n_max), -1, dtype=np.int64)
    n_ans = np.full(B, n_max, dtype=np.int64)
    segments = 0
    walk = route2[:, -1:].copy()

    if rule in REPLAY_RULES:
        for b in range(B):
            rq = route2[b] if query_is_e2[b] else route1[b]
            tq = tokens2[b] if query_is_e2[b] else tokens1[b]
            answers[b] = tq if rule == "A1" else tq[::-1]
            map_own, map_other = site_maps(route1[b], tokens1[b], route2[b], tokens2[b], bool(query_is_e2[b]))
            has_shared = any((int(p[0]), int(p[1])) in map_other for p in rq[1:-1])
            site_class[b] = SITE_CLASSES.index("shared" if has_shared else "own_only")
    elif rule == "A3":
        k_lo, k_hi = (1, L) if k_range is None else (max(1, int(k_range[0])), min(L, int(k_range[1])))
        if k_lo > k_hi:
            raise ValueError(f"k_range {k_range} is empty for L = {L}")
        k_arr = rng.integers(k_lo, k_hi + 1, size=B).astype(np.int64)
        for b in range(B):
            rq = route2[b] if query_is_e2[b] else route1[b]
            tq = tokens2[b] if query_is_e2[b] else tokens1[b]
            map_own, map_other = site_maps(route1[b], tokens1[b], route2[b], tokens2[b], bool(query_is_e2[b]))
            ans_pos = (int(rq[k_arr[b], 0]), int(rq[k_arr[b], 1]))
            site_class[b] = SITE_CLASSES.index(classify_site(ans_pos, map_own, map_other))
            answers[b, 0] = int(tq[k_arr[b]])
    elif rule == "A2":
        # X is an object of e_q, not the last object (slots 1 .. L - 1; answer is slot x_slot + 1, an object of e_q)
        x_slot = rng.integers(1, L, size=B)
        for b in range(B):
            rq = route2[b] if query_is_e2[b] else route1[b]
            tq = tokens2[b] if query_is_e2[b] else tokens1[b]
            map_own, map_other = site_maps(route1[b], tokens1[b], route2[b], tokens2[b], bool(query_is_e2[b]))
            ans_pos = (int(rq[x_slot[b] + 1, 0]), int(rq[x_slot[b] + 1, 1]))
            site_class[b] = SITE_CLASSES.index(classify_site(ans_pos, map_own, map_other))
            answers[b, 0] = int(tq[x_slot[b] + 1])
    elif rule == "B0":
        segments = int(delay)
        if segments < 1:
            raise ValueError("B0 needs at least one carried segment")
        walk = np.zeros((B, segments + 1, 2), dtype=np.int64)
        for b in range(B):
            map_own, map_other = site_maps(route1[b], tokens1[b], route2[b], tokens2[b], bool(query_is_e2[b]))
            w, cls, nr = _sample_walk_to_class(rng, route2[b, -1], segments, cols, n_rows, map_own, map_other)
            walk[b] = w
            n_redraws[b] += nr
            site_class[b] = SITE_CLASSES.index(cls)
            stop = (int(w[-1, 0]), int(w[-1, 1]))
            if stop in map_own:
                answers[b, 0] = map_own[stop]
            elif eff_scope == "any" and stop in map_other:
                answers[b, 0] = map_other[stop]
            else:
                answers[b, 0] = none
    elif rule == "B2":
        want_diff = np.zeros(B, dtype=bool)
        # On a 2D lattice, separating two own objects along a row/col by >= 1 site requires a U-turn of >= 4 segments
        # (5 objects, L >= 5), so diff_scope is geometrically impossible for scope='this' when L < 5.
        can_diff = ctx_prm.overlap != "reverse" and (eff_scope == "any" or L >= 5)
        if can_diff:
            n_forced = int(np.ceil(ctx_prm.b2_diff_scope_frac * B)) if n_diff is None else int(n_diff)
            if not 0 <= n_forced <= B:
                raise ValueError(f"n_diff = {n_diff} outside 0 .. {B}")
            want_diff[rng.permutation(B)[:n_forced]] = True
        for b in range(B):
            best_pool = None
            chosen = None
            for attempt in range(ctx_prm.max_redraw):
                if attempt > 0:
                    r1, r2, nr = draw_route_pair(rng, L, cols, n_rows, ctx_prm.overlap, ctx_prm.max_redraw)
                    route1[b], route2[b] = r1, r2
                    n_redraws[b] += 1 + nr
                rq = route2[b] if query_is_e2[b] else route1[b]
                map_own, map_other = site_maps(route1[b], tokens1[b], route2[b], tokens2[b], bool(query_is_e2[b]))
                qs = context_b2_questions(rq, map_own, map_other, cols, n_rows, n_items, eff_scope)
                if not qs:
                    continue
                if best_pool is None:
                    best_pool = (route1[b].copy(), route2[b].copy(), qs)
                if want_diff[b]:
                    diff_qs = [q for q in qs if q["diff_scope"]]
                    if diff_qs:
                        chosen = diff_qs[int(rng.integers(len(diff_qs)))]
                        break
                else:
                    chosen = qs[int(rng.integers(len(qs)))]
                    break
            if chosen is None:
                if best_pool is None:
                    raise RuntimeError(f"no Plan-A B2 question after {ctx_prm.max_redraw} routes "
                                       f"(L={L}, scope={eff_scope!r}, overlap={ctx_prm.overlap!r})")
                route1[b], route2[b], qs = best_pool
                chosen = qs[int(rng.integers(len(qs)))]
            x_slot[b] = chosen["x_slot"]
            d_arr[b] = chosen["d"]
            answers[b, 0] = chosen["answer"]
            site_class[b] = SITE_CLASSES.index(chosen["site_class"])
            diff_scope[b] = bool(chosen["diff_scope"])

    D = gap * segments if rule == "B0" else int(delay)
    if D < 0:
        raise ValueError("delay >= 0")
    n_study1 = 1 + gap * (L + 1)
    n_study = 2 * n_study1
    t_query = n_study + D
    n_show = int(rule in SHOWN_RULES)
    T_q = n_show + context_oracle_steps(rule, L, prm, cols) + prm.query_slack + int(extra_slack)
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
    if rule == "B0":
        walk_moves = _move_of(np.diff(walk, axis=1))
        for s in range(segments):
            move[n_study + gap * s:n_study + gap * (s + 1)] = walk_moves[:, s]
    else:
        move[n_study:t_query] = STAY

    if n_show:
        tq_items = np.where(query_is_e2[:, None], tokens2, tokens1)
        obs[t_query] = tq_items[rows, x_slot]
        move[t_query] = STAY

    token = np.zeros((T, B, TOKEN_DIM_CONTEXT), dtype=np.float64)
    token[:n_study, :, PHASES.index("study")] = 1.0
    token[n_study:t_query, :, PHASES.index("delay")] = 1.0
    token[t_query:, :, PHASES.index("query")] = 1.0
    token[t_query:, :, RULE_OFFSET + RULES.index(rule)] = 1.0
    token[t_query:, :, K_INDEX] = (k_arr / float(prm.k_scale))[None, :]
    has_d = np.flatnonzero(d_arr >= 0)
    token[t_query:, has_d, DIR_OFFSET + d_arr[has_d]] = 1.0
    token[t_query:, :, SCOPE_INDEX] = float(scope_id)
    mask_cue(token, t_query, prm.cue_steps)

    E_ep = None
    if items in prm.resample_sets:
        if E is None:
            raise ValueError(f"item set {items!r} is resampled per episode: pass the model's embedding E")
        E_ep = episode_embeddings(E, n_items, B, rng)

    return ContextBatch(
        rule=rule, L=L, D=D, segments=segments, n_items=n_items, prm=prm, ctx_prm=ctx_prm, cols=tuple(cols),
        route1=route1, route2=route2, tokens1=tokens1, tokens2=tokens2, env_pair=env_pair, env_q=env_q,
        query_is_e2=query_is_e2, scope=np.full(B, scope_id, dtype=np.int64), walk=walk, x_slot=x_slot, d=d_arr,
        site_class=site_class, diff_scope=diff_scope, n_redraws=n_redraws, answers=answers,
        n_ans=n_ans, T_q=T_q, obs=obs, move=move, write=write, env=env, token=token,
        n_from_set=n_from_set, k=k_arr, E=E_ep,
    )
