"""Task spec v2.0 (v3.x line): winding routes over sparse landmark sites, rules A1, A2, A3, A5, B0, B2.

One environment. Landmark sites lie every `site_gap` cells on the plane: site (i, j) is the cell
site_origin + site_gap * (i, j), with n_sites sites per axis. A region is a range of site columns (training: the left
half, test: the right half) over all rows; an episode stays in one region. One batch holds B episodes of the same
rule, length L and delay (so they share the schedule):

    study   the animal is carried along a random self-avoiding route over neighbouring sites of the region, one cell
            per step: step 0 on the first site (real "stay"), then site_gap real unit moves to each next site. BEGIN,
            the L objects and END are seen on the L + 2 sites of the route in order, and nothing is seen in between.
            The write flag is on throughout (only observations are written), so every landmark's CA1 cell gets its
            entry heading and, on the step after, its departure heading. The study ends on END after
            1 + site_gap (L + 1) steps.
    delay   D steps of real "stay" on END; nothing seen, write off (so END gets no departure heading).
            B0: instead the animal is carried over `segments` random neighbouring sites of the region (site_gap real
            unit moves each, nothing seen, write off); the site it stops on may hold a landmark or be empty.
    query   the rule (and k for A3, d for B2) are in the token from the first query step on. A2, B2: the object X of
            the question is shown at the first query step as an observation that is not written, and that step is held
            by the task with a real "stay" (PFC reads X one step later; variant "show step held", agent's choice).
            From the next step on (t_act) PFC's commands drive MEC until the query ends.

Rules (task spec v2.0 section 5). A1, A5, A2, A3 ask about the order along the route, B0 and B2 about space:
    A1  say the route forward: BEGIN, the L objects, END        A5  backward: END, the objects reversed, BEGIN
    A2  the item after X (END if X is the last object)          A3  the k-th object
    B0  what is stored where I am now: an item or "nothing"     B2  from X towards d, the first stored item met
B2's question (the spec's condition): X is one of the L objects and the row or column of X holds a landmark of the
route towards d inside the region (BEGIN and END count: they are stored too). A fraction b2_far_frac of the episodes
of a batch is drawn with an answer that is not X's neighbour on the route (the route is redrawn until it has such a
question; impossible for L = 2, where every question's answer is a route neighbour).

Answers are the V + 3 item classes: the objects, BEGIN, END, and "nothing" on FLOOR's class. When an answer counts
(the spec's choice, section 4; score()):
    replay rules (A1, A5)     the answers given on the step after each executed jump, in order, must equal the target
                              sequence (so an extra jump makes the episode wrong; `lenient` drops immediate repeats)
    single answers            the answer given on the first step from t_act on whose executed command is "stay"
The query lasts n_show + oracle_steps(rule, L) + query_slack steps; an episode that has not answered by then is wrong.

The token PFC reads (for v3-M3; the scripted controllers take the same information from the batch):
    [phase one-hot (study, delay, query) | rule one-hot (A1, A2, A3, A5, B0, B2) | k / k_scale | d one-hot]
The rule, k and d are given on every query step and are zero before. Variant RouteParams.cue_steps (stage C's
working-memory variant, tasks.route_cue; default None = every query step): they are given on the first cue_steps
query steps only, the phase one-hot on every step as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import JUMP, MOVES, STAY
from hpcpfc_lab.model.step import StepInput
from hpcpfc_lab.tasks.mixed import episode_embeddings
from hpcpfc_lab.tasks.route_cue import N_KEEP, check_cue_steps, mask_cue
from hpcpfc_lab.tasks.seq import _draw_items

RULES = ("A1", "A2", "A3", "A5", "B0", "B2")
REPLAY_RULES = ("A1", "A5")
SHOWN_RULES = ("A2", "B2")                    # rules whose question shows an object X
PHASES = ("study", "delay", "query")
DIRECTIONS = ("east", "west", "north", "south")           # +x, -x, +y, -y: the move indices 0 .. 3
DIR_VEC = np.array(MOVES[:4], dtype=np.int64)

RULE_OFFSET = len(PHASES)
K_INDEX = RULE_OFFSET + len(RULES)
DIR_OFFSET = K_INDEX + 1
TOKEN_DIM = DIR_OFFSET + len(DIRECTIONS)

assert MOVES[STAY] == (0, 0)
assert N_KEEP == len(PHASES)        # tasks.route_cue keeps the phase one-hot


def n_answers(n_items: int) -> int:
    """Answer classes: the objects, BEGIN, END and "nothing" (FLOOR's class)."""
    return n_items + 3


def none_index(n_items: int) -> int:
    """Answer index of "nothing is stored here"."""
    return special_tokens(n_items)["FLOOR"]


# ---- parameters -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RouteParams:
    """Settings of the route tasks (task spec v2.0 sections 2, 3, 6).

    site_gap, site_origin, n_sites:  landmark sites at site_origin + site_gap * i, i < n_sites, on both axes
    regions:        site columns [lo, hi) per region name (all rows); a route lies in one region
    lengths:        the load knob L (the spec trains on L <= 8 and keeps 12 for the length test)
    delays:         D, steps of real "stay" between study and query (every rule but B0)
    b0_segments:    B0's delay instead: the number of sites the animal is carried over
    item_sets:      object index range [lo, hi) per set name, drawn without replacement (as tasks.seq)
    resample_sets:  item sets whose episodes get fresh object embeddings (variant resample_items of v1.2's M2b)
    query_slack:    the query lasts n_show + oracle_steps(rule, L) + query_slack steps
    k_scale:        the token carries k / k_scale (the longest L)
    b2_far_frac:    fraction of a B2 batch whose answer is not X's neighbour on the route (0 for L = 2)
    read_radius:    a landmark is read from at least this many cells away on every side (v3-M0: 2 towards -x / -y,
                    3 towards +x / +y); only used for the worst-case step count oracle_steps
    max_redraw:     attempts to draw a route with a "far" B2 question
    cue_steps:      stage C's working-memory variant (tasks.route_cue): None (default) = the rule, k and d are in the
                    token on every query step; n >= 1 = on the first n query steps only, zero after (the phase
                    one-hot stays). Covers tasks.route_space's rules too (their token's rule bits)
    """

    site_gap: int = 8
    site_origin: int = 2
    n_sites: int = 8
    regions: dict = field(default_factory=lambda: {"train": (0, 4), "test": (4, 8)})
    lengths: tuple = (2, 3, 4, 6, 8, 12)
    delays: tuple = (0, 5, 20)
    b0_segments: tuple = (1, 2, 3)
    item_sets: dict = field(default_factory=lambda: {"train": (0, 100), "test": (80, 100)})
    resample_sets: tuple = ("train",)
    query_slack: int = 8
    k_scale: int = 12
    b2_far_frac: float = 0.5
    read_radius: int = 2
    max_redraw: int = 1000
    cue_steps: int | None = None

    def __post_init__(self):
        for name, (lo, hi) in self.regions.items():
            if not 0 <= lo < hi <= self.n_sites:
                raise ValueError(f"region {name!r} = {(lo, hi)} is not a range of site columns 0 .. {self.n_sites}")
        if not 0 <= self.read_radius < self.site_gap:
            raise ValueError("need 0 <= read_radius < site_gap")
        if not 0.0 <= self.b2_far_frac <= 1.0:
            raise ValueError("need 0 <= b2_far_frac <= 1")
        check_cue_steps(self.cue_steps)

    @classmethod
    def from_dict(cls, d: dict) -> RouteParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("regions", "item_sets"):
            if k in kw:
                kw[k] = {name: tuple(int(c) for c in v) for name, v in kw[k].items()}
        for k in ("lengths", "delays", "b0_segments"):
            if k in kw:
                kw[k] = tuple(int(c) for c in kw[k])
        if "resample_sets" in kw:
            kw["resample_sets"] = tuple(kw["resample_sets"])
        return cls(**kw)

    def cells(self, sites) -> np.ndarray:
        """Cell coordinates of site indices (..., 2)."""
        return self.site_origin + self.site_gap * np.asarray(sites)

    @property
    def hop_steps(self) -> int:
        """Worst-case steps of the scripted controller from one landmark to the next, the aligning jump included: it
        walks until the next landmark is read (read_radius cells before it), then jumps."""
        return self.site_gap - self.read_radius + 1


def oracle_steps(rule: str, L: int, prm: RouteParams, region: tuple | None = None) -> int:
    """Steps from t_act on that the scripted controller needs until its last answer (inclusive), worst case.

    hop = prm.hop_steps. A1, A5: the first jump, then the report of each of the L + 2 landmarks, a hop apart:
    2 + hop (L + 1). A3: jump to BEGIN, k <= L hops, stop: 2 + hop L. A2: jump to X, one hop, stop: 2 + hop.
    B0: 1. B2: jump to X, walk to the first landmark at most `span` sites away (read read_radius cells before it),
    jump, stop: site_gap span - read_radius + 3. span: X and the landmark met are s sites apart on a line with no
    landmark between them, so for s >= 2 the route between them has at least s + 2 segments, and it has at most L
    (X is an object); so span = max(1, L - 2), capped by the longest row or column of the region."""
    hop = prm.hop_steps
    if rule in REPLAY_RULES:
        return 2 + hop * (L + 1)
    if rule == "A3":
        return 2 + hop * L
    if rule == "A2":
        return 2 + hop
    if rule == "B0":
        return 1
    if rule == "B2":
        lo, hi = region if region is not None else (0, prm.n_sites)
        span = min(max(1, L - 2), max(hi - lo, prm.n_sites) - 1)
        return prm.site_gap * span - prm.read_radius + 3
    raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")


# ---- routes ---------------------------------------------------------------------------------------------------------

def random_route(rng: np.random.Generator, n: int, cols: tuple, n_rows: int) -> np.ndarray:
    """A random self-avoiding walk over n neighbouring sites with columns in [cols[0], cols[1]) and rows in
    [0, n_rows): site indices (n, 2). The start is uniform; each step is uniform among the free neighbours; a walk
    that gets stuck is drawn again from scratch."""
    lo, hi = cols
    if n > (hi - lo) * n_rows:
        raise ValueError(f"a route of {n} sites does not fit in a region of {(hi - lo) * n_rows} sites")
    while True:
        cur = np.array([rng.integers(lo, hi), rng.integers(0, n_rows)])
        route, seen = [cur], {(int(cur[0]), int(cur[1]))}
        while len(route) < n:
            opts = [cur + s for s in DIR_VEC]
            opts = [o for o in opts if lo <= o[0] < hi and 0 <= o[1] < n_rows and (int(o[0]), int(o[1])) not in seen]
            if not opts:
                break
            cur = opts[rng.integers(len(opts))]
            route.append(cur)
            seen.add((int(cur[0]), int(cur[1])))
        if len(route) == n:
            return np.array(route)


def route_headings(routes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Entry and departure heading of every landmark of routes (B, n, 2): unit vectors (B, n, 2), 0 for the entry of
    the first landmark and the departure of the last."""
    d = np.diff(routes, axis=1).astype(float)
    zero = np.zeros_like(d[:, :1])
    return np.concatenate([zero, d], axis=1), np.concatenate([d, zero], axis=1)


def carried_walk(rng: np.random.Generator, start: np.ndarray, segments: int, cols: tuple, n_rows: int) -> np.ndarray:
    """B0's delay: from the sites start (B, 2), `segments` moves, each to a uniformly drawn neighbouring site of the
    region (a site may be visited again). Returns site indices (B, segments + 1, 2)."""
    lo, hi = cols
    B = start.shape[0]
    out = np.zeros((B, segments + 1, 2), dtype=np.int64)
    out[:, 0] = start
    pos = start.copy()
    for s in range(segments):
        cand = pos[:, None, :] + DIR_VEC[None]
        ok = (cand[..., 0] >= lo) & (cand[..., 0] < hi) & (cand[..., 1] >= 0) & (cand[..., 1] < n_rows)
        u = rng.random(B) * ok.sum(axis=1)
        pick = (np.cumsum(ok, axis=1) > u[:, None]).argmax(axis=1)
        pos = cand[np.arange(B), pick]
        out[:, s + 1] = pos
    return out


def b2_questions(route: np.ndarray, cols: tuple, n_rows: int) -> list[tuple[int, int, int, int]]:
    """Every valid B2 question of one route (n, 2): (slot of X, direction, slot of the first landmark met, sites
    walked). X is one of the objects (slots 1 .. n - 2); the walk stays in the region."""
    lo, hi = cols
    occ = {(int(p[0]), int(p[1])): i for i, p in enumerate(route)}
    out = []
    for x in range(1, len(route) - 1):
        for d in range(4):
            p, sites = route[x] + DIR_VEC[d], 1
            while lo <= p[0] < hi and 0 <= p[1] < n_rows:
                s = occ.get((int(p[0]), int(p[1])))
                if s is not None:
                    out.append((x, d, s, sites))
                    break
                p, sites = p + DIR_VEC[d], sites + 1
    return out


def near_not_adjacent(route: np.ndarray) -> bool:
    """Whether two landmarks of the route are neighbouring sites without being neighbours on the route (the route
    comes back next to itself; the spec counts these and does not filter them)."""
    occ = {(int(p[0]), int(p[1])): i for i, p in enumerate(route)}
    for i, p in enumerate(route):
        for s in DIR_VEC:
            j = occ.get((int(p[0] + s[0]), int(p[1] + s[1])))
            if j is not None and abs(j - i) > 1:
                return True
    return False


# ---- batch ----------------------------------------------------------------------------------------------------------

@dataclass
class RouteBatch:
    """B episodes of one (rule, L, delay). Step arrays are (T, B); slots index the route (0 = BEGIN, L + 1 = END)."""

    rule: str
    L: int
    D: int                   # delay steps (B0: site_gap * segments)
    segments: int            # B0: sites carried over in the delay, else 0
    n_items: int
    prm: RouteParams
    cols: tuple              # the region's site columns [lo, hi)
    route: np.ndarray        # (B, L + 2, 2) site indices of the route
    tokens: np.ndarray       # (B, L + 2) item of each slot: BEGIN, o_1 .. o_L, END
    walk: np.ndarray         # (B, segments + 1, 2) site indices of B0's delay walk (from END); (B, 1, 2) otherwise
    x_slot: np.ndarray       # (B,) slot of X (A2, B2), else -1
    k: np.ndarray            # (B,) A3's k, else 0
    d: np.ndarray            # (B,) B2's direction index, else -1
    answer_slot: np.ndarray  # (B,) B2: slot of the answer; B0: slot stored on the stop site or -1 (empty); else -1
    far: np.ndarray          # (B,) bool, B2: the answer is not X's neighbour on the route
    answers: np.ndarray      # (B, n_max) the correct answers in order, padded with -1
    n_ans: np.ndarray        # (B,) number of answers (L + 2 for the replay rules, else 1)
    T_q: int                 # query steps, the show step included
    obs: np.ndarray          # (T, B) item seen, -1 none
    move: np.ndarray         # (T, B) real move index, -1 = PFC's command
    write: np.ndarray        # (T, B) bool
    token: np.ndarray        # (T, B, TOKEN_DIM)
    n_from_set: int          # objects per episode drawn from the requested item set (< L if the set is too small)
    E: np.ndarray | None = None      # (B, n_items + 3, N_s) per-episode embedding (resample_items); None = fixed E
    _E_tensor: torch.Tensor | None = field(default=None, repr=False)

    @property
    def B(self) -> int:
        return self.route.shape[0]

    @property
    def n_study(self) -> int:
        return 1 + self.prm.site_gap * (self.L + 1)

    @property
    def t_query(self) -> int:
        """First step of the query phase (the token carries the rule from here on)."""
        return self.n_study + self.D

    @property
    def n_show(self) -> int:
        """Query steps held by the task while X is shown (1 for A2 and B2, else 0)."""
        return int(self.rule in SHOWN_RULES)

    @property
    def replay(self) -> bool:
        """Whether the rule reports every landmark it reaches (A1, A5) rather than one answer where it stops (the hook
        that tasks.route_grid's cells override; score() and the scripted controller read it)."""
        return self.rule in REPLAY_RULES

    @property
    def t_act(self) -> int:
        """First step driven by PFC's commands."""
        return self.t_query + self.n_show

    @property
    def T(self) -> int:
        return self.t_query + self.T_q

    def phase(self, t: int) -> str:
        return "study" if t < self.n_study else ("delay" if t < self.t_query else "query")

    def slot_cells(self, slots: np.ndarray) -> np.ndarray:
        """Cell coordinates (B, 2) of slots (B,) of each episode's route."""
        return self.prm.cells(self.route[np.arange(self.B), slots])

    @property
    def start(self) -> np.ndarray:
        """(B, 2) cell the episode starts on (the BEGIN site)."""
        return self.prm.cells(self.route[:, 0])

    @property
    def me(self) -> np.ndarray:
        """(B, 2) cell the animal is on when the query starts (END's site; B0: the end of the delay walk)."""
        return self.prm.cells(self.walk[:, -1])

    def slot_of_item(self, items: np.ndarray) -> np.ndarray:
        """Slot (B,) of items (B,) on each episode's route, -1 if absent."""
        hit = self.tokens == np.asarray(items).reshape(-1, 1)
        return np.where(hit.any(axis=1), hit.argmax(axis=1), -1)

    def E_tensor(self, dtype=torch.float64, device=None) -> torch.Tensor | None:
        if self.E is None:
            return None
        if self._E_tensor is None or self._E_tensor.dtype != dtype:
            self._E_tensor = torch.as_tensor(self.E, dtype=dtype, device=device)
        return self._E_tensor

    def step_input(self, t: int, dtype=torch.float64, device=None) -> StepInput:
        def ten(a, dt):
            return torch.as_tensor(a, dtype=dt, device=device)
        return StepInput(t, ten(self.obs[t], torch.long), ten(self.move[t], torch.long), ten(self.write[t], torch.bool),
                         ten(self.token[t], dtype), torch.full((self.B,), t >= self.t_query, dtype=torch.bool,
                                                               device=device), self.E_tensor(dtype, device))


# ---- generation -----------------------------------------------------------------------------------------------------

def _move_of(steps: np.ndarray) -> np.ndarray:
    """Move index (...,) of unit site steps (..., 2)."""
    hit = (np.asarray(steps)[..., None, :] == DIR_VEC).all(axis=-1)
    if not hit.any(axis=-1).all():
        raise ValueError("not a step between neighbouring sites")
    return hit.argmax(axis=-1)


def make_route_batch(rule: str, L: int, delay: int, B: int, rng: np.random.Generator, n_items: int, prm: RouteParams,
                     region: str = "train", items: str = "train", E: np.ndarray | None = None,
                     k_range: tuple | None = None, extra_slack: int = 0, n_far: int | None = None) -> RouteBatch:
    """B fresh episodes of `rule` with L objects in the region `region`, objects from the item set `items`.

    delay:    D, the steps of real "stay" after the study; for B0 the number of sites the animal is carried over
    E:        the model's embedding (n_items + 3, N_s); needed when `items` is one of prm.resample_sets, whose
              episodes get fresh object rows (the markers keep E's rows)
    k_range:  A3's k is uniform on [lo, hi] (inclusive) clipped to [1, L]; None = [1, L] (the spec trains on k <= 6)
    extra_slack: query steps on top of prm.query_slack (the recovery check)
    n_far:    B2 with L >= 3: the number of episodes drawn with an answer that is not X's neighbour on the route;
              None = ceil(prm.b2_far_frac * B). Mixed training batches (tasks.route_mixed) hold groups of one or two
              episodes, where the ceiling would force nearly every episode; they pass a randomly rounded count
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
    if L < 1:
        raise ValueError("L >= 1")
    cols, item_set = prm.regions[region], prm.item_sets[items]
    gap, n_rows = prm.site_gap, prm.n_sites
    sp = special_tokens(n_items)
    none = none_index(n_items)
    rows = np.arange(B)

    route = np.stack([random_route(rng, L + 2, cols, n_rows) for _ in range(B)])
    objects, n_from_set = _draw_items(rng, B, L, item_set, n_items)
    tokens = np.concatenate([np.full((B, 1), sp["BEGIN"]), objects, np.full((B, 1), sp["END"])], axis=1)

    x_slot = np.full(B, -1)
    k = np.zeros(B, dtype=np.int64)
    d = np.full(B, -1)
    answer_slot = np.full(B, -1)
    far = np.zeros(B, dtype=bool)
    segments = 0
    walk = route[:, -1:].copy()
    if rule == "A2":
        x_slot = rng.integers(1, L + 1, size=B)
    elif rule == "A3":
        k_lo, k_hi = (1, L) if k_range is None else (max(1, int(k_range[0])), min(L, int(k_range[1])))
        if k_lo > k_hi:
            raise ValueError(f"k_range {k_range} is empty for L = {L}")
        k = rng.integers(k_lo, k_hi + 1, size=B)
    elif rule == "B0":
        segments = int(delay)
        if segments < 1:
            raise ValueError("B0 needs at least one carried segment (its delay is the walk)")
        walk = carried_walk(rng, route[:, -1], segments, cols, n_rows)
        hit = (route == walk[:, -1][:, None, :]).all(axis=-1)
        answer_slot = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    elif rule == "B2":
        want_far = np.zeros(B, dtype=bool)
        if L >= 3:      # with two objects every landmark met first is a neighbour on the route
            n_forced = int(np.ceil(prm.b2_far_frac * B)) if n_far is None else int(n_far)
            if not 0 <= n_forced <= B:
                raise ValueError(f"n_far = {n_far} outside 0 .. {B}")
            want_far[rng.permutation(B)[:n_forced]] = True
        for b in range(B):
            for _ in range(prm.max_redraw):
                qs = b2_questions(route[b], cols, n_rows)
                pool = [q for q in qs if abs(q[2] - q[0]) > 1] if want_far[b] else qs
                if pool:
                    break
                route[b] = random_route(rng, L + 2, cols, n_rows)
            else:
                raise RuntimeError(f"no B2 question after {prm.max_redraw} routes (L = {L}, far = {want_far[b]})")
            x_slot[b], d[b], answer_slot[b], _ = pool[rng.integers(len(pool))]
            far[b] = abs(answer_slot[b] - x_slot[b]) > 1

    D = gap * segments if rule == "B0" else int(delay)
    if D < 0:
        raise ValueError("delay >= 0")
    n_study = 1 + gap * (L + 1)
    t_query = n_study + D
    n_show = int(rule in SHOWN_RULES)
    T_q = n_show + oracle_steps(rule, L, prm, cols) + prm.query_slack + int(extra_slack)
    T = t_query + T_q

    obs = np.full((T, B), -1)
    move = np.full((T, B), -1)
    write = np.zeros((T, B), dtype=bool)
    obs[0] = tokens[:, 0]
    move[0] = STAY
    write[:n_study] = True
    seg_moves = _move_of(np.diff(route, axis=1))                # (B, L + 1)
    for l in range(1, L + 2):
        t0 = 1 + gap * (l - 1)
        move[t0:t0 + gap] = seg_moves[:, l - 1]
        obs[t0 + gap - 1] = tokens[:, l]
    if rule == "B0":
        walk_moves = _move_of(np.diff(walk, axis=1))            # (B, segments)
        for s in range(segments):
            move[n_study + gap * s:n_study + gap * (s + 1)] = walk_moves[:, s]
    else:
        move[n_study:t_query] = STAY
    if n_show:
        obs[t_query] = tokens[rows, x_slot]
        move[t_query] = STAY

    n_max = L + 2 if rule in REPLAY_RULES else 1
    answers = np.full((B, n_max), -1)
    if rule == "A1":
        answers[:] = tokens
    elif rule == "A5":
        answers[:] = tokens[:, ::-1]
    elif rule == "A2":
        answers[:, 0] = tokens[rows, x_slot + 1]
    elif rule == "A3":
        answers[:, 0] = tokens[rows, k]
    elif rule == "B0":
        answers[:, 0] = np.where(answer_slot >= 0, tokens[rows, np.maximum(answer_slot, 0)], none)
    else:
        answers[:, 0] = tokens[rows, answer_slot]
    n_ans = np.full(B, n_max)

    token = np.zeros((T, B, TOKEN_DIM))
    token[:n_study, :, PHASES.index("study")] = 1.0
    token[n_study:t_query, :, PHASES.index("delay")] = 1.0
    token[t_query:, :, PHASES.index("query")] = 1.0
    token[t_query:, :, RULE_OFFSET + RULES.index(rule)] = 1.0
    token[t_query:, :, K_INDEX] = k / float(prm.k_scale)
    has_d = np.flatnonzero(d >= 0)
    token[t_query:, has_d, DIR_OFFSET + d[has_d]] = 1.0
    mask_cue(token, t_query, prm.cue_steps)

    E_ep = None
    if items in prm.resample_sets:
        if E is None:
            raise ValueError(f"item set {items!r} is resampled per episode: pass the model's embedding E")
        E_ep = episode_embeddings(E, n_items, B, rng)

    return RouteBatch(rule=rule, L=L, D=D, segments=segments, n_items=n_items, prm=prm, cols=tuple(cols), route=route,
                      tokens=tokens, walk=walk, x_slot=x_slot, k=k, d=d, answer_slot=answer_slot, far=far,
                      answers=answers, n_ans=n_ans, T_q=T_q, obs=obs, move=move, write=write, token=token,
                      n_from_set=n_from_set, E=E_ep)


# ---- scoring --------------------------------------------------------------------------------------------------------

def score(batch: RouteBatch, cmd: np.ndarray, pred: np.ndarray) -> dict:
    """Score a run from the executed commands cmd (T, B) and the answer given at each step pred (T, B), -1 = none.

    Replay rules: the answers on the steps after each executed jump (from t_act on) against the target sequence.
    Single answers: the answer on the first step from t_act on whose executed command is "stay".
    Returns episode_correct (B,), episode_acc; lenient_correct (B,): replay rules with the steps without an answer
    and the immediate repeats dropped from the reported sequence (a jump back to the landmark just reported repeats
    its report; the controller gives no answer after a jump it did not ask for), else episode_correct;
    answer_step (B,): the step of the (last) scored answer, -1 if none; n_given (B,): answers scored.
    """
    B, t0 = batch.B, batch.t_act
    correct = np.zeros(B, dtype=bool)
    lenient = np.zeros(B, dtype=bool)
    answer_step = np.full(B, -1)
    n_given = np.zeros(B, dtype=np.int64)
    replay = batch.replay
    for b in range(B):
        target = batch.answers[b, :batch.n_ans[b]]
        if replay:
            steps = t0 + 1 + np.flatnonzero(cmd[t0:-1, b] == JUMP)
            given = pred[steps, b]
            n_given[b] = len(given)
            correct[b] = len(given) == len(target) and bool((given == target).all())
            said = given[given >= 0]
            keep = np.ones(len(said), dtype=bool)
            keep[1:] = said[1:] != said[:-1]
            short = said[keep]
            lenient[b] = len(short) == len(target) and bool((short == target).all())
            if len(steps):
                answer_step[b] = steps[-1]
        else:
            stops = np.flatnonzero(cmd[t0:, b] == STAY)
            if len(stops):
                answer_step[b] = t0 + stops[0]
                n_given[b] = 1
                correct[b] = pred[answer_step[b], b] == target[0]
            lenient[b] = correct[b]
    return {"episode_correct": correct, "episode_acc": float(correct.mean()), "lenient_correct": lenient,
            "lenient_acc": float(lenient.mean()), "answer_step": answer_step, "n_given": n_given}
