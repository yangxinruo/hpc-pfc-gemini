"""Rules B1, B3, B4 on the route environment of task spec v2.0 (v3-M4 preparation; the rules are task spec v1.0
section 3.2's, moved from the room onto the sparse landmark sites; definitions confirmed by the user 2026-11-16).

The environment, the study and the delay conventions are tasks.route's: a random route over neighbouring landmark
sites of one region, BEGIN, L objects, END. Nothing of tasks.route changes and its six rules keep their random
streams; this module only adds rules. Displacements are in sites (x: -3 .. 3 inside a region, y: -7 .. 7).

    B1  where is X relative to me       (dx, dy) = X - me, two answer heads, right when both are
    B3  is X or Y nearer to me          Manhattan distance in sites; only questions without a tie
    B4  on which side of Y is X         east / west / north / south by the larger axis of X - Y; only |dx| != |dy|

X and Y are objects of the route (not BEGIN or END), X != Y. "me" (B1, B3) is where the animal stands when the query
starts: in the delay it is carried over `segments` random neighbouring sites of the region from END, as in B0
(segments is one of SpaceParams.me_segments; 0: it stays on END). The stop site may be empty (user 2026-11-16:
"allowing an empty site is the more natural design"): there nothing is stored, so only exit 1's r says where it is.
B4 does not involve "me": its delay is D steps of real "stay" on END, as the other route rules.

Query. The objects of the question are shown one per step at the start of the query, X first, as observations that
are not written, and those steps are held by the task with a real "stay" (as A2 and B2 show X): n_show = 1 (B1) or
2 (B3, B4). From t_act = t_query + n_show on PFC's commands drive MEC. The scripted controller
(tasks.route_space_oracle) jumps onto X (B3, B4: then onto Y) and stops: 2 or 3 steps. PFC reads r one step late, so
the first step it acts on reads r at "me" and the step after a jump reads r at the landmark jumped onto.

Questions are not filtered for the two shortcuts that need no r (user 2026-11-16: "do not filter for now, report
them apart"); the batch flags them (`shortcut`):
    B3  the nearer of X, Y is the one later on the route (the animal ends the study on END)
    B4  X and Y are neighbours on the route (the answer is the heading stored on the landmark)
A question that cannot be asked (B3: every pair of objects ties; B4: every pair has |dx| = |dy|) draws the episode's
route (and walk) again.

Variant SpaceParams.shortcut_share (off by default; kept ready in case the user decides to filter): per rule, the
probability that an episode's question is a shortcut. Each episode is first assigned "shortcut" or "not" with that
probability and its question is drawn among the questions of that kind (the route and walk are drawn again until
there is one). The agent's proposal for a filtered version is {"B3": 0.5, "B4": 0.0}: B3 balanced, so that "the later
one is nearer" is right half the time, and B4 never with route neighbours. Where the wanted kind does not exist
(shortcut_feasible: B4 with two objects is always a shortcut, as is B3 with two objects when the animal stays on END)
the episode is drawn as without the variant.

Answers (answer_offsets) extend the V + 3 item classes of tasks.route, as v1.2's room tasks did (tasks.room):
    items | NEAR ("X nearer", "Y nearer") | DIRECTIONS (east, west, north, south) | dx | dy
B1 answers on the dx and the dy block (two heads), B3 on NEAR, B4 on DIRECTIONS. The answer that counts is the one
given on the first step from t_act on whose executed command is "stay" (the single answers of tasks.route).

Token (TOKEN_DIM_SPACE numbers): tasks.route's token followed by a one-hot over (B1, B3, B4), so the tokens of the
six old rules are those of tasks.route with three zeros appended, and a PFC trained on them can be extended.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.model.step import StepInput
from hpcpfc_lab.tasks.mixed import episode_embeddings
from hpcpfc_lab.tasks.route import (DIRECTIONS, PHASES, TOKEN_DIM, RouteParams, _move_of, carried_walk, random_route)
from hpcpfc_lab.tasks.route_cue import mask_cue
from hpcpfc_lab.tasks.seq import _draw_items

SPACE_RULES = ("B1", "B3", "B4")
ME_RULES = ("B1", "B3")                       # rules whose delay is the carried walk to "me"
N_SHOWN = {"B1": 1, "B3": 2, "B4": 2}         # objects shown at the start of the query, one per step
ORACLE_STEPS = {"B1": 2, "B3": 3, "B4": 3}    # steps from t_act until the scripted controller's answer, inclusive
NEAR = ("X nearer", "Y nearer")
TOKEN_DIM_SPACE = TOKEN_DIM + len(SPACE_RULES)


@dataclass(frozen=True)
class SpaceParams:
    """me_segments: B1's and B3's delay, the number of sites the animal is carried over from END (0: it stays there).
    max_redraw: attempts to draw a route (and walk) that admits a question of B3 or B4.
    shortcut_share: {} (default, user 2026-11-16): the questions are not filtered. {rule: p} for B3 and / or B4: an
    episode's question is a shortcut with probability p (module docstring)."""

    me_segments: tuple = (0, 1, 2, 3)
    max_redraw: int = 1000
    shortcut_share: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.me_segments or min(self.me_segments) < 0:
            raise ValueError(f"me_segments must be non-negative, got {self.me_segments}")
        for rule, p in self.shortcut_share.items():
            if rule not in ("B3", "B4") or not 0.0 <= float(p) <= 1.0:
                raise ValueError(f"shortcut_share takes B3 and B4 with a probability, got {rule!r}: {p!r}")

    @classmethod
    def from_dict(cls, d: dict) -> SpaceParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "me_segments" in kw:
            kw["me_segments"] = tuple(int(s) for s in kw["me_segments"])
        if "shortcut_share" in kw:
            kw["shortcut_share"] = {k: float(v) for k, v in kw["shortcut_share"].items() if not k.startswith("_")}
        return cls(**kw)


# ---- answers --------------------------------------------------------------------------------------------------------

def disp_max(rp: RouteParams) -> tuple[int, int]:
    """Largest |dx|, |dy| in sites between two sites of one region: the widest region less one, the rows less one."""
    return max(hi - lo for lo, hi in rp.regions.values()) - 1, rp.n_sites - 1


def answer_offsets(n_items: int, rp: RouteParams) -> dict[str, int]:
    """First answer index of each class block: the V + 3 items of tasks.route, then NEAR, DIRECTIONS, dx, dy."""
    mx, my = disp_max(rp)
    near = n_items + 3
    dirs = near + len(NEAR)
    dx = dirs + len(DIRECTIONS)
    dy = dx + 2 * mx + 1
    return {"items": 0, "near": near, "dirs": dirs, "dx": dx, "dy": dy, "end": dy + 2 * my + 1}


def n_answers(n_items: int, rp: RouteParams) -> int:
    return answer_offsets(n_items, rp)["end"]


def answer_blocks(rule: str, n_items: int, rp: RouteParams) -> list[slice]:
    """The answer heads of a rule, one class block each (each argmax-ed on its own): B1 has two (dx, dy)."""
    off = answer_offsets(n_items, rp)
    if rule == "B1":
        return [slice(off["dx"], off["dy"]), slice(off["dy"], off["end"])]
    if rule == "B3":
        return [slice(off["near"], off["dirs"])]
    if rule == "B4":
        return [slice(off["dirs"], off["dx"])]
    raise ValueError(f"unknown rule {rule!r}; expected one of {SPACE_RULES}")


def direction_of(d: np.ndarray) -> np.ndarray:
    """Index in DIRECTIONS of displacements d (..., 2) by their larger axis (|dx| != |dy| is the caller's business;
    a tie goes to y)."""
    d = np.asarray(d)
    along_x = np.abs(d[..., 0]) > np.abs(d[..., 1])
    return np.where(along_x, np.where(d[..., 0] > 0, 0, 1), np.where(d[..., 1] > 0, 2, 3))


def manhattan(d: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(d)).sum(axis=-1)


# ---- questions ------------------------------------------------------------------------------------------------------

def b3_questions(route: np.ndarray, me: np.ndarray) -> list[tuple[int, int]]:
    """Every valid B3 question of one route (n, 2) and stop site me (2,): ordered pairs (slot of X, slot of Y) of
    distinct objects whose Manhattan distances to me differ."""
    dist = manhattan(route - me)
    n = len(route)
    return [(x, y) for x in range(1, n - 1) for y in range(1, n - 1) if x != y and dist[x] != dist[y]]


def b4_questions(route: np.ndarray) -> list[tuple[int, int]]:
    """Every valid B4 question of one route: ordered pairs (slot of X, slot of Y) of distinct objects with
    |dx| != |dy| for X - Y."""
    n = len(route)
    out = []
    for x in range(1, n - 1):
        for y in range(1, n - 1):
            d = route[x] - route[y]
            if x != y and abs(int(d[0])) != abs(int(d[1])):
                out.append((x, y))
    return out


def is_shortcut(rule: str, route: np.ndarray, me: np.ndarray, x: int, y: int) -> bool:
    """Whether the question (X in slot x, Y in slot y) needs no r: B3: the nearer one is the later on the route;
    B4: X and Y are neighbours on the route."""
    if rule == "B4":
        return abs(x - y) == 1
    x_near = manhattan(route[x] - me) < manhattan(route[y] - me)
    return bool(x_near == (x > y))


def shortcut_feasible(rule: str, L: int, segments: int) -> bool:
    """Whether a question that is not a shortcut exists for some route: not for B4 with two objects (they are
    route neighbours), nor for B3 with two objects when the animal stays on END (the last object is 1 site away, the
    first 2)."""
    return L >= 3 or (rule == "B3" and segments >= 1)


# ---- batch ----------------------------------------------------------------------------------------------------------

@dataclass
class SpaceBatch:
    """B episodes of one (rule, L, delay). Step arrays are (T, B); slots index the route (0 = BEGIN, L + 1 = END).
    The fields shared with tasks.route.RouteBatch have its names and meanings."""

    rule: str
    L: int
    D: int                   # delay steps (B1, B3: site_gap * segments)
    segments: int            # B1, B3: sites carried over in the delay, else 0
    n_items: int
    prm: RouteParams
    cols: tuple              # the region's site columns [lo, hi)
    route: np.ndarray        # (B, L + 2, 2) site indices of the route
    tokens: np.ndarray       # (B, L + 2) item of each slot
    walk: np.ndarray         # (B, segments + 1, 2) site indices of the delay walk (from END)
    x_slot: np.ndarray       # (B,) slot of X
    y_slot: np.ndarray       # (B,) slot of Y (B3, B4), else -1
    disp: np.ndarray         # (B, 2) in sites; B1, B3: X - me; B4: X - Y
    disp_y: np.ndarray       # (B, 2) B3: Y - me; else 0
    me_slot: np.ndarray      # (B,) B1, B3: slot of the landmark on the stop site, -1 where it is empty; B4: L + 1
    shortcut: np.ndarray     # (B,) bool; B3: the nearer one is the later on the route; B4: X, Y are route neighbours
    answers: np.ndarray      # (B, 2) answer classes (answer_offsets); column 1 is B1's dy, -1 otherwise
    T_q: int                 # query steps, the show steps included
    obs: np.ndarray          # (T, B) item seen, -1 none
    move: np.ndarray         # (T, B) real move index, -1 = PFC's command
    write: np.ndarray        # (T, B) bool
    token: np.ndarray        # (T, B, TOKEN_DIM_SPACE)
    n_from_set: int
    E: np.ndarray | None = None      # (B, n_items + 3, N_s) per-episode embedding; None = fixed E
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
        """Query steps held by the task while the objects of the question are shown."""
        return N_SHOWN[self.rule]

    @property
    def t_act(self) -> int:
        """First step driven by PFC's commands."""
        return self.t_query + self.n_show

    @property
    def T(self) -> int:
        return self.t_query + self.T_q

    def slot_cells(self, slots: np.ndarray) -> np.ndarray:
        """Cell coordinates (B, 2) of slots (B,) of each episode's route."""
        return self.prm.cells(self.route[np.arange(self.B), slots])

    @property
    def start(self) -> np.ndarray:
        """(B, 2) cell the episode starts on (the BEGIN site)."""
        return self.prm.cells(self.route[:, 0])

    @property
    def me(self) -> np.ndarray:
        """(B, 2) cell the animal is on when the query starts."""
        return self.prm.cells(self.walk[:, -1])

    def visit_cells(self) -> np.ndarray:
        """(B, n, 2) the cells whose r PFC reads when it follows the scripted controller, in the order it reads
        them: me, X (B1); me, X, Y (B3, B4; for B4 "me" is END's site and plays no part in the answer)."""
        rows = np.arange(self.B)
        cells = [self.me, self.prm.cells(self.route[rows, self.x_slot])]
        if self.rule != "B1":
            cells.append(self.prm.cells(self.route[rows, self.y_slot]))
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
        return StepInput(t, ten(self.obs[t], torch.long), ten(self.move[t], torch.long), ten(self.write[t], torch.bool),
                         ten(self.token[t], dtype), torch.full((self.B,), t >= self.t_query, dtype=torch.bool,
                                                               device=device), self.E_tensor(dtype, device))


def delays_of(rule: str, rp: RouteParams, sp: SpaceParams) -> tuple:
    """The values of a rule's `delay`: carried segments for B1 and B3, steps of "stay" for B4."""
    return tuple(sp.me_segments) if rule in ME_RULES else tuple(rp.delays)


def make_space_batch(rule: str, L: int, delay: int, B: int, rng: np.random.Generator, n_items: int, rp: RouteParams,
                     sp: SpaceParams = SpaceParams(), region: str = "train", items: str = "train",
                     E: np.ndarray | None = None, extra_slack: int = 0) -> SpaceBatch:
    """B fresh episodes of `rule` with L objects in the region `region`, objects from the item set `items`.

    delay:  B1, B3: the number of sites the animal is carried over after the study (0: it stays on END);
            B4: D, the steps of real "stay" on END
    E:      the model's embedding (n_items + 3, N_s); needed when `items` is one of rp.resample_sets
    extra_slack: query steps on top of rp.query_slack
    """
    if rule not in SPACE_RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {SPACE_RULES}")
    if L < (1 if rule == "B1" else 2):
        raise ValueError(f"{rule} needs L >= {1 if rule == 'B1' else 2} objects")
    if delay < 0:
        raise ValueError("delay >= 0")
    cols, item_set = rp.regions[region], rp.item_sets[items]
    gap, n_rows = rp.site_gap, rp.n_sites
    sp_tok = special_tokens(n_items)
    off = answer_offsets(n_items, rp)
    mx, my = disp_max(rp)
    rows = np.arange(B)

    route = np.stack([random_route(rng, L + 2, cols, n_rows) for _ in range(B)])
    objects, n_from_set = _draw_items(rng, B, L, item_set, n_items)
    tokens = np.concatenate([np.full((B, 1), sp_tok["BEGIN"]), objects, np.full((B, 1), sp_tok["END"])], axis=1)

    segments = int(delay) if rule in ME_RULES else 0

    def walk_from(ends: np.ndarray) -> np.ndarray:
        if segments == 0:
            return ends[:, None, :].copy()
        return carried_walk(rng, ends, segments, cols, n_rows)

    walk = walk_from(route[:, -1])
    x_slot = np.full(B, -1)
    y_slot = np.full(B, -1)
    if rule == "B1":
        x_slot = rng.integers(1, L + 1, size=B)
    else:
        share = sp.shortcut_share.get(rule)
        want = None                              # variant shortcut_share: the kind of question each episode gets
        if share is not None and shortcut_feasible(rule, L, segments):
            want = rng.random(B) < float(share)
        for b in range(B):
            for _ in range(sp.max_redraw):
                pool = b3_questions(route[b], walk[b, -1]) if rule == "B3" else b4_questions(route[b])
                if want is not None:
                    pool = [q for q in pool if is_shortcut(rule, route[b], walk[b, -1], *q) == want[b]]
                if pool:
                    break
                route[b] = random_route(rng, L + 2, cols, n_rows)
                walk[b] = walk_from(route[b:b + 1, -1])[0]
            else:
                raise RuntimeError(f"no {rule} question after {sp.max_redraw} routes (L = {L})")
            x_slot[b], y_slot[b] = pool[rng.integers(len(pool))]

    me = walk[:, -1]
    x_site = route[rows, x_slot]
    disp_y = np.zeros((B, 2), dtype=np.int64)
    answers = np.full((B, 2), -1)
    if rule == "B1":
        disp = x_site - me
        answers[:, 0] = off["dx"] + disp[:, 0] + mx
        answers[:, 1] = off["dy"] + disp[:, 1] + my
        shortcut = np.zeros(B, dtype=bool)
    elif rule == "B3":
        disp, disp_y = x_site - me, route[rows, y_slot] - me
        x_near = manhattan(disp) < manhattan(disp_y)
        answers[:, 0] = off["near"] + np.where(x_near, 0, 1)
        shortcut = x_near == (x_slot > y_slot)
    else:
        disp = x_site - route[rows, y_slot]
        answers[:, 0] = off["dirs"] + direction_of(disp)
        shortcut = np.abs(x_slot - y_slot) == 1
    if rule in ME_RULES:
        hit = (route == me[:, None, :]).all(axis=-1)
        me_slot = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    else:
        me_slot = np.full(B, L + 1)

    D = gap * segments if rule in ME_RULES else int(delay)
    n_study = 1 + gap * (L + 1)
    t_query = n_study + D
    n_show = N_SHOWN[rule]
    T_q = n_show + ORACLE_STEPS[rule] + rp.query_slack + int(extra_slack)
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
    if segments:
        walk_moves = _move_of(np.diff(walk, axis=1))            # (B, segments)
        for s in range(segments):
            move[n_study + gap * s:n_study + gap * (s + 1)] = walk_moves[:, s]
    else:
        move[n_study:t_query] = STAY
    obs[t_query] = tokens[rows, x_slot]
    if n_show == 2:
        obs[t_query + 1] = tokens[rows, y_slot]
    move[t_query:t_query + n_show] = STAY

    token = np.zeros((T, B, TOKEN_DIM_SPACE))
    token[:n_study, :, PHASES.index("study")] = 1.0
    token[n_study:t_query, :, PHASES.index("delay")] = 1.0
    token[t_query:, :, PHASES.index("query")] = 1.0
    token[t_query:, :, TOKEN_DIM + SPACE_RULES.index(rule)] = 1.0
    mask_cue(token, t_query, rp.cue_steps)          # stage C's working-memory variant (default: nothing changes)

    E_ep = None
    if items in rp.resample_sets:
        if E is None:
            raise ValueError(f"item set {items!r} is resampled per episode: pass the model's embedding E")
        E_ep = episode_embeddings(E, n_items, B, rng)

    return SpaceBatch(rule=rule, L=L, D=D, segments=segments, n_items=n_items, prm=rp, cols=tuple(cols), route=route,
                      tokens=tokens, walk=walk, x_slot=x_slot, y_slot=y_slot, disp=disp, disp_y=disp_y,
                      me_slot=me_slot, shortcut=shortcut, answers=answers, T_q=T_q, obs=obs, move=move, write=write,
                      token=token, n_from_set=n_from_set, E=E_ep)


# ---- scoring --------------------------------------------------------------------------------------------------------

def score(batch: SpaceBatch, cmd: np.ndarray, pred: np.ndarray) -> dict:
    """Score a run from the executed commands cmd (T, B) and the answers given at each step pred (T, B, 2): the
    class given on each of the two heads, -1 = none (column 1 is used by B1 only).

    The answer that counts is the one on the first step from t_act on whose executed command is "stay"; an episode
    is right when every head of its rule is. Returns episode_correct (B,), episode_acc, answer_step (B,) (-1: the
    episode never stopped) and head_correct (B, 2) (column 1: B1's dy; True where the rule has no second head)."""
    B, t0 = batch.B, batch.t_act
    correct = np.zeros(B, dtype=bool)
    heads = np.zeros((B, 2), dtype=bool)
    answer_step = np.full(B, -1)
    for b in range(B):
        stops = np.flatnonzero(cmd[t0:, b] == STAY)
        if not len(stops):
            continue
        answer_step[b] = t0 + stops[0]
        given, target = pred[answer_step[b], b], batch.answers[b]
        heads[b] = (given == target) | (target < 0)
        correct[b] = bool(heads[b].all())
    return {"episode_correct": correct, "episode_acc": float(correct.mean()), "answer_step": answer_step,
            "head_correct": heads}
