"""The composition task set, field grid (docs/decisions.md 2026-11-18): the rule token split into fields.

The six route tasks (tasks.route) name their rule by a one-hot of the task, so a new task needs a unit that was never
trained and cannot be done by construction. Here the rule is three fields, and every route-order rule is a cell of a
grid:

    start + direction (4 rows)    BEGIN forward, END backward, X forward, X backward. Forward walks along the stored
                                  departure heading v_out, backward along -v_in (BEGIN backward and END forward leave
                                  the route at once and are not cells)
    how far + what (3 columns)    "1": one landmark, answer where it stops; "k": k landmarks, answer where it stops;
                                  "all": to the end of the route, report every landmark (starting with the start)

                    1                    k                       all
    BEGIN +     BEGIN+1 first        BEGIN+k = A3            BEGIN+all = A1
    END -       END-1 last           END-k  k-th from last   END-all = A5
    X +         X+1 = A2             X+k  k-th after X       X+all  from X forward
    X -         X-1 before X         X-k  k-th before X      X-all  from X backward

"1" and k are two values (user 2026-11-18): "1" needs no count, k does; merged, X-1 would be X-k with k = 1.
"What to report" is tied to the column in this grid (stop <-> 1, k; every <-> all), so it gets no field of its own
(agent's choice: a copy of the "all" bit would only change the initialization of a linear input).

Splits (decisions 2026-11-18): training on some cells, zero-shot tests on the others; every held-out cell has at least
2 trained cells in its row and in its column (check_split). The main split is the user's; split2 and split3 are the
agent's picks: each holds out one cell per column, no two in one row, and the three splits together hold out 9
different cells (all 8 new ones and A1; split3 has to hold out an existing task, since the "all" column's two new
cells are held out by the first two splits). "full" trains all 12 (the upper-bound comparison).

    main     END-k, X+all, X-1
    split2   BEGIN+1, X+k, X-all
    split3   END-1, X-k, BEGIN+all (A1)

Token modes (GridParams.token), all [phase one-hot 3 | rule code | k / k_scale], the rule code from the first query
step on:
    fields   [start 3 (BEGIN, END, X) | direction 2 (forward, backward) | how far 3 (1, k, all)]: 12 numbers
    onehot   one unit per cell (12): a held-out cell's unit is never trained, so it cannot be done by construction
    random   one fixed random vector per cell, of the fields code's size (8) and length (sqrt 3): Gaussian, normalized,
             drawn from GridParams.code_seed (the same codes in every run). Tells whether the network uses the fields'
             structure or only needs distinct codes
k / k_scale is the count of the k column (as A3's); 0 in the other columns.

Episodes (agent's defaults, decisions 2026-11-18): the environment, study and delay of tasks.route. X is one of the L
objects. A cell's episode is drawn by make_route_batch with the existing rule whose episode it shares (base_rule), so
the four existing cells draw exactly A1's, A3's, A5's and A2's episodes from the same random stream, then:
    X+k, X-k   k uniform on A3's range (k_range, clipped to 1 .. L), then X uniform among the objects whose target is
               on the route: x + k <= L + 1 forward, x - k >= 0 backward. A target on END / BEGIN is answered as such
               (as A2's last object)
    the others keep the drawn x (uniform 1 .. L) and k
Answers: single answers the item k (or 1) landmarks from the start; replays the items from the start to END (forward)
or BEGIN (backward), the start first (as A1, A5). The query lasts n_show + grid_oracle_steps + query_slack steps, the
worst case of the scripted controller as tasks.route.oracle_steps (equal for the four existing cells). Scoring is
tasks.route.score (GridBatch.replay says which kind of answer).

The scripted controller (GridOracle) is tasks.route_oracle.RouteOracle with the start item, the heading and the end of
the walk read from the cell's fields; everything else (walking, aligning jumps, rejoining after a deviation) is
RouteOracle's, so the four existing cells get the same labels as their rules.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from hpcpfc_lab.tasks.route import PHASES, RouteBatch, RouteParams, make_route_batch, oracle_steps
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOracle

STARTS = ("BEGIN", "END", "X")
DIRECTIONS = ("fwd", "bwd")                 # forward along v_out, backward along -v_in
DISTANCES = ("1", "k", "all")
ROWS = (("BEGIN", "fwd"), ("END", "bwd"), ("X", "fwd"), ("X", "bwd"))
TOKEN_MODES = ("fields", "onehot", "random")


@dataclass(frozen=True)
class GridCell:
    start: str          # STARTS
    direction: str      # DIRECTIONS
    dist: str           # DISTANCES

    def __post_init__(self):
        if (self.start, self.direction) not in ROWS or self.dist not in DISTANCES:
            raise ValueError(f"not a grid cell: {self}")

    @property
    def name(self) -> str:
        return f"{self.start}{'+' if self.direction == 'fwd' else '-'}{self.dist}"

    @property
    def row(self) -> int:
        return ROWS.index((self.start, self.direction))

    @property
    def col(self) -> int:
        return DISTANCES.index(self.dist)

    @property
    def replay(self) -> bool:
        """Reports every landmark it reaches (the "all" column)."""
        return self.dist == "all"

    @property
    def shown(self) -> bool:
        """The question shows the object X (the X rows)."""
        return self.start == "X"

    @property
    def sign(self) -> int:
        return 1 if self.direction == "fwd" else -1


CELLS = tuple(GridCell(s, d, n) for s, d in ROWS for n in DISTANCES)       # row-major
CELL_NAMES = tuple(c.name for c in CELLS)
CELL_BY_NAME = {c.name: c for c in CELLS}
EXISTING = {"A1": "BEGIN+all", "A2": "X+1", "A3": "BEGIN+k", "A5": "END-all"}      # rule -> cell
SPLITS = {
    "main": ("END-k", "X+all", "X-1"),
    "split2": ("BEGIN+1", "X+k", "X-all"),
    "split3": ("END-1", "X-k", "BEGIN+all"),
    "full": (),
}
CODE_DIM = len(STARTS) + len(DIRECTIONS) + len(DISTANCES)       # 8: the fields code; the random codes' size too
CODE_NORM = float(np.sqrt(3.0))                                 # length of a fields code (three ones)


def cell_of(cell) -> GridCell:
    return cell if isinstance(cell, GridCell) else CELL_BY_NAME[cell]


# ---- splits ---------------------------------------------------------------------------------------------------------

def check_split(held, min_trained: int = 2) -> None:
    """Raise unless every held-out cell has at least min_trained trained cells in its row and in its column."""
    held = [cell_of(c) for c in held]
    if len({c.name for c in held}) != len(held):
        raise ValueError(f"a cell is held out twice: {[c.name for c in held]}")
    out = {c.name for c in held}
    for c in held:
        row = [d for d in CELLS if d.row == c.row and d.name not in out]
        col = [d for d in CELLS if d.col == c.col and d.name not in out]
        if len(row) < min_trained or len(col) < min_trained:
            raise ValueError(f"held-out cell {c.name} has {len(row)} trained cells in its row and {len(col)} in its "
                             f"column (need {min_trained})")


def held_out(split: str) -> tuple:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {tuple(SPLITS)}")
    return SPLITS[split]


def trained_cells(split: str) -> tuple:
    """The trained cells of a split, in CELLS order."""
    held = held_out(split)
    check_split(held)
    return tuple(n for n in CELL_NAMES if n not in held)


def neighbours(cell) -> dict:
    """The other cells of a cell's row and of its column: {"row": names, "col": names}."""
    c = cell_of(cell)
    return {"row": tuple(d.name for d in CELLS if d.row == c.row and d != c),
            "col": tuple(d.name for d in CELLS if d.col == c.col and d != c)}


# ---- token ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GridParams:
    """token: the rule code (TOKEN_MODES, module docstring). code_seed: the seed of the random codes (every run of
    one code_seed gets the same codes)."""

    token: str = "fields"
    code_seed: int = 0

    def __post_init__(self):
        if self.token not in TOKEN_MODES:
            raise ValueError(f"unknown token mode {self.token!r}; expected one of {TOKEN_MODES}")

    @classmethod
    def from_dict(cls, d: dict) -> GridParams:
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})


def code_dim(mode: str) -> int:
    if mode not in TOKEN_MODES:
        raise ValueError(f"unknown token mode {mode!r}; expected one of {TOKEN_MODES}")
    return len(CELLS) if mode == "onehot" else CODE_DIM


def token_dim(mode: str) -> int:
    """[phase 3 | rule code | k]."""
    return len(PHASES) + code_dim(mode) + 1


def random_codes(code_seed: int) -> np.ndarray:
    """(12, CODE_DIM): one Gaussian vector per cell (CELLS order), normalized to CODE_NORM."""
    rng = np.random.default_rng(np.random.SeedSequence(int(code_seed), spawn_key=(91,)))
    c = rng.standard_normal((len(CELLS), CODE_DIM))
    return CODE_NORM * c / np.linalg.norm(c, axis=1, keepdims=True)


def cell_code(cell, gp: GridParams) -> np.ndarray:
    """The rule code of a cell (code_dim(gp.token),)."""
    c = cell_of(cell)
    if gp.token == "fields":
        out = np.zeros(CODE_DIM)
        out[STARTS.index(c.start)] = 1.0
        out[len(STARTS) + DIRECTIONS.index(c.direction)] = 1.0
        out[len(STARTS) + len(DIRECTIONS) + DISTANCES.index(c.dist)] = 1.0
        return out
    if gp.token == "onehot":
        out = np.zeros(len(CELLS))
        out[CELLS.index(c)] = 1.0
        return out
    return random_codes(gp.code_seed)[CELLS.index(c)]


def grid_token(T: int, B: int, n_study: int, t_query: int, cell, k: np.ndarray, prm: RouteParams,
               gp: GridParams) -> np.ndarray:
    """(T, B, token_dim(gp.token)): the phase one-hot on every step, the cell's code and k / k_scale from t_query on."""
    k_index = len(PHASES) + code_dim(gp.token)
    token = np.zeros((T, B, k_index + 1))
    token[:n_study, :, PHASES.index("study")] = 1.0
    token[n_study:t_query, :, PHASES.index("delay")] = 1.0
    token[t_query:, :, PHASES.index("query")] = 1.0
    token[t_query:, :, len(PHASES):k_index] = cell_code(cell, gp)
    token[t_query:, :, k_index] = np.asarray(k) / float(prm.k_scale)
    return token


# ---- episodes -------------------------------------------------------------------------------------------------------

def base_rule(cell) -> str:
    """The rule of tasks.route whose episodes a cell draws (module docstring): A2 for the X rows (X shown), A3 for the
    k column of BEGIN and END, A5 for END-all, A1 for the others."""
    c = cell_of(cell)
    if c.shown:
        return "A2"
    if c.dist == "k":
        return "A3"
    return "A5" if c.name == "END-all" else "A1"


def grid_oracle_steps(cell, L: int, prm: RouteParams) -> int:
    """Steps from t_act on that the scripted controller needs until its last answer, worst case (as
    tasks.route.oracle_steps; hop = prm.hop_steps): the first jump, the hops, the stop. "1": one hop; k: k <= L hops;
    "all" from BEGIN or END: L + 1 hops; from X: at most L hops (X is an object)."""
    c, hop = cell_of(cell), prm.hop_steps
    if c.dist == "1":
        return 2 + hop
    if c.dist == "k" or c.shown:
        return 2 + hop * L
    return 2 + hop * (L + 1)


def start_slots(cell, x_slot: np.ndarray, L: int) -> np.ndarray:
    """(B,) route slot of each episode's start: 0 (BEGIN), L + 1 (END) or X's."""
    c = cell_of(cell)
    if c.start == "BEGIN":
        return np.zeros_like(x_slot)
    if c.start == "END":
        return np.full_like(x_slot, L + 1)
    return np.asarray(x_slot).copy()


def cell_answers(cell, tokens: np.ndarray, x_slot: np.ndarray, k: np.ndarray,
                 strict: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What a cell answers on episodes (tokens (B, L + 2), X's slot, k): answers (B, n_max) padded with -1 (n_max
    L + 2 for the "all" column, else 1), n_ans (B,), target slot (B,) of a single answer (-1 for a replay).
    strict False: a target off the route (a cell asked with another cell's X or k, the error breakdown) gives answer
    and target -1 instead of an error; "k" with k = 0 is off the route too."""
    c = cell_of(cell)
    tokens = np.asarray(tokens)
    B, L = tokens.shape[0], tokens.shape[1] - 2
    s0 = start_slots(c, x_slot, L)
    if c.start == "X" and ((s0 < 1) | (s0 > L)).any():
        raise ValueError("X must be one of the objects (slots 1 .. L)")
    if c.replay:
        answers = np.full((B, L + 2), -1)
        n_ans = np.zeros(B, dtype=np.int64)
        for b in range(B):
            seq = tokens[b, s0[b]:] if c.sign > 0 else tokens[b, s0[b]::-1]
            answers[b, :len(seq)] = seq
            n_ans[b] = len(seq)
        return answers, n_ans, np.full(B, -1)
    hops = np.ones(B, dtype=np.int64) if c.dist == "1" else np.asarray(k, dtype=np.int64)
    target = s0 + c.sign * hops
    off = (target < 0) | (target > L + 1) | (hops < 1)
    if off.any():
        if strict:
            raise ValueError(f"{c.name}: a target off the route")
        target = np.where(off, -1, target)
    answers = np.where(target >= 0, tokens[np.arange(B), np.maximum(target, 0)], -1)[:, None]
    return answers, np.ones(B, dtype=np.int64), target


@dataclass
class GridBatch(RouteBatch):
    """B episodes of one (cell, L, delay): a RouteBatch whose rule is the cell's name (module docstring)."""

    cell: GridCell | None = None
    token_mode: str = "fields"
    target_slot: np.ndarray | None = field(default=None, repr=False)     # (B,) slot of a single answer, -1 replay

    @property
    def n_show(self) -> int:
        return int(self.cell.shown)

    @property
    def replay(self) -> bool:
        return self.cell.replay

    @property
    def oracle_cls(self):
        """The scripted controller tasks.route_rollout builds for this group."""
        return GridOracle


def make_grid_batch(cell, L: int, delay: int, B: int, rng: np.random.Generator, n_items: int, prm: RouteParams,
                    gp: GridParams = GridParams(), region: str = "train", items: str = "train",
                    E: np.ndarray | None = None, k_range: tuple | None = None, extra_slack: int = 0) -> GridBatch:
    """B fresh episodes of a grid cell (module docstring). Arguments as tasks.route.make_route_batch; k_range is the
    range of k of the k column (A3's meaning), ignored elsewhere."""
    c = cell_of(cell)
    base = base_rule(c)
    # the base rule's query length is corrected to the cell's (may be negative: the base rule walks further)
    extra = grid_oracle_steps(c, L, prm) - oracle_steps(base, L, prm) + int(extra_slack)
    b = make_route_batch(base, L, delay, B, rng, n_items, prm, region, items, E,
                         k_range=k_range if base == "A3" else None, extra_slack=extra)
    x_slot, k = b.x_slot.copy(), b.k.copy()
    obs = b.obs
    if c.shown and c.dist == "k":
        k_lo, k_hi = (1, L) if k_range is None else (max(1, int(k_range[0])), min(L, int(k_range[1])))
        if k_lo > k_hi:
            raise ValueError(f"k_range {k_range} is empty for L = {L}")
        k = rng.integers(k_lo, k_hi + 1, size=B)
        x_slot = rng.integers(1, L + 2 - k) if c.sign > 0 else rng.integers(k, L + 1)
        obs = obs.copy()
        obs[b.t_query] = b.tokens[np.arange(B), x_slot]
    if c.dist == "1":
        k = np.zeros(B, dtype=np.int64)
    answers, n_ans, target = cell_answers(c, b.tokens, x_slot, k)
    token = grid_token(b.T, B, b.n_study, b.t_query, c, k, prm, gp)
    kw = {f.name: getattr(b, f.name) for f in dataclasses.fields(RouteBatch)}
    kw.update(rule=c.name, x_slot=x_slot, k=k, obs=obs, answers=answers, n_ans=n_ans, token=token)
    return GridBatch(**kw, cell=c, token_mode=gp.token, target_slot=target)


# ---- what was executed: the error breakdown -------------------------------------------------------------------------

def visit_slots(cell, L: int, x_slot: int, k: int) -> tuple | None:
    """The route slots the cell's controller jumps onto, on track, in order: the start, then every landmark reached,
    up to where it stops (single answers) or the route's end (replay). None where the cell is not defined on the
    episode: an X row without X, the k column without k, a target off the route."""
    c = cell_of(cell)
    if c.shown and x_slot < 1:
        return None
    s0 = {"BEGIN": 0, "END": L + 1}.get(c.start, x_slot)
    if c.replay:
        end = L + 1 if c.sign > 0 else 0
        return tuple(range(s0, end + c.sign, c.sign))
    hops = 1 if c.dist == "1" else int(k)
    if hops < 1 or not 0 <= s0 + c.sign * hops <= L + 1:
        return None
    return tuple(s0 + c.sign * h for h in range(hops + 1))


def trajectory(batch: RouteBatch, cmd: np.ndarray, cue: np.ndarray) -> list[tuple]:
    """Per episode, the route slots of the landmarks jumped onto from t_act on (executed commands cmd (T, B) and cues
    cue (T, B) of the batch's own steps), in order, immediate repeats dropped (a jump back onto the landmark just
    reached repeats it); -1 for a cue that is stored nowhere on the route."""
    from hpcpfc_lab.model.mec import JUMP

    out = []
    for b in range(batch.B):
        steps = batch.t_act + np.flatnonzero(cmd[batch.t_act:, b] == JUMP)
        slots = []
        for t in steps:
            hit = np.flatnonzero(batch.tokens[b] == cue[t, b])
            s = int(hit[0]) if len(hit) else -1
            if not slots or slots[-1] != s:
                slots.append(s)
        out.append(tuple(slots))
    return out


def field_use(batch: RouteBatch, traj: list[tuple]) -> dict[str, list[str]]:
    """What each episode's executed trajectory says about the three fields:
        start      the first landmark jumped onto: "BEGIN", "END", "X" (X rows only), "other", or "none" (no jump)
        direction  from the first landmark to the second: "fwd" (next on the route), "bwd" (previous), "other",
                   "none" (fewer than two)
        hops       landmarks reached after the first, as a string ("0", "1", ...)."""
    L = batch.L
    start, direction, hops = [], [], []
    for b, tr in enumerate(traj):
        if not tr:
            start.append("none")
        elif tr[0] == 0:
            start.append("BEGIN")
        elif tr[0] == L + 1:
            start.append("END")
        elif batch.x_slot[b] >= 1 and tr[0] == batch.x_slot[b]:
            start.append("X")
        else:
            start.append("other")
        if len(tr) < 2:
            direction.append("none")
        else:
            d = tr[1] - tr[0]
            direction.append("fwd" if d == 1 else "bwd" if d == -1 else "other")
        hops.append(str(max(len(tr) - 1, 0)))
    return {"start": start, "direction": direction, "hops": hops}


def follows(batch: RouteBatch, traj: list[tuple]) -> dict[str, np.ndarray]:
    """{cell name: (B,) bool}: the executed trajectory is exactly that cell's controller's on the episode (visit_slots
    with the episode's X and k; a cell not defined on the episode never matches)."""
    out = {}
    for c in CELLS:
        out[c.name] = np.array([visit_slots(c, batch.L, int(batch.x_slot[b]), int(batch.k[b])) == tr
                                for b, tr in enumerate(traj)], dtype=bool)
    return out


def same_script(cell, L: int, x_slot: int, k: int, others) -> tuple:
    """The cells among others whose controller makes exactly the jumps of cell's on an episode (visit_slots with the
    episode's X and k; X <= 0 where the episode has none, k = 0 outside the k column). On such an episode the other
    cell's script also answers cell's question (score() reads the answer at the stop, or at every landmark reached
    for a replay), so a held-out cell can be right there without using its own code: e.g. X+all with X the last
    object jumps X -> END like X+1, X-1 with X the first object jumps X -> BEGIN like X-all, END-k with k = 1 is
    END-1."""
    own = visit_slots(cell, L, int(x_slot), int(k))
    if own is None:
        raise ValueError(f"{cell_of(cell).name} is not defined on this episode (L {L}, X {x_slot}, k {k})")
    return tuple(cell_of(o).name for o in others
                 if cell_of(o) != cell_of(cell) and visit_slots(o, L, int(x_slot), int(k)) == own)


# ---- the scripted controller ----------------------------------------------------------------------------------------

class GridOracle(RouteOracle):
    """RouteOracle with the start item, the heading and the end of the walk read from the batch's cell (module
    docstring)."""

    def __init__(self, batch: GridBatch, model, prm: ControllerParams = ControllerParams()):
        if not isinstance(batch, GridBatch):
            raise TypeError("GridOracle needs a GridBatch")
        super().__init__(batch, model, prm)

    def _start_item(self, i: int) -> int:
        start = self.batch.cell.start
        if start == "BEGIN":
            return self.BEGIN
        if start == "END":
            return self.END
        return int(self.x_item[i])

    def _heading(self, i: int, v_in: np.ndarray, v_out: np.ndarray) -> np.ndarray:
        return v_out if self.batch.cell.direction == "fwd" else -v_in

    def _finished(self, i: int, item: int) -> bool:
        c = self.batch.cell
        if c.dist == "all":
            return item == (self.END if c.direction == "fwd" else self.BEGIN)
        if c.dist == "k":
            return self.count[i] >= self.batch.k[i]
        return self.count[i] >= 1
