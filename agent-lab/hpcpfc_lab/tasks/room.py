"""Stage B of task spec v1.0 (3.2): a 2D room (rules B0-B4), batched episode generation.

One batch holds B episodes of the same rule, room side n, object count K and delay walk D_walk (so they share the
schedule). Room cells have local coordinates (i, j) in [0, n)^2 (i along x, j along y) and flat index c = i n + j;
the room's lower corner lies in the region's x-range and anywhere in y, and torus positions wrap.

    study   the snake route through the room (hpc.routes.snake_2d, x fast): step 0 at the lower corner, real move
            "stay"; steps 1 .. n^2 - 1: a real unit move, then the cell's content is seen. K distinct objects lie on
            distinct random cells, every other cell is FLOOR; every observation is written.
    delay   D_walk real unit moves, each uniform among the moves that keep the agent in the room; nothing is seen or
            written. The cell reached is "me".
    query   T_q steps driven by PFC's commands (move -1). The rule (and d, k for B2) are in the token from the first
            query step on. X (B1-B4) is shown at query step 0 and Y (B3, B4) at query step 1, as observations that
            are not written (as in stage A).

Rules (task spec 3.2; directions as in model.mec.MOVES: east +x, west -x, north +y, south -y):
    B0  what is here (an object or FLOOR)
    B1  where X is relative to me: (dx, dy) = X - me, two heads of 2 disp_max + 1 classes, right when both are
    B2  what lies k cells from X in direction d (an object or FLOOR); only targets inside the room: given X, (d, k)
        is uniform over the 2 (n - 1) pairs with k >= 1 inside the room
    B3  whether X or Y is nearer to me (Manhattan distance; no ties)
    B4  on which side of Y X lies, by the larger axis of X - Y (only |dx| != |dy|)
An episode that admits no valid question (B3, B4 with few objects) is drawn again as a whole.

Answer classes extend stage A's (tasks.seq: the V + 3 items, then A4's two binary classes), so both stages can share
one answer layout: then DIRECTIONS (east, west, north, south), DX, DY (dx, dy in -disp_max .. disp_max). B3 answers
on A4's two classes (NEAR: "X nearer", "Y nearer" = "X first", "Y first"; both read "X" / "Y"; user 2026-11-06 for
the training half). The target is (T, B, 2): column 0 the answer (B1: dx), column 1 B1's dy, -1 elsewhere.
Single answers are scored at the last query step (the oracle holds them from the step it reads them on).

The token is kept as integer fields (phase, rule, d, k) here; its vector code belongs to the training half of M3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from hpcpfc_lab.hpc.routes import snake_2d
from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import MOVES, STAY, move_index
from hpcpfc_lab.model.step import StepInput
from hpcpfc_lab.tasks.seq import PHASES, X_SHOWN_Q, Y_SHOWN_Q, _draw_items
from hpcpfc_lab.tasks.seq import n_answers as seq_n_answers

ROOM_RULES = ("B0", "B1", "B2", "B3", "B4")
NEAR = ("X nearer", "Y nearer")
DIRECTIONS = ("east", "west", "north", "south")
DIR_VEC = np.array(MOVES[:4], dtype=np.int64)        # unit vector of each direction (= move index 0 .. 3)
MAX_REDRAW = 1000

assert [move_index(v) for v in DIR_VEC] == [0, 1, 2, 3]


# ---- answer classes ---------------------------------------------------------------------------------------------

def answer_offsets(n_items: int, disp_max: int) -> dict[str, int]:
    """First answer index of each class block. B3's block ("near") is A4's binary classes; the stage-B blocks
    (directions, dx, dy) follow stage A's items and binary classes."""
    near = n_items + 3
    dirs = seq_n_answers(n_items)
    assert dirs - near == len(NEAR)
    dx = dirs + len(DIRECTIONS)
    dy = dx + 2 * disp_max + 1
    return {"items": 0, "near": near, "dirs": dirs, "dx": dx, "dy": dy, "end": dy + 2 * disp_max + 1}


def n_answers(n_items: int, disp_max: int) -> int:
    return answer_offsets(n_items, disp_max)["end"]


def answer_blocks(rule: str, n_items: int, disp_max: int) -> list[slice]:
    """The answer heads of a rule, one class block each (argmax-ed separately): B1 has two (dx, dy)."""
    off = answer_offsets(n_items, disp_max)
    blocks = {"B0": [slice(0, n_items + 3)], "B2": [slice(0, n_items + 3)],
              "B1": [slice(off["dx"], off["dy"]), slice(off["dy"], off["end"])],
              "B3": [slice(off["near"], off["dirs"])], "B4": [slice(off["dirs"], off["dx"])]}
    if rule not in blocks:
        raise ValueError(f"unknown rule {rule!r}")
    return blocks[rule]


def answer_mask(rule: str, n_items: int, disp_max: int) -> np.ndarray:
    """Legal answer classes of a rule, (n_answers,) bool."""
    m = np.zeros(n_answers(n_items, disp_max), dtype=bool)
    for blk in answer_blocks(rule, n_items, disp_max):
        m[blk] = True
    return m


def unit_move_index(v: np.ndarray) -> np.ndarray:
    """Move index (= direction index) of unit moves v (..., 2)."""
    hit = (np.asarray(v)[..., None, :] == DIR_VEC).all(axis=-1)
    if not hit.any(axis=-1).all():
        raise ValueError("not a unit move")
    return hit.argmax(axis=-1)


def direction_of(d: np.ndarray) -> np.ndarray:
    """Direction index (B,) of displacements d (B, 2) by the larger axis (|dx| != |dy| assumed)."""
    dx, dy = d[:, 0], d[:, 1]
    return np.where(np.abs(dx) > np.abs(dy), np.where(dx > 0, 0, 1), np.where(dy > 0, 2, 3))


def oracle_steps(rule: str, n: int) -> int:
    """Query steps the oracle's plan needs until its answer (inclusive), worst case over episodes in a room of side n.

    B0: the readout at query step 0 is of me -> 1.  B1: X is known from step 1: jump to X, read its address at
    step 2 -> 3.  B2: jump to X at step 1, k <= n - 1 moves, read -> k + 3 <= n + 2.  B3, B4: jump to X at step 1,
    to Y at step 2 (Y is known from step 2), answer at step 3 -> 4."""
    return {"B0": 1, "B1": 3, "B2": n + 2, "B3": 4, "B4": 4}[rule]


# ---- parameters and batch ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RoomParams:
    """Stage B settings (task spec 3.2, 5).

    sides, n_objects, walks:  the load knobs n, K and D_walk
    regions:                  x-range [lo, hi) of the room's cells per region name (y anywhere)
    item_sets:                object index range [lo, hi) per set name (as tasks.seq.SeqParams; a set with fewer
                              than K objects contributes all of them and the rest come from outside it)
    resample_sets:            item sets whose episodes get fresh object embeddings (variant resample_items)
    query_slack:              T_q = oracle_steps(rule, n) + query_slack
    disp_max:                 dx, dy classes run over -disp_max .. disp_max (>= max(sides) - 1)
    """

    sides: tuple = (5, 7, 9)
    n_objects: tuple = (2, 4, 8, 16, 24)
    walks: tuple = (0, 5, 20)
    regions: dict = field(default_factory=lambda: {"train": (0, 30), "test": (30, 60)})
    item_sets: dict = field(default_factory=lambda: {"train": (0, 80), "test": (80, 100)})
    resample_sets: tuple = ()
    query_slack: int = 4
    disp_max: int = 8

    @classmethod
    def from_dict(cls, d: dict) -> RoomParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("regions", "item_sets"):
            if k in kw:
                kw[k] = {name: tuple(int(c) for c in v) for name, v in kw[k].items()}
        for k in ("sides", "n_objects", "walks"):
            if k in kw:
                kw[k] = tuple(int(c) for c in kw[k])
        if "resample_sets" in kw:
            kw["resample_sets"] = tuple(kw["resample_sets"])
        return cls(**kw)


@dataclass
class RoomBatch:
    """B stage-B episodes of one (rule, n, K, D_walk). Step arrays are (T, B); cells are local flat indices."""

    rule: str
    n: int
    K: int
    D_walk: int
    n_items: int
    side: int
    disp_max: int
    lower: np.ndarray        # (B, 2) torus position of local cell (0, 0)
    cells: np.ndarray        # (B, n * n) item on each cell (objects or FLOOR)
    route: np.ndarray        # (n * n, 2) local positions of the study route
    walk: np.ndarray         # (B, D_walk + 1, 2) local positions of the delay walk (from the route's end)
    x_cell: np.ndarray       # (B,) cell of X (B1-B4), else -1
    y_cell: np.ndarray       # (B,) cell of Y (B3, B4), else -1
    d: np.ndarray            # (B,) B2's direction index, else -1
    k: np.ndarray            # (B,) B2's k, else 0
    T_q: int
    obs: np.ndarray          # (T, B) item seen, -1 none
    move: np.ndarray         # (T, B) real move index, -1 = PFC's command
    write: np.ndarray        # (T, B) bool
    target: np.ndarray       # (T, B, 2) answer target(s), -1 = not scored
    n_from_set: int          # objects per episode drawn from the requested item set (< K if the set is too small)

    @property
    def B(self) -> int:
        return self.lower.shape[0]

    @property
    def t_query(self) -> int:
        return self.n * self.n + self.D_walk

    @property
    def T(self) -> int:
        return self.t_query + self.T_q

    @property
    def me(self) -> np.ndarray:
        """(B, 2) local position at the end of the delay."""
        return self.walk[:, -1]

    def phase(self, t: int) -> str:
        return "study" if t < self.n * self.n else ("delay" if t < self.t_query else "query")

    def token_fields(self, t: int) -> dict:
        """The task token at step t as integers: phase, and in the query phase the rule, d and k."""
        ph = self.phase(t)
        out = {"phase": PHASES.index(ph)}
        if ph == "query":
            out.update(rule=ROOM_RULES.index(self.rule), d=self.d, k=self.k)
        return out

    def local(self, cells: np.ndarray) -> np.ndarray:
        """Local positions (B, 2) of flat cells (B,)."""
        cells = np.asarray(cells)
        return np.stack([cells // self.n, cells % self.n], axis=-1)

    def to_torus(self, local: np.ndarray) -> np.ndarray:
        """Torus positions (B, 2) of local positions (B, 2) (they may lie outside the room)."""
        return np.mod(self.lower + np.asarray(local), self.side)

    def to_local(self, pos: np.ndarray) -> np.ndarray:
        """Local positions (B, 2) of torus positions (B, 2): the room's displacement, in [-side / 2, side / 2)."""
        return np.mod(np.asarray(pos) - self.lower + self.side // 2, self.side) - self.side // 2

    def in_room(self, pos: np.ndarray) -> np.ndarray:
        """(B,) whether torus positions (B, 2) lie inside the room."""
        loc = self.to_local(pos)
        return ((loc >= 0) & (loc < self.n)).all(axis=-1)

    def item_at(self, local: np.ndarray) -> np.ndarray:
        """Item (B,) on local positions (B, 2) inside the room."""
        local = np.asarray(local)
        return self.cells[np.arange(self.B), local[:, 0] * self.n + local[:, 1]]

    def cell_of_item(self, items: np.ndarray) -> np.ndarray:
        """Cell (B,) of objects (B,), -1 if the item is not one of the episode's objects (FLOOR included)."""
        items = np.asarray(items).reshape(-1, 1)
        hit = (self.cells == items) & (items != special_tokens(self.n_items)["FLOOR"])
        return np.where(hit.any(axis=1), hit.argmax(axis=1), -1)

    def step_input(self, t: int, E: torch.Tensor | None = None, device=None) -> StepInput:
        def ten(a, dtype):
            return torch.as_tensor(a, dtype=dtype, device=device)
        q = self.phase(t) == "query"
        return StepInput(t, ten(self.obs[t], torch.long), ten(self.move[t], torch.long), ten(self.write[t], torch.bool),
                         None, torch.full((self.B,), q, dtype=torch.bool, device=device), E)


# ---- generation -------------------------------------------------------------------------------------------------

def delay_walk(rng: np.random.Generator, start: np.ndarray, n: int, steps: int) -> np.ndarray:
    """Random walks of unit moves inside [0, n)^2 (as hpc.routes.random_walk, batched): each step uniform among the
    moves that stay inside. start (B, 2); returns (B, steps + 1, 2)."""
    B = start.shape[0]
    out = np.zeros((B, steps + 1, 2), dtype=np.int64)
    out[:, 0] = start
    pos = start.copy()
    for s in range(steps):
        cand = pos[:, None, :] + DIR_VEC[None]
        ok = ((cand >= 0) & (cand < n)).all(axis=-1)
        u = rng.random(B) * ok.sum(axis=1)
        pick = (np.cumsum(ok, axis=1) > u[:, None]).argmax(axis=1)
        pos = cand[np.arange(B), pick]
        out[:, s + 1] = pos
    return out


def _layout(rng: np.random.Generator, B: int, n: int, K: int, item_set: tuple, n_items: int):
    """Objects on K distinct random cells, FLOOR elsewhere: cells (B, n * n), object cells (B, K), n_from_set."""
    items, n_from_set = _draw_items(rng, B, K, item_set, n_items)
    obj_cells = rng.random((B, n * n)).argsort(axis=1)[:, :K]
    cells = np.full((B, n * n), special_tokens(n_items)["FLOOR"])
    np.put_along_axis(cells, obj_cells, items, axis=1)
    return cells, obj_cells, n_from_set


def _pick_pair(rng: np.random.Generator, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A uniformly drawn valid ordered pair (i, j) per row of valid (B, K, K); ok (B,) False where none is valid."""
    B, K, _ = valid.shape
    flat = valid.reshape(B, K * K)
    ok = flat.any(axis=1)
    score = np.where(flat, rng.random((B, K * K)), -1.0)
    idx = score.argmax(axis=1)
    return idx // K, idx % K, ok


def make_room_batch(rule: str, n: int, K: int, D_walk: int, B: int, rng: np.random.Generator, n_items: int,
                    side: int, region: tuple, item_set: tuple, query_slack: int = 4, disp_max: int = 8) -> RoomBatch:
    """B fresh episodes of rule `rule` in rooms of side n with K objects and a delay walk of D_walk steps, the room
    inside the x-range `region` of the torus."""
    if rule not in ROOM_RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {ROOM_RULES}")
    if not 2 <= K <= n * n:
        raise ValueError(f"need 2 <= K <= n^2, got K = {K}, n = {n}")
    if n - 1 > disp_max:
        raise ValueError(f"room side {n} needs disp_max >= {n - 1}, got {disp_max}")
    lo, hi = region
    if hi - lo < n:
        raise ValueError(f"region {region} is narrower than the room ({n})")

    route = snake_2d(n)
    lower = np.zeros((B, 2), dtype=np.int64)
    cells = np.zeros((B, n * n), dtype=np.int64)
    walk = np.zeros((B, D_walk + 1, 2), dtype=np.int64)
    x_cell, y_cell = np.full(B, -1), np.full(B, -1)
    d, k = np.full(B, -1), np.zeros(B, dtype=np.int64)
    n_from_set = K
    todo = np.arange(B)
    for _ in range(MAX_REDRAW):
        m = len(todo)
        lower[todo] = np.stack([rng.integers(lo, hi - n + 1, size=m), rng.integers(0, side, size=m)], axis=1)
        c, obj, n_from_set = _layout(rng, m, n, K, item_set, n_items)
        cells[todo] = c
        walk[todo] = delay_walk(rng, np.broadcast_to(route[-1], (m, 2)).copy(), n, D_walk)
        ok = np.ones(m, dtype=bool)
        if rule in ("B1", "B2"):
            x_cell[todo] = obj[np.arange(m), rng.integers(0, K, size=m)]
        if rule == "B2":
            xl = np.stack([x_cell[todo] // n, x_cell[todo] % n], axis=1)
            room_left = np.stack([n - 1 - xl[:, 0], xl[:, 0], n - 1 - xl[:, 1], xl[:, 1]], axis=1)  # per direction
            u = rng.integers(0, 2 * (n - 1), size=m)          # one of the 2 (n - 1) valid (d, k) pairs
            cum = np.cumsum(room_left, axis=1)
            d[todo] = (cum > u[:, None]).argmax(axis=1)
            k[todo] = u - np.where(d[todo] > 0, cum[np.arange(m), np.maximum(d[todo] - 1, 0)], 0) + 1
        if rule in ("B3", "B4"):
            ol = np.stack([obj // n, obj % n], axis=-1)       # (m, K, 2)
            if rule == "B3":
                dist = np.abs(ol - walk[todo, -1][:, None, :]).sum(axis=-1)
                valid = dist[:, :, None] != dist[:, None, :]
            else:
                dd = np.abs(ol[:, :, None, :] - ol[:, None, :, :])
                valid = dd[..., 0] != dd[..., 1]
            valid &= ~np.eye(K, dtype=bool)[None]
            i, j, ok = _pick_pair(rng, valid)
            x_cell[todo] = obj[np.arange(m), i]
            y_cell[todo] = obj[np.arange(m), j]
        todo = todo[~ok]
        if len(todo) == 0:
            break
    else:
        raise RuntimeError(f"no valid {rule} question after {MAX_REDRAW} draws (n = {n}, K = {K})")

    rows = np.arange(B)
    me = walk[:, -1]
    xl = np.stack([x_cell // n, x_cell % n], axis=1)
    yl = np.stack([y_cell // n, y_cell % n], axis=1)

    T_q = oracle_steps(rule, n) + query_slack
    n_study = n * n
    t_query = n_study + D_walk
    T = t_query + T_q
    obs = np.full((T, B), -1)
    move = np.full((T, B), -1)
    write = np.zeros((T, B), dtype=bool)
    obs[:n_study] = cells[:, route[:, 0] * n + route[:, 1]].T
    write[:n_study] = True
    move[0] = STAY
    move[1:n_study] = unit_move_index(np.diff(route, axis=0))[:, None]
    move[n_study:t_query] = unit_move_index(np.diff(walk, axis=1)).T
    if x_cell[0] >= 0:
        obs[t_query + X_SHOWN_Q] = cells[rows, x_cell]
    if y_cell[0] >= 0:
        obs[t_query + Y_SHOWN_Q] = cells[rows, y_cell]

    off = answer_offsets(n_items, disp_max)
    target = np.full((T, B, 2), -1)
    if rule == "B0":
        target[-1, :, 0] = cells[rows, me[:, 0] * n + me[:, 1]]
    elif rule == "B1":
        disp = xl - me
        target[-1, :, 0] = off["dx"] + disp_max + disp[:, 0]
        target[-1, :, 1] = off["dy"] + disp_max + disp[:, 1]
    elif rule == "B2":
        end = xl + k[:, None] * DIR_VEC[d]
        target[-1, :, 0] = cells[rows, end[:, 0] * n + end[:, 1]]
    elif rule == "B3":
        dist_x = np.abs(xl - me).sum(axis=1)
        dist_y = np.abs(yl - me).sum(axis=1)
        target[-1, :, 0] = off["near"] + np.where(dist_x < dist_y, 0, 1)
    else:
        target[-1, :, 0] = off["dirs"] + direction_of(xl - yl)

    return RoomBatch(rule=rule, n=n, K=K, D_walk=D_walk, n_items=n_items, side=side, disp_max=disp_max, lower=lower,
                     cells=cells, route=route, walk=walk, x_cell=x_cell, y_cell=y_cell, d=d, k=k, T_q=T_q, obs=obs,
                     move=move, write=write, target=target, n_from_set=n_from_set)
