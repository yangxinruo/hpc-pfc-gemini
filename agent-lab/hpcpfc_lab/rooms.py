"""Many rooms on one scaffold: the training and test regions of the grid range, and which room each training batch
uses (docs/decisions.md, 2026-10-06, multi-room I-query; the setting confirmed with the user).

A room is a Box of the config's size (t1.env_size) with some lower corner. Rooms of the same size share everything but
their route positions, so a trial (route indices of start and destination, direction, k, placement) means the same in
every room; only the grid codes differ. A region is a set of allowed lower corners, per axis either
    (lo, hi)    the room lies inside [lo, hi) on that axis (unwrapped coordinates): lower in lo .. hi - size
    None        any lower corner on that axis, 0 .. side - 1 (the room may wrap around the ring / torus)
Training rooms come from the training region, test rooms from the test region; the two regions cover disjoint
positions (t1_rooms_check), so the grid codes of the test rooms never occur during training.

RoomSchedule: the room of each training batch, from the "rooms" stream (so the training stream draws the same queries
and placements as a single-room run of the same seed): a new room per batch (n_train_rooms None) or a fixed pool of
n_train_rooms rooms drawn once, one of them per batch.

Evaluation rooms (validation during training, the final test) come from the "eval_rooms" stream, one SeedSequence child
per set (EVAL_SETS), so they depend only on the seed, the regions and the set's size; room i of a set also gets its own
child for its placements and queries, so different rooms hold different trials.

Nothing here imports the task modules: a world is t1_rnn.World (a dataclass with conf, room and streams).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.hpc.routes import Box
from hpcpfc_lab.pfc.bridge import Room
from hpcpfc_lab.t1_task import env_route

# Evaluation room sets, in the order of their eval_rooms children (index = spawn key).
EVAL_SETS = ("val_train", "val_test", "test_train", "test_test", "train_rooms")


def _region(value) -> tuple | None:
    if value is None:
        return None
    out = []
    for ax in value:
        if ax is None:
            out.append(None)
        else:
            lo, hi = (int(c) for c in ax)
            if hi <= lo:
                raise ValueError(f"a region axis needs lo < hi, got {ax}")
            out.append((lo, hi))
    return tuple(out)


@dataclass(frozen=True)
class RoomsParams:
    """train_region / test_region: per axis (lo, hi) or None (see the module docstring); train_region None: rooms off,
    every trial in the config's room (t1.env_lower). n_train_rooms: None for a new room every batch, else a fixed pool.
    n_val_rooms: rooms per region of the validation during training (each with n_val_per_k // n_val_rooms queries per
    k); n_test_rooms / n_per_k_room: rooms per region and queries per k per room of the final evaluation (t1_rooms)."""

    train_region: tuple | None = None
    test_region: tuple | None = None
    n_train_rooms: int | None = None
    n_val_rooms: int = 4
    n_test_rooms: int = 8
    n_per_k_room: int = 50

    def __post_init__(self):
        object.__setattr__(self, "train_region", _region(self.train_region))
        object.__setattr__(self, "test_region", _region(self.test_region))
        if self.train_region is not None and self.test_region is None:
            raise ValueError("rooms: a training region needs a test region")
        if self.n_train_rooms is not None and self.n_train_rooms < 1:
            raise ValueError(f"rooms.n_train_rooms must be >= 1 or null, got {self.n_train_rooms}")
        for name in ("n_val_rooms", "n_test_rooms", "n_per_k_room"):
            if getattr(self, name) < 1:
                raise ValueError(f"rooms.{name} must be >= 1, got {getattr(self, name)}")

    @property
    def on(self) -> bool:
        return self.train_region is not None


@dataclass(frozen=True)
class Region:
    """Allowed lower corners of rooms of side `size` on a grid range of `side` positions per axis."""

    bounds: tuple
    dim: int
    size: int
    side: int

    def __post_init__(self):
        if len(self.bounds) != self.dim:
            raise ValueError(f"a region needs one entry per axis (dim {self.dim}), got {self.bounds}")
        for ax in self.bounds:
            if ax is not None and ax[1] - ax[0] < self.size:
                raise ValueError(f"region axis {ax} is narrower than the room ({self.size})")

    @classmethod
    def of(cls, bounds, world) -> Region:
        box = world.room.box
        return cls(_region(bounds), box.dim, box.size, world.room.grid.side)

    def axis_lowers(self, a: int) -> np.ndarray:
        ax = self.bounds[a]
        return np.arange(self.side) if ax is None else np.arange(ax[0], ax[1] - self.size + 1)

    @property
    def n_lowers(self) -> int:
        return int(np.prod([len(self.axis_lowers(a)) for a in range(self.dim)]))

    def lowers(self) -> np.ndarray:
        """Every allowed lower corner, (n_lowers, dim)."""
        axes = np.meshgrid(*(self.axis_lowers(a) for a in range(self.dim)), indexing="ij")
        return np.stack([g.reshape(-1) for g in axes], axis=1)

    def draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n lower corners, uniform over the allowed ones, (n, dim): one rng.integers call per axis."""
        cols = [self.axis_lowers(a)[rng.integers(0, len(self.axis_lowers(a)), size=n)] for a in range(self.dim)]
        return np.stack(cols, axis=1)

    def contains_room(self, lower) -> bool:
        lower = np.atleast_1d(np.asarray(lower, dtype=np.int64))
        return all(lower[a] in set(self.axis_lowers(a).tolist()) for a in range(self.dim))

    def covered(self, grid) -> np.ndarray:
        """Flat (wrapped) positions covered by at least one room of the region, sorted. The rooms' lower corners form
        a product over axes, so the union is the product of the per-axis unions."""
        per_axis = []
        for a in range(self.dim):
            lo = self.axis_lowers(a)
            per_axis.append(np.unique(np.mod(lo[:, None] + np.arange(self.size)[None, :], self.side)))
        axes = np.meshgrid(*per_axis, indexing="ij")
        pos = np.stack([g.reshape(-1) for g in axes], axis=1)
        return np.unique(grid.flatten(pos if self.dim == 2 else pos[:, 0]))


def room_positions(box: Box, grid) -> np.ndarray:
    """Flat (wrapped) positions of a room's route, (L,)."""
    route = env_route(box)
    return grid.flatten(route if box.dim == 2 else route[:, 0])


def with_room(world, lower, cache: dict | None = None, **streams):
    """The world with its room moved to `lower` (same scaffold, vocabulary and size; route and place states rebuilt
    there) and, optionally, some streams replaced (name=SeedSequence). cache: lower corner -> Room, reused when given.
    Cached tensors of the world (attributes starting with "_", e.g. t1_query.vocab_t) are carried over."""
    box = world.room.box
    lower = tuple(int(c) for c in np.atleast_1d(lower))
    room = cache.get(lower) if cache is not None else None
    if room is None:
        room = Room.build(world.room.scaffold, Box(box.dim, box.size, lower), world.room.pinv_cutoff)
        if cache is not None:
            cache[lower] = room
    new = dataclasses.replace(world, room=room, streams={**world.streams, **streams} if streams else world.streams)
    for k, v in world.__dict__.items():
        if k.startswith("_"):
            new.__dict__[k] = v
    return new


class RoomSchedule:
    """The room of every training batch (see the module docstring). rng: the "rooms" stream (default: a fresh one
    from the world, i.e. the same draws every time); its state goes into the training checkpoint."""

    def __init__(self, world, rng: np.random.Generator | None = None):
        p = world.conf.rooms
        if not p.on:
            raise ValueError("rooms are off (rooms.train_region is null)")
        self.world = world
        self.region = Region.of(p.train_region, world)
        self.rng = world.rng("rooms") if rng is None else rng
        self.pool = None if p.n_train_rooms is None else self.region.draw(p.n_train_rooms, self.rng)
        self._cache: dict = {}

    def next_lower(self) -> np.ndarray:
        if self.pool is None:
            return self.region.draw(1, self.rng)[0]
        return self.pool[self.rng.integers(0, len(self.pool))]

    def next_world(self):
        return with_room(self.world, self.next_lower(), cache=self._cache if self.pool is not None else None)


def eval_seq(world, set_index: int, *key: int) -> np.random.SeedSequence:
    """Child of the eval_rooms stream for set set_index (EVAL_SETS) and an optional further key."""
    ss = world.streams["eval_rooms"]
    return np.random.SeedSequence(ss.entropy, spawn_key=tuple(ss.spawn_key) + (set_index,) + tuple(key))


def eval_lowers(world, name: str, n: int) -> np.ndarray:
    """Lower corners of evaluation set `name` (EVAL_SETS; not "train_rooms"), (n, dim)."""
    p = world.conf.rooms
    region = p.train_region if name.endswith("_train") else p.test_region
    return Region.of(region, world).draw(n, np.random.default_rng(eval_seq(world, EVAL_SETS.index(name), 0)))


def eval_worlds(world, name: str, lowers, stream: str) -> list:
    """One world per room of evaluation set `name`, room i with its own `stream` ("val" or "test") child."""
    j = EVAL_SETS.index(name)
    return [with_room(world, lo, **{stream: eval_seq(world, j, i + 1)}) for i, lo in enumerate(lowers)]


def validation_sets(world, make_val) -> dict[str, list]:
    """{"val": [(world, batch)] in training-region rooms, "val_test": [...] in test-region rooms}; make_val(world)
    builds a room's validation batch."""
    n = world.conf.rooms.n_val_rooms
    out = {}
    for key, name in (("val", "val_train"), ("val_test", "val_test")):
        out[key] = [(w, make_val(w)) for w in eval_worlds(world, name, eval_lowers(world, name, n), "val")]
    return out


def mean_nested(ds: list[dict]) -> dict:
    """Element-wise mean of dicts of floats (nested dicts allowed; the same keys in every one)."""
    out = {}
    for k, v in ds[0].items():
        out[k] = mean_nested([d[k] for d in ds]) if isinstance(v, dict) else float(np.mean([d[k] for d in ds]))
    return out


def quick_eval_sets(quick_eval, model, sets: dict[str, list]) -> dict:
    """quick_eval(model, world, batch) averaged over the rooms of every validation set (equal-sized batches)."""
    return {key: mean_nested([quick_eval(model, w, b) for w, b in pairs]) for key, pairs in sets.items()}
