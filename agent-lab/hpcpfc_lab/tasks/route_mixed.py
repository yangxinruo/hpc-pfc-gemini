"""Mixed batches of route episodes (v3-M3): episodes of different rules, lengths and delays in one batch.

A mixed batch stacks groups along the batch axis; a group is a RouteBatch (one rule, L and delay, tasks.route).
Episodes are left-aligned in time: every episode starts at t = 0 with its study, and the shorter ones are padded at
the end with idle steps (real move "stay", nothing seen or written, a zero token, not in the query phase). Three masks
say what a step is for its episode:

    valid[t, b]   one of the episode's own steps (False on padding); losses and scores use only these
    query[t, b]   the episode's query phase, the step that shows X included (StepInput.query: where a lesion applies)
    act[t, b]     PFC's command drives MEC (t >= the group's t_act): the steps the command loss is taken on. The
                  step that shows X (A2, B2) is held by the task, PFC's command has no effect there and no label

The token is the route tasks' own (tasks.route: TOKEN_DIM numbers), so nothing is added here.

v3-M4: a group may also be a tasks.route_space.SpaceBatch (rules B1, B3, B4; their delays are
tasks.route_space.delays_of). Its token has three more numbers (the rule bits of B1, B3, B4); in a batch with such
groups the tokens of the six old rules are padded with zeros to that length, which is what tasks.route_space defines
them to be. A batch of the six old rules alone is what it was (same episodes, same token).

Embeddings: a group of an item set in RouteParams.resample_sets has its own object embeddings per episode; a group
of a fixed set has none. If any group of a batch has them, every episode gets an embedding (the fixed E for the groups
without), since step() takes one tensor for the whole batch.

Sampling (training): each episode draws a (rule, L, delay) uniformly from the combinations; episodes of the same
combination form a group. B0's delay is the number of carried segments. B2: the spec forces a fraction b2_far_frac of
a batch to have an answer that is not X's neighbour on the route, rounded up; groups here hold one or two episodes,
so the forced count of a group is rounded at random instead (floor or ceiling, with the expectation b2_far_frac * B).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.model.step import StepInput
from hpcpfc_lab.tasks.route import TOKEN_DIM, RouteBatch, RouteParams, make_route_batch
from hpcpfc_lab.tasks.route_space import SPACE_RULES, SpaceBatch, SpaceParams, delays_of, make_space_batch


@dataclass
class RouteMixedBatch:
    """Groups stacked along the batch axis, left-aligned and padded at the end. Step arrays are (T, B)."""

    groups: list[RouteBatch | SpaceBatch]
    n_items: int
    start: np.ndarray        # (B, 2) cell each episode starts on
    obs: np.ndarray          # (T, B) item seen, -1 none
    move: np.ndarray         # (T, B) real move index, -1 = PFC's command
    write: np.ndarray        # (T, B) bool
    token: np.ndarray        # (T, B, TOKEN_DIM), or TOKEN_DIM_SPACE with groups of B1, B3, B4
    query: np.ndarray        # (T, B) bool
    act: np.ndarray          # (T, B) bool
    valid: np.ndarray        # (T, B) bool
    E: np.ndarray | None = None      # (B, n_items + 3, N_s) per-episode embedding; None = the fixed E everywhere
    env: np.ndarray | None = None    # (T, B) int64 environment id per step (context tasks); None = single env 0
    env_bank: np.ndarray | None = None  # (B, 2) int64 [E1, E2] per episode for PFC active context selection
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def B(self) -> int:
        return self.start.shape[0]

    @property
    def T(self) -> int:
        return self.obs.shape[0]

    @property
    def slices(self) -> list[slice]:
        out, lo = [], 0
        for g in self.groups:
            out.append(slice(lo, lo + g.B))
            lo += g.B
        return out

    def group_index(self) -> np.ndarray:
        """(B,) index of each episode's group."""
        return np.concatenate([np.full(g.B, i) for i, g in enumerate(self.groups)])

    def _tensors(self, dtype, device) -> dict:
        key = (dtype, str(device))
        if key not in self._cache:
            ten = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
            self._cache.clear()
            self._cache[key] = {"obs": ten(self.obs, torch.long), "move": ten(self.move, torch.long),
                                "write": ten(self.write, torch.bool), "token": ten(self.token, dtype),
                                "query": ten(self.query, torch.bool),
                                "E": None if self.E is None else ten(self.E, dtype),
                                "env": None if self.env is None else ten(self.env, torch.long),
                                "env_bank": None if self.env_bank is None else ten(self.env_bank, torch.long)}
        return self._cache[key]

    def step_input(self, t: int, dtype=torch.float64, device=None) -> StepInput:
        c = self._tensors(dtype, device)
        env_t = None if c["env"] is None else c["env"][t]
        return StepInput(t, c["obs"][t], c["move"][t], c["write"][t], c["token"][t], c["query"][t], c["E"],
                         env=env_t, env_bank=c["env_bank"])


def merge_routes(groups: list[RouteBatch | SpaceBatch], E_fixed: np.ndarray | None = None,
                 token_dim: int | None = None) -> RouteMixedBatch:
    """Stack RouteBatches and SpaceBatches (same n_items) into one left-aligned, padded batch.
    E_fixed: the model's embedding (n_items + 3, N_s), needed when some groups have per-episode embeddings and others
    do not (those get the fixed one). token_dim: the tokens are padded with zeros to this length (None: the longest
    token among the groups, i.e. TOKEN_DIM for the six old rules alone)."""
    if not groups:
        raise ValueError("no groups to merge")
    n_items = groups[0].n_items
    if any(g.n_items != n_items for g in groups):
        raise ValueError("groups differ in n_items")
    T = max(g.T for g in groups)
    n_tok = max(g.token.shape[-1] for g in groups) if token_dim is None else int(token_dim)
    if any(g.token.shape[-1] > n_tok for g in groups):
        raise ValueError(f"token_dim {n_tok} is shorter than a group's token")

    def pad(a, fill):
        out = np.full((T,) + a.shape[1:], fill, dtype=a.dtype)
        out[:a.shape[0]] = a
        return out

    def pad_token(a):
        out = np.zeros((T, a.shape[1], n_tok), dtype=a.dtype)
        out[:a.shape[0], :, :a.shape[2]] = a
        return out

    obs, move, write, token, query, act, valid = ([] for _ in range(7))
    for g in groups:
        obs.append(pad(g.obs, -1))
        move.append(pad(g.move, STAY))
        write.append(pad(g.write, False))
        token.append(pad_token(g.token))
        steps = np.arange(g.T)[:, None]
        own = np.ones((g.T, g.B), dtype=bool)
        query.append(pad(own & (steps >= g.t_query), False))
        act.append(pad(own & (steps >= g.t_act), False))
        valid.append(pad(own, False))

    E = None
    if any(g.E is not None for g in groups):
        if E_fixed is None and any(g.E is None for g in groups):
            raise ValueError("some groups have per-episode embeddings and others none: pass the fixed embedding")
        E = np.concatenate([np.broadcast_to(E_fixed, (g.B,) + np.shape(E_fixed)) if g.E is None else g.E
                            for g in groups])
    env = None
    if any(getattr(g, "env", None) is not None for g in groups):
        envs = []
        for g in groups:
            ge = getattr(g, "env", None)
            if ge is None:
                envs.append(np.zeros((T, g.B), dtype=np.int64))
            else:
                out_e = np.empty((T, g.B), dtype=np.int64)
                out_e[:g.T] = ge
                if g.T < T:
                    out_e[g.T:] = ge[-1:]
                envs.append(out_e)
        env = np.concatenate(envs, axis=1)
    env_bank = None
    if any(getattr(g, "env_bank", None) is not None for g in groups):
        banks = []
        for g in groups:
            gb = getattr(g, "env_bank", None)
            banks.append(np.zeros((g.B, 2), dtype=np.int64) if gb is None else np.asarray(gb, dtype=np.int64))
        env_bank = np.concatenate(banks, axis=0)
    cat = lambda xs: np.concatenate(xs, axis=1)
    return RouteMixedBatch(groups=list(groups), n_items=n_items, start=np.concatenate([g.start for g in groups]),
                           obs=cat(obs), move=cat(move), write=cat(write), token=cat(token), query=cat(query),
                           act=cat(act), valid=cat(valid), E=E, env=env, env_bank=env_bank)


def rule_delays(rule: str, prm: RouteParams, sp: SpaceParams | None = None) -> tuple:
    """The values of a rule's delay: prm.delays; for B0 prm.b0_segments (carried sites); for B1, B3, B4
    tasks.route_space.delays_of (B1, B3: carried sites)."""
    if rule in SPACE_RULES:
        return delays_of(rule, prm, SpaceParams() if sp is None else sp)
    return tuple(prm.b0_segments if rule == "B0" else prm.delays)


def route_combos(rules, lengths, prm: RouteParams, sp: SpaceParams | None = None) -> list[tuple]:
    """Every (rule, L, delay) of the rules and lengths (rule_delays)."""
    return [(r, int(L), int(d)) for r in rules for L in lengths for d in rule_delays(r, prm, sp)]


def sample_route_groups(rng: np.random.Generator, combos: list[tuple], B: int, n_items: int, prm: RouteParams,
                        region: str = "train", items: str = "train", E: np.ndarray | None = None,
                        k_range: tuple | None = None, sp: SpaceParams | None = None) -> list[RouteBatch | SpaceBatch]:
    """B fresh episodes, each with a (rule, L, delay) drawn uniformly from `combos`, grouped by combination.
    E: the model's embedding (needed for a resampled item set). k_range: A3's range of k (make_route_batch).
    sp: the settings of B1, B3, B4 (tasks.route_space.SpaceParams; None: its defaults)."""
    counts = np.bincount(rng.integers(len(combos), size=int(B)), minlength=len(combos))
    groups = []
    for (rule, L, delay), n in zip(combos, counts):
        if n == 0:
            continue
        if rule in SPACE_RULES:
            groups.append(make_space_batch(rule, L, delay, int(n), rng, n_items, prm,
                                           SpaceParams() if sp is None else sp, region, items, E))
            continue
        n_far = None
        if rule == "B2":        # a randomly rounded forced count (module docstring); one draw per B2 group
            want = prm.b2_far_frac * n
            n_far = int(np.floor(want)) + int(rng.random() < want - np.floor(want))
        groups.append(make_route_batch(rule, L, delay, int(n), rng, n_items, prm, region, items, E, k_range,
                                       n_far=n_far))
    return groups


def sample_route_mixed(rng: np.random.Generator, combos: list[tuple], B: int, n_items: int, prm: RouteParams,
                       region: str = "train", items: str = "train", E: np.ndarray | None = None,
                       k_range: tuple | None = None, sp: SpaceParams | None = None,
                       token_dim: int | None = None) -> RouteMixedBatch:
    """sample_route_groups, merged."""
    return merge_routes(sample_route_groups(rng, combos, B, n_items, prm, region, items, E, k_range, sp), E, token_dim)


assert TOKEN_DIM == 14      # [phase 3 | rule 6 | k / k_scale | d 4]: the GRU's token input (model spec v3.3 section 9)
