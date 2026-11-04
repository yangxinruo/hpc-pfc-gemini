"""Stage A of task spec v1.0: pure sequences (rules A1-A5), batched episode generation.

One batch holds B episodes of the same rule, length L and delay D (so they share the schedule):

    study   step 0: BEGIN is seen (real move "stay"); steps 1 .. L + 1: real move +x, then the item of that slot
            is seen (o_1 .. o_L, then END). Every observation is written. Slot i (0 = BEGIN, L + 1 = END) lies at
            start + i x^, so the sequence runs along +x and MEC ends the study on END.
    delay   D steps, real move "stay", nothing seen or written.
    query   T_q steps driven by PFC's commands (move -1). The rule (and k for A3) are in the token from the first
            query step on. X (A2, A4) is shown at query step 0 and Y (A4) at query step 1, as observations that are
            not written: they enter S only, so x_perc is PFC's only way to get them.

Rules (task spec 3.1): A1 forward replay (answers o_1 .. o_L, END), A2 the item after X (END if X is last),
A3 the k-th item, A4 whether X or Y came first (answer only), A5 backward replay (o_L .. o_1, BEGIN).

Answers: the V + 3 item classes (objects, BEGIN, END, FLOOR), then BINARY ("X first", "Y first") for A4.
Scoring schedule (the oracle's canonical plan, tasks.oracle; PFC reads last step's readouts, so an item reached at
step t is reported at step t + 1): A1 reports slot j at query step j + 1 (j = 1 .. L + 1), A5 reports slot L + 1 - j
at query step j; A2-A4 are scored once, at the last query step. T_q = the oracle's worst-case number of query steps
for (rule, L) + query_slack; for A4 the worst case is the scan strategy's, so the step limit itself does not force
the comparison strategy.

The token is kept as integer fields (phase, rule, k) here; its vector code (M2) is in tasks.mixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import MOVES, STAY, move_index
from hpcpfc_lab.model.step import StepInput

RULES = ("A1", "A2", "A3", "A4", "A5")
REPLAY_RULES = ("A1", "A5")
PHASES = ("study", "delay", "query")
BINARY = ("X first", "Y first")
X_SHOWN_Q = 0     # query step at which X is shown
Y_SHOWN_Q = 1     # query step at which Y is shown
PLUS_X = move_index((1, 0))

assert MOVES[STAY] == (0, 0)


def n_answers(n_items: int) -> int:
    return n_items + 3 + len(BINARY)


def binary_index(n_items: int, which: int) -> int:
    """Answer index of BINARY[which]."""
    return n_items + 3 + which


def answer_mask(rule: str, n_items: int) -> np.ndarray:
    """Legal answer classes of a rule, (n_answers,) bool."""
    m = np.zeros(n_answers(n_items), dtype=bool)
    if rule == "A4":
        m[n_items + 3:] = True
    else:
        m[:n_items + 3] = True
    return m


def oracle_steps(rule: str, L: int) -> int:
    """Query steps the oracle's canonical plan needs until its last answer, worst case over episodes of length L.

    A1: jump to BEGIN, L + 1 moves, report END one step later -> L + 3.  A5: L + 1 moves from END, report -> L + 2.
    A2: wait for X, jump, +x, report -> 4.  A3: jump to BEGIN, k <= L moves, report -> L + 2.
    A4: comparison: wait, jump to X, jump to Y, answer -> 4; scan: wait, jump to X, walk to END (at most L moves
    from slot 1), answer -> L + 3. The worst case of the two.
    """
    return {"A1": L + 3, "A2": 4, "A3": L + 2, "A4": max(4, L + 3), "A5": L + 2}[rule]


def make_rng(seed: int, *key: int) -> np.random.Generator:
    """Generator for one condition: SeedSequence(seed) with spawn key `key` (disjoint from default_rng(seed),
    which build_model uses for the scaffold and E)."""
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=tuple(int(k) for k in key)))


@dataclass(frozen=True)
class SeqParams:
    """Stage A settings (task spec 3.1, 5).

    lengths, delays:  the load knobs L and D
    regions:          x-range [lo, hi) of the torus per region name; the whole sequence (L + 2 slots) lies inside
    item_sets:        object index range [lo, hi) per set name; objects are drawn without replacement. A set with
                      fewer than L objects contributes all of them, the rest come from outside the set (the spec's
                      20 test objects cannot fill a sequence of 24 distinct objects)
    query_slack:      T_q = oracle_steps(rule, L) + query_slack
    k_scale:          the token carries k / k_scale (tasks.mixed; M2), 24 = the longest tested L
    """

    lengths: tuple = (2, 3, 4, 6, 8, 12, 16, 24)
    delays: tuple = (0, 5, 20)
    regions: dict = field(default_factory=lambda: {"train": (0, 30), "test": (30, 60)})
    item_sets: dict = field(default_factory=lambda: {"train": (0, 80), "test": (80, 100)})
    query_slack: int = 4
    k_scale: int = 24

    @classmethod
    def from_dict(cls, d: dict) -> SeqParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("regions", "item_sets"):
            if k in kw:
                kw[k] = {name: tuple(int(c) for c in v) for name, v in kw[k].items()}
        for k in ("lengths", "delays"):
            if k in kw:
                kw[k] = tuple(int(c) for c in kw[k])
        return cls(**kw)


@dataclass
class SeqBatch:
    """B stage-A episodes of one (rule, L, D). Step arrays are (T, B); answers index the n_answers classes."""

    rule: str
    L: int
    D: int
    n_items: int
    side: int
    start: np.ndarray        # (B, 2) position of slot 0 (BEGIN)
    tokens: np.ndarray       # (B, L + 2) item of each slot: BEGIN, o_1 .. o_L, END
    x_slot: np.ndarray       # (B,) slot of X (A2, A4), else -1
    y_slot: np.ndarray       # (B,) slot of Y (A4), else -1
    k: np.ndarray            # (B,) A3's k, else 0
    T_q: int
    obs: np.ndarray          # (T, B) item seen, -1 none
    move: np.ndarray         # (T, B) real move index, -1 = PFC's command
    write: np.ndarray        # (T, B) bool
    target: np.ndarray       # (T, B) answer target, -1 = not scored
    n_from_set: int          # objects per episode drawn from the requested item set (< L if the set is too small)

    @property
    def B(self) -> int:
        return self.start.shape[0]

    @property
    def t_query(self) -> int:
        return self.L + 2 + self.D

    @property
    def T(self) -> int:
        return self.t_query + self.T_q

    def phase(self, t: int) -> str:
        return "study" if t < self.L + 2 else ("delay" if t < self.t_query else "query")

    def token_fields(self, t: int) -> dict:
        """The task token at step t as integers: phase, and in the query phase the rule and k."""
        ph = self.phase(t)
        out = {"phase": PHASES.index(ph)}
        if ph == "query":
            out["rule"] = RULES.index(self.rule)
            out["k"] = self.k
        return out

    def slot_position(self, slots: np.ndarray) -> np.ndarray:
        """Positions (B, 2) of slots (B,) of each episode's sequence."""
        pos = self.start.copy()
        pos[:, 0] = np.mod(pos[:, 0] + slots, self.side)
        return pos

    def slot_of_item(self, items: np.ndarray) -> np.ndarray:
        """Slot (B,) of items (B,) in each episode's sequence, -1 if absent (items are distinct per sequence)."""
        hit = self.tokens == np.asarray(items).reshape(-1, 1)
        return np.where(hit.any(axis=1), hit.argmax(axis=1), -1)

    def step_input(self, t: int, device=None) -> StepInput:
        def ten(a, dtype):
            return torch.as_tensor(a, dtype=dtype, device=device)
        q = self.phase(t) == "query"
        return StepInput(t, ten(self.obs[t], torch.long), ten(self.move[t], torch.long), ten(self.write[t], torch.bool),
                         None, torch.full((self.B,), q, dtype=torch.bool, device=device))


def _draw_items(rng: np.random.Generator, B: int, L: int, item_set: tuple, n_items: int) -> tuple[np.ndarray, int]:
    lo, hi = item_set
    if not 0 <= lo < hi <= n_items:
        raise ValueError(f"item set {item_set} outside 0 .. {n_items}")
    n_set = hi - lo
    if L <= n_set:
        return rng.random((B, n_set)).argsort(axis=1)[:, :L] + lo, L
    others = np.setdiff1d(np.arange(n_items), np.arange(lo, hi))
    if L > n_items:
        raise ValueError(f"L = {L} > {n_items} objects")
    extra = others[rng.random((B, len(others))).argsort(axis=1)[:, :L - n_set]]
    items = np.concatenate([np.broadcast_to(np.arange(lo, hi), (B, n_set)), extra], axis=1)
    return np.take_along_axis(items, rng.random((B, L)).argsort(axis=1), axis=1), n_set


def make_batch(rule: str, L: int, D: int, B: int, rng: np.random.Generator, n_items: int, side: int,
               region: tuple, item_set: tuple, query_slack: int = 4, k_range: tuple | None = None) -> SeqBatch:
    """B fresh episodes of rule `rule` with length L and delay D, placed in the x-range `region` of the torus.

    k_range: A3's k is drawn uniformly from [lo, hi] (inclusive) clipped to [1, L]; None = [1, L]. The draw uses the
    same random numbers whatever the range, and T_q does not depend on it (task spec 5: train k <= 8, test k to L)."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
    if L < 2:
        raise ValueError("L >= 2 (A4 needs two objects)")
    lo, hi = region
    if hi - lo < L + 2:
        raise ValueError(f"region {region} is too short for L + 2 = {L + 2} slots")
    sp = special_tokens(n_items)

    start = np.stack([rng.integers(lo, hi - (L + 2) + 1, size=B), rng.integers(0, side, size=B)], axis=1)
    items, n_from_set = _draw_items(rng, B, L, item_set, n_items)
    tokens = np.concatenate([np.full((B, 1), sp["BEGIN"]), items, np.full((B, 1), sp["END"])], axis=1)

    x_slot = np.full(B, -1)
    y_slot = np.full(B, -1)
    k = np.zeros(B, dtype=np.int64)
    if rule == "A2":
        x_slot = rng.integers(1, L + 1, size=B)
    elif rule == "A3":
        k_lo, k_hi = (1, L) if k_range is None else (max(1, int(k_range[0])), min(L, int(k_range[1])))
        if k_lo > k_hi:
            raise ValueError(f"k_range {k_range} is empty for L = {L}")
        k = rng.integers(k_lo, k_hi + 1, size=B)
    elif rule == "A4":
        pair = rng.random((B, L)).argsort(axis=1)[:, :2] + 1
        x_slot, y_slot = pair[:, 0], pair[:, 1]

    T_q = oracle_steps(rule, L) + query_slack
    t_query = L + 2 + D
    T = t_query + T_q
    obs = np.full((T, B), -1)
    move = np.full((T, B), -1)
    write = np.zeros((T, B), dtype=bool)
    obs[:L + 2] = tokens.T
    move[0] = STAY
    move[1:L + 2] = PLUS_X
    write[:L + 2] = True
    move[L + 2:t_query] = STAY
    rows = np.arange(B)
    if x_slot[0] >= 0:
        obs[t_query + X_SHOWN_Q] = tokens[rows, x_slot]
    if y_slot[0] >= 0:
        obs[t_query + Y_SHOWN_Q] = tokens[rows, y_slot]

    target = np.full((T, B), -1)
    if rule == "A1":
        for j in range(1, L + 2):
            target[t_query + j + 1] = tokens[:, j]
    elif rule == "A5":
        for j in range(1, L + 2):
            target[t_query + j] = tokens[:, L + 1 - j]
    elif rule == "A2":
        target[T - 1] = tokens[rows, x_slot + 1]
    elif rule == "A3":
        target[T - 1] = tokens[rows, k]
    else:
        target[T - 1] = np.where(x_slot < y_slot, binary_index(n_items, 0), binary_index(n_items, 1))

    return SeqBatch(rule=rule, L=L, D=D, n_items=n_items, side=side, start=start, tokens=tokens, x_slot=x_slot,
                    y_slot=y_slot, k=k, T_q=T_q, obs=obs, move=move, write=write, target=target, n_from_set=n_from_set)
