"""Mixed batches (M2): episodes of different rules, lengths and delays in one batch, with the token PFC reads.

A mixed batch stacks groups along the batch axis; a group is a SeqBatch (one rule, L, D) plus the A4 strategy its
oracle uses. Episodes are left-aligned in time: every episode starts at t = 0 and the shorter ones are padded at the
end with idle steps (real move "stay", nothing seen or written, no token, not in the query phase, not scored).
valid[t, b] marks an episode's own steps; the losses and scores use only those.

Token (M2, agent's choice; handoff 2026-11-04_v11-m2a-pfc):

    [phase one-hot (study, delay, query) | rule one-hot (A1 .. A5) | k / k_scale]

The rule and k are given on every query step and are zero before; k is 0 for rules without k. k is a scalar so that
k beyond the training range lies on a direction PFC has seen (a one-hot of k cannot extrapolate by construction).

Stage B (M3 training, agent's choice): groups may also be RoomBatches (tasks.room). The token then has TOKEN_DIM_AB
entries, stage A's followed by the room rules and B2's direction:

    [phase | A1 .. A5 | k / k_scale | B0 .. B4 | d one-hot (east, west, north, south)]

B2's k uses the same scalar as A3's. Stage-A groups leave the new entries at zero, so a PFC extended from a stage-A
checkpoint (new input columns for the new entries) runs them exactly as before. The answer classes are then those of
tasks.room (stage A's, then directions, dx, dy; B3 on A4's two classes): `legal` is each episode's first answer head,
`target2` / `legal2` the second (B1's dy; -1 / all False elsewhere). Without room groups target2 and legal2 are None.

REINFORCE rows (M2e): MixedBatch.rl marks the episodes whose commands and cues are trained by REINFORCE (A4). On
those rows every step's command and cue are one-hots without the straight-through gradient, and with sampling on
(training) they are drawn from PFC's softmax on query steps (model.step.StepInput.hard / .sample).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.model.step import StepInput
from hpcpfc_lab.tasks.room import DIRECTIONS, ROOM_RULES, RoomBatch, RoomParams, answer_blocks, make_room_batch
from hpcpfc_lab.tasks.room import n_answers as room_n_answers
from hpcpfc_lab.tasks.seq import PHASES, RULES, SeqBatch, SeqParams, answer_mask, make_batch
from hpcpfc_lab.tasks.seq import n_answers as seq_n_answers

TOKEN_DIM = len(PHASES) + len(RULES) + 1
RULE_OFFSET = len(PHASES)
K_INDEX = len(PHASES) + len(RULES)
ROOM_RULE_OFFSET = TOKEN_DIM
DIR_OFFSET = TOKEN_DIM + len(ROOM_RULES)
TOKEN_DIM_AB = DIR_OFFSET + len(DIRECTIONS)
AUX_RULES = ("A1", "A2", "A3", "A5") + ROOM_RULES     # A4 is trained from its answer only (spec 8)


def token_array(b: SeqBatch, k_scale: float, dim: int = TOKEN_DIM) -> np.ndarray:
    """The token of every step of a SeqBatch, (T, B, dim); entries beyond TOKEN_DIM stay zero."""
    tok = np.zeros((b.T, b.B, dim))
    n_study, t_q = b.L + 2, b.t_query
    tok[:n_study, :, PHASES.index("study")] = 1.0
    tok[n_study:t_q, :, PHASES.index("delay")] = 1.0
    tok[t_q:, :, PHASES.index("query")] = 1.0
    tok[t_q:, :, RULE_OFFSET + RULES.index(b.rule)] = 1.0
    tok[t_q:, :, K_INDEX] = b.k / float(k_scale)
    return tok


def room_token_array(b: RoomBatch, k_scale: float, dim: int = TOKEN_DIM_AB) -> np.ndarray:
    """The token of every step of a RoomBatch, (T, B, dim): phase; from the query on the room rule, B2's k / k_scale
    (in A3's k entry) and B2's direction."""
    if dim < TOKEN_DIM_AB:
        raise ValueError(f"a room token needs dim >= {TOKEN_DIM_AB}, got {dim}")
    tok = np.zeros((b.T, b.B, dim))
    n_study, t_q = b.n * b.n, b.t_query
    tok[:n_study, :, PHASES.index("study")] = 1.0
    tok[n_study:t_q, :, PHASES.index("delay")] = 1.0
    tok[t_q:, :, PHASES.index("query")] = 1.0
    tok[t_q:, :, ROOM_RULE_OFFSET + ROOM_RULES.index(b.rule)] = 1.0
    tok[t_q:, :, K_INDEX] = b.k / float(k_scale)
    has_d = np.flatnonzero(b.d >= 0)
    tok[t_q:, has_d, DIR_OFFSET + b.d[has_d]] = 1.0
    return tok


@dataclass
class MixedBatch:
    """Groups stacked along the batch axis, left-aligned and padded at the end. Step arrays are (T, B)."""

    groups: list[SeqBatch]
    strategies: list[str | None]     # A4 strategy of each group's oracle ("compare" / "scan"), else None
    n_items: int
    start: np.ndarray        # (B, 2)
    obs: np.ndarray          # (T, B)
    move: np.ndarray         # (T, B)
    write: np.ndarray        # (T, B) bool
    target: np.ndarray       # (T, B) answer target, -1 = not scored
    query: np.ndarray        # (T, B) bool, the episode's query phase
    valid: np.ndarray        # (T, B) bool, the episode's own steps (False on padding)
    token: np.ndarray        # (T, B, TOKEN_DIM)
    legal: np.ndarray        # (B, n_answers) bool, the rule's legal answer classes
    aux: np.ndarray          # (B,) bool, the rule gets the auxiliary (imitation) loss
    cue_legal: np.ndarray | None = None   # (B, n_items + 3) bool, cue classes in the cue loss; None = all
    E: np.ndarray | None = None           # (B, n_items + 3, N_s) per-episode embedding (resample_items); None = fixed
    rl: np.ndarray | None = None          # (B,) bool, REINFORCE rows (M2e; mark_rl); None = none
    target2: np.ndarray | None = None     # (T, B) second answer head's target (B1's dy), -1 = none; None without rooms
    legal2: np.ndarray | None = None      # (B, n_answers) bool, the second head's classes (all False: no second head)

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

    def step_input(self, t: int, dtype=torch.float64, device=None, sample: bool = False) -> StepInput:
        """Step t's input. REINFORCE rows (rl) are hard on every step; with sample, drawn on their query steps."""
        def ten(a, dt):
            return torch.as_tensor(a, dtype=dt, device=device)
        hard = drawn = None
        if self.rl is not None and self.rl.any():
            hard = ten(self.rl, torch.bool)
            if sample:
                drawn = ten(self.rl & self.query[t], torch.bool)
        return StepInput(t, ten(self.obs[t], torch.long), ten(self.move[t], torch.long), ten(self.write[t], torch.bool),
                         ten(self.token[t], dtype), ten(self.query[t], torch.bool),
                         None if self.E is None else ten(self.E, dtype), hard, drawn)


def merge(groups: list, strategies: list[str | None] | None = None, k_scale: float = 24,
          token_dim: int | None = None, n_answers: int | None = None) -> MixedBatch:
    """Stack SeqBatches and RoomBatches (same n_items and torus) into one left-aligned, padded MixedBatch.
    token_dim: TOKEN_DIM without room groups, TOKEN_DIM_AB with them (default); n_answers: the answer classes
    (default: stage A's without room groups, tasks.room's with them); a PFC extended to stage B passes both for
    stage-A-only batches too."""
    if not groups:
        raise ValueError("no groups to merge")
    strategies = [None] * len(groups) if strategies is None else list(strategies)
    if len(strategies) != len(groups):
        raise ValueError("one strategy per group")
    n_items = groups[0].n_items
    if any(g.n_items != n_items or g.side != groups[0].side for g in groups):
        raise ValueError("groups differ in n_items or torus side")
    rooms = [g for g in groups if isinstance(g, RoomBatch)]
    if token_dim is None:
        token_dim = TOKEN_DIM_AB if rooms else TOKEN_DIM
    if n_answers is None:
        n_answers = room_n_answers(n_items, rooms[0].disp_max) if rooms else seq_n_answers(n_items)
    T = max(g.T for g in groups)

    def pad(a, fill):
        out = np.full((T,) + a.shape[1:], fill, dtype=a.dtype)
        out[:a.shape[0]] = a
        return out

    def widen(m):
        out = np.zeros(n_answers, dtype=bool)
        out[:len(m)] = m
        return out

    obs, move, write, target, target2, query, valid, token, start, legal, legal2 = ([] for _ in range(11))
    for g in groups:
        obs.append(pad(g.obs, -1))
        move.append(pad(g.move, STAY))
        write.append(pad(g.write, False))
        q = np.zeros((g.T, g.B), dtype=bool)
        q[g.t_query:] = True
        query.append(pad(q, False))
        valid.append(pad(np.ones((g.T, g.B), dtype=bool), False))
        m2 = np.zeros(n_answers, dtype=bool)
        if isinstance(g, RoomBatch):
            target.append(pad(g.target[..., 0], -1))
            target2.append(pad(g.target[..., 1], -1))
            token.append(pad(room_token_array(g, k_scale, token_dim), 0.0))
            start.append(g.to_torus(np.broadcast_to(g.route[0], (g.B, 2))))
            blocks = answer_blocks(g.rule, n_items, g.disp_max)
            m = np.zeros(n_answers, dtype=bool)
            m[blocks[0]] = True
            if len(blocks) > 1:
                m2[blocks[1]] = True
        else:
            target.append(pad(g.target, -1))
            target2.append(np.full((T, g.B), -1))
            token.append(pad(token_array(g, k_scale, token_dim), 0.0))
            start.append(g.start)
            m = widen(answer_mask(g.rule, n_items))
        legal.append(np.broadcast_to(m, (g.B, n_answers)))
        legal2.append(np.broadcast_to(m2, (g.B, n_answers)))
    aux = np.concatenate([np.full(g.B, g.rule in AUX_RULES) for g in groups])
    cat = lambda xs: np.concatenate(xs, axis=1)
    return MixedBatch(groups=list(groups), strategies=strategies, n_items=n_items, start=np.concatenate(start),
                      obs=cat(obs), move=cat(move), write=cat(write), target=cat(target), query=cat(query),
                      valid=cat(valid), token=cat(token), legal=np.concatenate(legal), aux=aux,
                      target2=cat(target2) if rooms else None, legal2=np.concatenate(legal2) if rooms else None)


def restrict_items(mb: MixedBatch, item_set: tuple) -> MixedBatch:
    """Variant mask_unseen_items (M2b): objects outside item_set [lo, hi) leave the answer classes (mb.legal) and the
    cue loss's classes (mb.cue_legal); the markers and the binary classes stay. Training never shows these objects,
    so without the mask they only ever appear as wrong answers in the softmax. In place; returns mb."""
    lo, hi = item_set
    unseen = np.ones(mb.n_items, dtype=bool)
    unseen[lo:hi] = False
    mb.legal[:, :mb.n_items] &= ~unseen
    cue = np.ones((mb.B, mb.n_items + 3), dtype=bool) if mb.cue_legal is None else mb.cue_legal
    cue[:, :mb.n_items] &= ~unseen
    mb.cue_legal = cue
    return mb


def episode_embeddings(E: np.ndarray, n_items: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """(B, n_items + 3, N_s): fresh object rows +-1/sqrt(N_s) for every episode (the fixed E's distribution), the
    three markers (BEGIN, END, FLOOR) kept from E."""
    E = np.asarray(E)
    n_s = E.shape[1]
    out = np.empty((B, n_items + 3, n_s))
    out[:, :n_items] = (2.0 * rng.integers(0, 2, size=(B, n_items, n_s)) - 1.0) / np.sqrt(n_s)
    out[:, n_items:] = E[n_items:n_items + 3]
    return out


def resample_items(mb: MixedBatch, E: np.ndarray, rng: np.random.Generator) -> MixedBatch:
    """Variant resample_items (M2b, user 2026-11-04): every episode gets its own object embeddings
    (episode_embeddings), so PFC cannot tie an answer to a particular object vector. In place; returns mb."""
    mb.E = episode_embeddings(E, mb.n_items, mb.B, rng)
    return mb


def mark_rl(mb: MixedBatch, rules) -> MixedBatch:
    """Mark the episodes of `rules` as REINFORCE rows (MixedBatch.rl). In place; returns mb."""
    mb.rl = np.concatenate([np.full(g.B, g.rule in tuple(rules)) for g in mb.groups])
    return mb


def sample_groups(rng: np.random.Generator, combos: list[tuple], B: int, n_items: int, side: int, sp: SeqParams,
                  region: str = "train", items: str = "train", k_range: tuple | None = None,
                  parts: list[tuple] | None = None) -> list[SeqBatch]:
    """The groups of sample_mixed (same random numbers), not yet merged."""
    all_parts = [(list(combos), int(B))] + [(list(c), int(n)) for c, n in (parts or [])]
    counts = [np.bincount(rng.integers(len(c), size=n), minlength=len(c)) for c, n in all_parts]
    return [make_batch(rule, L, D, int(n), rng, n_items, side, sp.regions[region], sp.item_sets[items],
                       sp.query_slack, k_range)
            for (c, _), cnt in zip(all_parts, counts) for (rule, L, D), n in zip(c, cnt) if n > 0]


def a4_strategies(groups: list) -> list[str | None]:
    """The oracle strategy of each group: "compare" for A4 (its labels are not used: no auxiliary loss), else None."""
    return ["compare" if g.rule == "A4" else None for g in groups]


def sample_mixed(rng: np.random.Generator, combos: list[tuple], B: int, n_items: int, side: int, sp: SeqParams,
                 region: str = "train", items: str = "train", k_range: tuple | None = None,
                 parts: list[tuple] | None = None) -> MixedBatch:
    """B fresh episodes, each with a (rule, L, D) drawn uniformly from `combos`, grouped by combination.
    A4 groups use the "compare" oracle (their labels are not used: A4 gets no auxiliary loss).
    k_range: A3's range of k (seq.make_batch).
    parts (M2e): further (combos, B) pairs, each drawn the same way and stacked after the first part (e.g. a fixed
    number of A4 episodes on top of the others). Without parts the random numbers are those of a single draw."""
    groups = sample_groups(rng, combos, B, n_items, side, sp, region, items, k_range, parts)
    return merge(groups, a4_strategies(groups), sp.k_scale)


def sample_room_groups(rng: np.random.Generator, combos: list[tuple], B: int, n_items: int, side: int,
                       rp: RoomParams, region: str = "train", items: str = "train") -> list[RoomBatch]:
    """B fresh room episodes, each with a (rule, n, K, D_walk) drawn uniformly from `combos`, grouped by
    combination."""
    counts = np.bincount(rng.integers(len(combos), size=int(B)), minlength=len(combos))
    return [make_room_batch(rule, n, K, D, int(c), rng, n_items, side, rp.regions[region], rp.item_sets[items],
                            rp.query_slack, rp.disp_max)
            for (rule, n, K, D), c in zip(combos, counts) if c > 0]
