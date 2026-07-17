"""Data generation for the k-hop predecessor / successor traversal task (level 2A).

This generalizes `src/task.py` from a single hop to k hops. A trial draws a
random sequence of L distinct item tokens, a rule (succ/pred), and a horizon k,
and carries the full ground-truth trajectory z_0 .. z_k:

    z_0 = the queried start item          (== hop_items[0])
    z_j = the rule^j neighbour of z_0     (succ: sequence[item_pos + j])
    z_k = the answer                      (== hop_items[k] == answer)

The trajectory is saved in full because the controller's intermediate steps are
the level-2 diagnostic surface (attention peak at step t should land on z_t, the
decoded token at step t should be z_{t+1}). See PLAN.md §第二级 / level2_arch.

Same invariants and boundary policy as level 1, generalized to k hops:

  * Items within a sequence are pairwise distinct (item <-> position bijection),
    or content matching against the memory keys is ambiguous.

  * The sequence never reaches the controller. It is consumed only when building
    the memory. `KBatch.sequences` is the one field that carries it.

  * Boundary policy A (see the decision log in PLAN.md): a query is only sampled
    at a position whose *entire* k-hop chain stays inside the sequence -- succ at
    item_pos in [0, L-1-k], pred at item_pos in [k, L-1]. There is no NULL token;
    the answer space is exactly N. Requires 1 <= k <= L-1. Illegal chains raise.

The rule codes, RULES, RULE_NAMES and make_rng are imported from `src.task`, not
redefined: the memory layout in `src/memory.py` is [pred; succ] deliberately
*reversed* from the rule codes (succ=0, pred=1), so the two levels must agree on
those constants exactly or content selection desyncs silently.

Run `python -m src.task_k` to print k-hop trials and check the chains by eye.
"""

from dataclasses import dataclass

import torch

from src.task import RULE_NAMES, RULE_PRED, RULE_SUCC, RULES, make_rng


def _step_sign(rule: int) -> int:
    """+1 to walk toward successors, -1 toward predecessors."""
    if rule == RULE_SUCC:
        return 1
    if rule == RULE_PRED:
        return -1
    raise ValueError(f"Unknown rule: {rule}")


@dataclass(frozen=True)
class KTrial:
    """One k-hop trial: a sequence, a legal (item, rule, k) query, and its chain.

    `__post_init__` re-checks every invariant, so an inconsistent KTrial cannot
    be constructed anywhere. Boundary policy A is part of the type: a chain that
    would run off either end simply cannot exist.

    Never compare two KTrial objects with `==`. The generated __eq__ compares the
    tensor fields elementwise, and bool() on a multi-element tensor raises.
    Compare field by field with torch.equal instead.
    """

    sequence:  torch.Tensor  # [L] long; pairwise-distinct item tokens
    item:      torch.Tensor  # 0-dim long; the queried start item (== hop_items[0])
    rule:      int           # RULE_SUCC or RULE_PRED
    k:         int           # horizon: number of hops, >= 1
    hop_items: torch.Tensor  # [k+1] long; z_0 .. z_k, the ground-truth trajectory
    answer:    torch.Tensor  # 0-dim long; == hop_items[k]
    item_pos:  int           # diagnostics only; attention at step t peaks on item_pos + sign*t

    def __post_init__(self) -> None:
        L = len(self.sequence)
        assert len(torch.unique(self.sequence)) == L, "sequence items must be distinct"
        assert self.rule in RULES, f"unknown rule: {self.rule}"
        assert self.k >= 1, f"k must be >= 1, got {self.k}"
        assert self.hop_items.shape == (self.k + 1,), (
            f"hop_items must be [k+1]={(self.k + 1,)}, got {tuple(self.hop_items.shape)}"
        )
        assert 0 <= self.item_pos < L, f"item_pos out of range: {self.item_pos}"
        assert self.item.item() == self.hop_items[0].item(), "item must be hop_items[0]"
        assert self.answer.item() == self.hop_items[-1].item(), "answer must be hop_items[k]"

        # Re-walk the whole chain against the sequence. Boundary policy A: every
        # step, not just the endpoint, must sit inside the sequence.
        sign = _step_sign(self.rule)
        for j in range(self.k + 1):
            pos = self.item_pos + sign * j
            assert 0 <= pos < L, (
                f"trajectory step {j} runs off the sequence under boundary policy A: "
                f"rule={RULE_NAMES[self.rule]}, item_pos={self.item_pos}, k={self.k}, L={L}"
            )
            assert self.hop_items[j].item() == self.sequence[pos].item(), (
                f"hop_items[{j}] is not the {RULE_NAMES[self.rule]}^{j} of the item"
            )


@dataclass(frozen=True)
class KBatch:
    """B k-hop trials stacked. Frozen, because a batch is a value, not a buffer.

    `hop_items` is padded on the right to [B, k_max+1] with -1 for trials whose
    k < k_max. The pad is a sentinel, never a valid token: only hop_items[b, :k+1]
    is meaningful, and diagnostics must mask by `ks` before indexing an embedding
    table with it. `k_max` is hop_items.shape[1] - 1.

    Never compare two KBatch objects with `==`, for the same reason as KTrial.
    """

    sequences: torch.Tensor  # [B, L] long; memory only, must never reach the controller
    items:     torch.Tensor  # [B] long; queried start item
    rules:     torch.Tensor  # [B] long; RULE_SUCC or RULE_PRED
    ks:        torch.Tensor  # [B] long; horizon per trial
    hop_items: torch.Tensor  # [B, k_max+1] long; z_0..z_k padded with -1
    answers:   torch.Tensor  # [B] long; == hop_items[b, ks[b]]
    item_pos:  torch.Tensor  # [B] long; diagnostics only; never enters the loss


PAD = -1  # hop_items padding sentinel; never a valid token id


def make_hop_trajectory(
    sequence: torch.Tensor, rule: int, item_pos: int, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve a k-hop query against a sequence. Pure: no randomness, no globals.

    Args:
        sequence: [L] long tensor of pairwise-distinct item tokens.
        rule: RULE_SUCC or RULE_PRED.
        item_pos: position of the start item within `sequence`.
        k: number of hops, 1 <= k <= L-1.

    Returns:
        (item, hop_items [k+1], answer). `item` and `answer` are 0-dim long
        tensors; hop_items is z_0 .. z_k.

    Raises:
        ValueError: the rule code is not one of RULES.
        AssertionError: k out of range, item_pos out of range, or the chain runs
            off an end under boundary policy A.
    """
    L = len(sequence)
    assert 1 <= k <= L - 1, f"need 1 <= k <= L-1, got k={k}, L={L}"
    assert 0 <= item_pos < L, f"item_pos out of range: {item_pos}"

    sign = _step_sign(rule)  # raises ValueError on an unknown rule
    # The chain is monotonic in position, so checking the far endpoint is enough
    # to guarantee every intermediate step is in range too.
    answer_pos = item_pos + sign * k
    assert 0 <= answer_pos < L, (
        f"k-hop query has no answer under boundary policy A: "
        f"rule={RULE_NAMES[rule]}, item_pos={item_pos}, k={k}, L={L}"
    )

    positions = torch.arange(k + 1) * sign + item_pos  # [k+1]
    hop_items = sequence[positions]
    return sequence[item_pos], hop_items, sequence[answer_pos]


def _sample_k(gen: torch.Generator, k: int | None, k_choices: tuple[int, ...] | None) -> int:
    """Return a fixed k, or draw one uniformly from k_choices."""
    if k is not None:
        return k
    assert k_choices, "provide either k or a non-empty k_choices"
    idx = torch.randint(0, len(k_choices), (1,), generator=gen).item()
    return k_choices[idx]


def sample_trial_k(
    N: int,
    L: int,
    gen: torch.Generator,
    k: int | None = None,
    k_choices: tuple[int, ...] | None = None,
) -> KTrial:
    """Draw one k-hop trial: a random sequence plus a legal (item, rule, k) query.

    Pass a fixed `k`, or a `k_choices` tuple to sample k uniformly from it.
    """
    assert 2 <= L <= N, f"need 2 <= L <= N, got L={L}, N={N}"
    k = _sample_k(gen, k, k_choices)
    assert 1 <= k <= L - 1, f"need 1 <= k <= L-1, got k={k}, L={L}"

    sequence = torch.randperm(N, generator=gen)[:L]
    rule = RULES[torch.randint(0, len(RULES), (1,), generator=gen).item()]

    # Sample the rule and k first, then restrict item_pos to the positions whose
    # full k-hop chain has an answer. Drawing item_pos first would force a
    # reject-resample at the ends and skew the rule distribution there.
    if rule == RULE_SUCC:
        item_pos = torch.randint(0, L - k, (1,), generator=gen).item()  # [0, L-1-k]
    else:  # RULE_PRED
        item_pos = torch.randint(k, L, (1,), generator=gen).item()      # [k, L-1]

    item, hop_items, answer = make_hop_trajectory(sequence, rule, item_pos, k)
    return KTrial(
        sequence=sequence, item=item, rule=rule, k=k,
        hop_items=hop_items, answer=answer, item_pos=item_pos,
    )


def make_batch_k(
    N: int,
    L: int,
    B: int,
    gen: torch.Generator,
    k: int | None = None,
    k_choices: tuple[int, ...] | None = None,
) -> KBatch:
    """Draw B independent k-hop trials and stack them into a KBatch.

    `k_max` (the width of the padded hop_items) is fixed by the request, not by
    what happened to be drawn: `k` for a fixed horizon, else `max(k_choices)`.
    This keeps the unrolled length T = k_max constant across batches, so a
    mixed-k training loop does not silently change its number of steps.
    """
    assert B >= 1, f"batch size must be positive, got {B}"
    k_max = k if k is not None else max(k_choices)

    trials = [sample_trial_k(N, L, gen, k=k, k_choices=k_choices) for _ in range(B)]

    hop_items = torch.full((B, k_max + 1), PAD, dtype=torch.long)
    for b, t in enumerate(trials):
        hop_items[b, : t.k + 1] = t.hop_items

    return KBatch(
        sequences=torch.stack([t.sequence for t in trials]),               # [B, L]
        items=torch.stack([t.item for t in trials]),                       # [B]
        rules=torch.tensor([t.rule for t in trials], dtype=torch.long),    # [B]
        ks=torch.tensor([t.k for t in trials], dtype=torch.long),          # [B]
        hop_items=hop_items,                                               # [B, k_max+1]
        answers=torch.stack([t.answer for t in trials]),                   # [B]
        item_pos=torch.tensor([t.item_pos for t in trials], dtype=torch.long),  # [B]
    )


if __name__ == "__main__":
    # Demo, not a test. The assertions live in tests/test_task_k.py; this script
    # is for checking the k-hop chains by eye, as PLAN.md step 1 requires.
    N = 10  # number of distinct item tokens
    L = 8   # sequence length (>= k_max + 1)
    K_CHOICES = (1, 2, 3)

    gen = make_rng(42)
    print(f"N={N}  L={L}  k in {K_CHOICES}\n")
    for _ in range(12):
        t = sample_trial_k(N, L, gen, k_choices=K_CHOICES)
        chain = " -> ".join(str(x) for x in t.hop_items.tolist())
        print(f"{str(t.sequence.tolist()):28s} "
              f"({t.item.item()}, {RULE_NAMES[t.rule]}, k={t.k})"
              f"  chain: {chain}   [item_pos={t.item_pos}]")

    # Marginals. rule must stay ~50/50 and k ~uniform; the answer token
    # distribution should be ~uniform (chance = 1/N). item_pos is *not* uniform:
    # larger k excludes more end positions, so diagnostics must never use a
    # uniform attention baseline.
    batch = make_batch_k(N, L, 20000, make_rng(1), k_choices=K_CHOICES)
    print()
    print("P(rule=succ)       =", (batch.rules == RULE_SUCC).float().mean().item())
    print("k count            =", torch.bincount(batch.ks).tolist())
    print("answer token count =", torch.bincount(batch.answers, minlength=N).tolist())
    print("item_pos count     =", torch.bincount(batch.item_pos, minlength=L).tolist(),
          " <- not uniform: larger k prunes more end positions")
