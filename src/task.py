"""Data generation for the 1-D predecessor / successor query task (step 1 of PLAN.md).

Each trial draws a random sequence of L distinct item tokens from 0..N-1. The
sequence defines the relational structure: in [3, 7, 1, 9, 4] the successor of 7
is 1 and its predecessor is 3. A query is a pair (item, rule).

Two invariants this module exists to protect:

  * Items within a sequence are pairwise distinct, so item <-> position is a
    bijection. Duplicate items would make content matching against the memory
    keys ambiguous, and the whole level-1 experiment rests on that matching.

  * The sequence never reaches the controller. It is consumed only when building
    the memory. `Batch.sequences` is the one field that carries it; nothing else
    in the pipeline may look at it.

Boundary policy (option A, see the decision log in PLAN.md): the head has no
predecessor and the tail has no successor, so a query is only ever sampled at a
position that has an answer. There is no NULL token, and the answer space is
exactly N. Illegal queries raise rather than return a wrong answer.

Run `python src/task.py` to print trials and check the answers by eye.
"""

from dataclasses import dataclass

import torch

RULE_SUCC, RULE_PRED = 0, 1
RULES = (RULE_SUCC, RULE_PRED)
RULE_NAMES = {RULE_SUCC: "succ", RULE_PRED: "pred"}

# Careful: memory values are laid out as [emb(pred); emb(succ)] -- pred first --
# while the rule codes put succ first. Slicing a value with the raw rule id is the
# classic silent bug here: it trains to roughly chance-plus-half and reads as
# underfitting. Always index the value halves through named constants.


@dataclass(frozen=True)
class Trial:
    """One trial: a sequence, a legal (item, rule) query, and its answer.

    `__post_init__` re-checks every invariant of the task, so an inconsistent
    Trial cannot be constructed anywhere -- not in a test fixture, not in a
    future task variant, not when reloading one from disk. Boundary policy A is
    part of the type: a succ query on the tail simply cannot exist.

    Never compare two Trial objects with `==`. The generated __eq__ compares the
    tensor fields elementwise, and bool() on a multi-element tensor raises.
    Compare field by field with torch.equal instead.
    """

    sequence: torch.Tensor  # [L] long; pairwise-distinct item tokens
    item:     torch.Tensor  # 0-dim long; the queried item token
    rule:     int           # RULE_SUCC or RULE_PRED
    answer:   torch.Tensor  # 0-dim long; ground-truth answer token
    item_pos: int           # diagnostics only; the attention peak should land here

    def __post_init__(self) -> None:
        L = len(self.sequence)
        assert len(torch.unique(self.sequence)) == L, "sequence items must be distinct"
        assert self.rule in RULES, f"unknown rule: {self.rule}"
        assert 0 <= self.item_pos < L, f"item_pos out of range: {self.item_pos}"
        assert self.item.item() == self.sequence[self.item_pos].item(), (
            "item does not sit at item_pos"
        )

        answer_pos = self.item_pos + 1 if self.rule == RULE_SUCC else self.item_pos - 1
        assert 0 <= answer_pos < L, (
            f"query has no answer under boundary policy A: "
            f"rule={RULE_NAMES[self.rule]}, item_pos={self.item_pos}, L={L}"
        )
        assert self.answer.item() == self.sequence[answer_pos].item(), (
            f"answer is not the {RULE_NAMES[self.rule]} of item"
        )


@dataclass(frozen=True)
class Batch:
    """B trials stacked. Frozen, because a batch is a value, not a buffer.

    Never compare two Batch objects with `==`, for the same reason as Trial.
    """

    sequences: torch.Tensor  # [B, L] memory only; must never reach the controller
    items:     torch.Tensor  # [B] the queried item token
    rules:     torch.Tensor  # [B] RULE_SUCC or RULE_PRED
    answers:   torch.Tensor  # [B] ground-truth answer token
    item_pos:  torch.Tensor  # [B] diagnostics only; never enters the loss


def make_rng(seed: int) -> torch.Generator:
    """Create a private random stream, isolated from the global RNG.

    Pass the returned generator down; never re-seed inside a sampling function,
    or every trial in a batch comes out identical. Isolation is what keeps the
    dataset fixed when model init consumes a different number of global draws,
    for example after changing the hidden size.
    """
    return torch.Generator().manual_seed(seed)


def make_query(
    sequence: torch.Tensor, rule: int, item_pos: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Resolve a query against a sequence. Pure: no randomness, no global state.

    Args:
        sequence: [L] long tensor of pairwise-distinct item tokens.
        rule: RULE_SUCC or RULE_PRED.
        item_pos: position of the queried item within `sequence`.

    Returns:
        (item, answer, answer_pos). `item` and `answer` are 0-dim long tensors.

    Raises:
        ValueError: the rule code is not one of RULES.
        AssertionError: `item_pos` is out of range, or the query has no answer
            under boundary policy A (succ on the tail, pred on the head).
    """
    # Bounds-check item_pos before indexing. Python's negative indexing would
    # otherwise turn item_pos=-1 into the tail and silently answer as if the
    # sequence were a ring, which is the structure we explicitly rejected.
    assert 0 <= item_pos < len(sequence), f"item_pos out of range: {item_pos}"

    if rule == RULE_SUCC:
        answer_pos = item_pos + 1
    elif rule == RULE_PRED:
        answer_pos = item_pos - 1
    else:
        raise ValueError(f"Unknown rule: {rule}")

    assert 0 <= answer_pos < len(sequence), (
        f"query has no answer under boundary policy A: "
        f"rule={RULE_NAMES[rule]}, item_pos={item_pos}, L={len(sequence)}"
    )
    item = sequence[item_pos]
    answer = sequence[answer_pos]
    return (item, answer, answer_pos)


def sample_trial(N: int, L: int, gen: torch.Generator) -> Trial:
    """Draw one trial: a random sequence plus a random legal (item, rule) query."""
    assert 2 <= L <= N, f"need 2 <= L <= N, got L={L}, N={N}"

    # The item <-> position bijection is enforced by Trial.__post_init__ below,
    # so a future switch away from randperm cannot slip through unnoticed.
    sequence = torch.randperm(N, generator=gen)[:L]

    # Index into RULES rather than comparing a raw draw against the codes, so
    # that renumbering the constants cannot silently desync from randint's range.
    rule = RULES[torch.randint(0, len(RULES), (1,), generator=gen).item()]

    # Sample the rule first, then restrict item_pos to the positions that have an
    # answer. Drawing item_pos first would force a reject-resample at the ends and
    # skew the rule distribution there.
    if rule == RULE_SUCC:
        item_pos = torch.randint(0, L - 1, (1,), generator=gen).item()  # never the tail
    elif rule == RULE_PRED:
        item_pos = torch.randint(1, L, (1,), generator=gen).item()  # never the head
    else:
        raise ValueError(f"Unknown rule: {rule}")

    item, answer, _ = make_query(sequence=sequence, rule=rule, item_pos=item_pos)
    return Trial(sequence=sequence, item=item, rule=rule, answer=answer, item_pos=item_pos)


def make_batch(N: int, L: int, B: int, gen: torch.Generator) -> Batch:
    """Draw B independent trials and stack them into a Batch."""
    assert B >= 1, f"batch size must be positive, got {B}"

    sequences, items, rules, answers, item_positions = [], [], [], [], []
    for _ in range(B):
        trial = sample_trial(N, L, gen)
        sequences.append(trial.sequence)
        items.append(trial.item)
        rules.append(trial.rule)
        answers.append(trial.answer)
        item_positions.append(trial.item_pos)

    return Batch(
        sequences=torch.stack(sequences),                          # [B, L]
        items=torch.stack(items),                                  # [B]
        rules=torch.tensor(rules, dtype=torch.long),               # [B] python int -> tensor
        answers=torch.stack(answers),                              # [B]
        item_pos=torch.tensor(item_positions, dtype=torch.long),   # [B] python int -> tensor
    )


if __name__ == "__main__":
    # Demo, not a test. The assertions live in tests/test_task.py; what this
    # script is for is checking the answers by eye, as PLAN.md step 1 requires.
    N = 10  # number of distinct item tokens
    L = 5   # sequence length

    gen = make_rng(42)
    for _ in range(10):
        t = sample_trial(N, L, gen)
        print(f"{str(t.sequence.tolist()):20s} ({t.item.item()}, {RULE_NAMES[t.rule]})"
              f" -> {t.answer.item()}   [item_pos={t.item_pos}]")

    # Marginals. The answer token distribution must be uniform, otherwise chance
    # level is not 1/N and every accuracy number downstream is misleading.
    batch = make_batch(N, L, 20000, make_rng(1))
    print()
    print("P(rule=succ)       =", (batch.rules == RULE_SUCC).float().mean().item())
    print("answer token count =", torch.bincount(batch.answers, minlength=N).tolist())
    print("item_pos count     =", torch.bincount(batch.item_pos, minlength=L).tolist(),
          " <- ends are half as frequent, by construction")
