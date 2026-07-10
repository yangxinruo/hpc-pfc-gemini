"""Tests for src/task.py.

These lock down the ground-truth semantics of the predecessor/successor task.
If the data itself is wrong, nothing downstream can be trusted, so this is the
one test file that must never be allowed to rot.

Rules of the house:
  - Oracles are hand-computed constants. Never re-derive an expected value by
    calling the code under test, or the test passes even when the code is wrong.
  - Boundary policy is "option A": a query only ever lands on a position that
    has an answer. Illegal queries must raise, never return a plausible-looking
    wrong answer.
"""

import dataclasses

import pytest
import torch

from src.task import (
    RULE_PRED,
    RULE_SUCC,
    Batch,
    Trial,
    make_batch,
    make_query,
    make_rng,
    sample_trial,
)

N = 10  # number of distinct item tokens
L = 5   # sequence length
B = 32  # batch size

# The one sequence we reason about by hand.
#   position:  0  1  2  3  4
SEQ = torch.tensor([3, 7, 1, 9, 4])


# --------------------------------------------------------------------------
# Ground truth. Every expected value below was computed by a human, not by code.
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rule, item_pos, want_item, want_answer, want_answer_pos",
    [
        (RULE_SUCC, 1, 7, 1, 2),  # successor of 7 is 1
        (RULE_PRED, 1, 7, 3, 0),  # predecessor of 7 is 3
        (RULE_SUCC, 0, 3, 7, 1),  # the head does have a successor
        (RULE_PRED, 4, 4, 9, 3),  # the tail does have a predecessor
        (RULE_SUCC, 3, 9, 4, 4),
        (RULE_PRED, 2, 1, 7, 1),
    ],
)
def test_make_query_ground_truth(rule, item_pos, want_item, want_answer, want_answer_pos):
    item, answer, answer_pos = make_query(SEQ, rule, item_pos)
    assert item.item() == want_item
    assert answer.item() == want_answer
    assert answer_pos == want_answer_pos


def test_succ_and_pred_are_not_swapped():
    """Guards the single most damaging silent bug: reading the rule backwards.

    A swapped encoding still trains and still converges, just to the wrong task.
    """
    _, succ_answer, _ = make_query(SEQ, RULE_SUCC, item_pos=2)
    _, pred_answer, _ = make_query(SEQ, RULE_PRED, item_pos=2)
    assert succ_answer.item() == 9
    assert pred_answer.item() == 7


# --------------------------------------------------------------------------
# Boundary policy: illegal queries must raise.
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rule, item_pos",
    [
        (RULE_SUCC, L - 1),  # the tail has no successor
        (RULE_PRED, 0),      # the head has no predecessor
    ],
)
def test_make_query_rejects_queries_without_an_answer(rule, item_pos):
    with pytest.raises(AssertionError):
        make_query(SEQ, rule, item_pos)


@pytest.mark.parametrize(
    "rule, item_pos",
    [
        (RULE_SUCC, -1),
        (RULE_PRED, -1),
        (RULE_SUCC, L),
        (RULE_PRED, L),
        (RULE_PRED, 99),
    ],
)
def test_make_query_rejects_out_of_range_item_pos(rule, item_pos):
    """A negative item_pos must not silently wrap around.

    Python's negative indexing turns `sequence[-1]` into the tail, which quietly
    implements the ring semantics we explicitly rejected: it would answer
    "the successor of 4 is 3" for SEQ. That must be an error, not a wrong answer.
    """
    with pytest.raises(AssertionError):
        make_query(SEQ, rule, item_pos)


@pytest.mark.parametrize("rule", [2, -1, 99])
def test_make_query_rejects_unknown_rule(rule):
    with pytest.raises(ValueError):
        make_query(SEQ, rule, item_pos=1)


# --------------------------------------------------------------------------
# sample_trial: every drawn trial must satisfy the invariants.
# The generator is fixed, so this is an exhaustive check over a fixed sample,
# not a flaky statistical one.
# --------------------------------------------------------------------------

def test_sample_trial_invariants():
    gen = make_rng(0)
    for _ in range(2000):
        trial = sample_trial(N, L, gen)
        assert isinstance(trial, Trial)

        seq = trial.sequence
        assert seq.shape == (L,)
        # content matching requires item <-> position to be a bijection
        assert len(torch.unique(seq)) == L
        assert trial.rule in (RULE_SUCC, RULE_PRED)
        assert trial.item.item() == seq[trial.item_pos].item()

        if trial.rule == RULE_SUCC:
            assert 0 <= trial.item_pos <= L - 2, "succ query must never land on the tail"
            assert trial.answer.item() == seq[trial.item_pos + 1].item()
        else:
            assert 1 <= trial.item_pos <= L - 1, "pred query must never land on the head"
            assert trial.answer.item() == seq[trial.item_pos - 1].item()


def test_sample_trial_requires_l_at_most_n():
    with pytest.raises(AssertionError):
        sample_trial(3, 5, make_rng(0))


def test_sample_trial_requires_at_least_two_items():
    """L == 1 admits no legal query at all, so it must fail loudly and early."""
    with pytest.raises(AssertionError):
        sample_trial(10, 1, make_rng(0))


# --------------------------------------------------------------------------
# Trial.__post_init__ makes an inconsistent trial unconstructible. Everything
# below would be a plausible hand-written mistake in a test or a future task.
# --------------------------------------------------------------------------

def _valid_trial_kwargs():
    """A known-good trial: successor of 7 in [3, 7, 1, 9, 4] is 1."""
    return dict(sequence=SEQ, item=SEQ[1], rule=RULE_SUCC, answer=SEQ[2], item_pos=1)


def test_trial_accepts_a_consistent_trial():
    trial = Trial(**_valid_trial_kwargs())
    assert trial.item.item() == 7
    assert trial.answer.item() == 1


@pytest.mark.parametrize(
    "override, why",
    [
        ({"item": SEQ[0]}, "item does not sit at item_pos"),
        ({"answer": SEQ[0]}, "answer is the predecessor, not the successor"),
        ({"rule": RULE_PRED}, "answer no longer matches the rule"),
        ({"rule": 2}, "unknown rule code"),
        ({"item_pos": 99}, "item_pos out of range"),
        ({"item_pos": -1}, "negative item_pos would wrap around"),
        ({"sequence": torch.tensor([3, 3, 1, 9, 4])}, "duplicate items break the bijection"),
        ({"item": SEQ[4], "answer": SEQ[0], "item_pos": 4}, "succ on the tail violates policy A"),
    ],
)
def test_trial_rejects_inconsistent_fields(override, why):
    kwargs = _valid_trial_kwargs() | override
    with pytest.raises(AssertionError):
        Trial(**kwargs)


def test_trial_is_frozen():
    trial = Trial(**_valid_trial_kwargs())
    with pytest.raises(dataclasses.FrozenInstanceError):
        trial.rule = RULE_PRED


# --------------------------------------------------------------------------
# make_batch: shapes, dtypes, and — the point of the dataclass — wiring.
# --------------------------------------------------------------------------

def test_make_batch_shapes_and_dtypes():
    batch = make_batch(N, L, B, make_rng(0))
    assert isinstance(batch, Batch)
    assert batch.sequences.shape == (B, L)
    assert batch.sequences.dtype == torch.long
    for field in (batch.items, batch.rules, batch.answers, batch.item_pos):
        assert field.shape == (B,)
        assert field.dtype == torch.long


def test_make_batch_fields_are_wired_to_the_right_columns():
    """`answers` and `item_pos` are both [B] long tensors, so swapping them is
    invisible to shape and dtype checks. This is what catches that.
    """
    batch = make_batch(N, L, B, make_rng(1))
    rows = torch.arange(B)
    assert torch.equal(batch.items, batch.sequences[rows, batch.item_pos])
    offset = torch.where(batch.rules == RULE_SUCC, 1, -1)
    assert torch.equal(batch.answers, batch.sequences[rows, batch.item_pos + offset])


def test_make_batch_rows_have_unique_items():
    batch = make_batch(N, L, 200, make_rng(2))
    for row in batch.sequences:
        assert len(torch.unique(row)) == L


def test_batch_is_frozen():
    batch = make_batch(N, L, 2, make_rng(0))
    with pytest.raises(dataclasses.FrozenInstanceError):
        batch.sequences = torch.zeros(1)


# --------------------------------------------------------------------------
# RNG semantics. The third test is the one that actually pays off later.
# --------------------------------------------------------------------------

def test_same_seed_is_reproducible():
    a = make_batch(N, L, B, make_rng(0))
    b = make_batch(N, L, B, make_rng(0))
    assert torch.equal(a.sequences, b.sequences)
    assert torch.equal(a.items, b.items)
    assert torch.equal(a.rules, b.rules)
    assert torch.equal(a.answers, b.answers)
    assert torch.equal(a.item_pos, b.item_pos)


def test_one_generator_advances_its_stream():
    """Pins down that we pass a stream, not a seed.

    If someone re-seeds inside sample_trial, every trial in a batch becomes
    identical and this is the only thing that would notice.
    """
    gen = make_rng(0)
    a = make_batch(N, L, B, gen)
    b = make_batch(N, L, B, gen)
    assert not torch.equal(a.sequences, b.sequences)


def test_batch_rows_are_not_all_identical():
    """Same failure mode as above, seen from inside a single batch."""
    batch = make_batch(N, L, B, make_rng(0))
    assert len(torch.unique(batch.sequences, dim=0)) > 1


def test_data_is_isolated_from_the_global_rng():
    """Changing model init must not change the training data.

    Without this, bumping hidden size from 64 to 128 consumes a different number
    of draws from the global RNG and silently resamples the dataset, confounding
    every hyperparameter comparison.
    """
    torch.manual_seed(123)
    a = make_batch(N, L, B, make_rng(0))

    torch.randn(1000)  # pretend a model was just initialised
    torch.manual_seed(456)
    b = make_batch(N, L, B, make_rng(0))

    assert torch.equal(a.sequences, b.sequences)
    assert torch.equal(a.answers, b.answers)


# --------------------------------------------------------------------------
# Marginal distributions. Fixed seed, so deterministic rather than statistical.
# --------------------------------------------------------------------------

def test_rule_is_balanced_and_answers_are_uniform():
    batch = make_batch(N, L, 10000, make_rng(7))

    p_succ = (batch.rules == RULE_SUCC).float().mean().item()
    assert 0.47 < p_succ < 0.53

    # Chance level must be exactly 1/N, otherwise accuracy numbers are meaningless.
    freq = torch.bincount(batch.answers, minlength=N).float()
    freq /= freq.sum()
    assert (freq - 1 / N).abs().max().item() < 0.015
