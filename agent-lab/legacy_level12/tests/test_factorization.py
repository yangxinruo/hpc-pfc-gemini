"""Tests for scripts/factorization.py.

The training in this script is exercised by running it, not by unit tests. What
is worth pinning here is the pure combinatorial logic -- especially the item_pos
sampling in batch_from_pool, which duplicates a few lines of task.sample_trial so
the experiment does not have to modify src/task.py. Duplicated logic is exactly
what drifts, so it is checked against the task's own semantics.
"""

import torch

from scripts.factorization import L, N, batch_from_pool, make_pool
from src.task import RULE_PRED, RULE_SUCC, make_rng


def test_make_pool_returns_distinct_valid_sequences():
    pool = make_pool(50, make_rng(0))
    assert pool.shape == (50, L)
    # every sequence is distinct
    assert len({tuple(row.tolist()) for row in pool}) == 50
    # items within a sequence are distinct (content-matching prerequisite)
    for row in pool:
        assert len(torch.unique(row)) == L


def test_batch_from_pool_draws_only_from_the_pool():
    pool = make_pool(30, make_rng(1))
    pool_set = {tuple(row.tolist()) for row in pool}
    seqs, _, _, _ = batch_from_pool(pool, 2000, make_rng(2))
    for row in seqs:
        assert tuple(row.tolist()) in pool_set


def test_batch_from_pool_answers_are_the_correct_neighbours():
    """The heart of the duplicated logic: succ -> next item, pred -> previous,
    and the boundary policy (succ never on the tail, pred never on the head)."""
    pool = make_pool(30, make_rng(3))
    seqs, items, rules, answers = batch_from_pool(pool, 4000, make_rng(4))

    rows = torch.arange(seqs.shape[0])
    # each item sits at exactly one position in its sequence
    item_pos = (seqs == items.unsqueeze(1)).int().argmax(1)
    assert torch.equal(seqs[rows, item_pos], items)

    is_succ = rules == RULE_SUCC
    is_pred = rules == RULE_PRED
    assert (item_pos[is_succ] <= L - 2).all(), "succ query must never sit on the tail"
    assert (item_pos[is_pred] >= 1).all(), "pred query must never sit on the head"

    answer_pos = torch.where(is_succ, item_pos + 1, item_pos - 1)
    assert torch.equal(answers, seqs[rows, answer_pos])


def test_rules_are_balanced():
    pool = make_pool(30, make_rng(5))
    _, _, rules, _ = batch_from_pool(pool, 20000, make_rng(6))
    p_succ = (rules == RULE_SUCC).float().mean().item()
    assert 0.47 < p_succ < 0.53
