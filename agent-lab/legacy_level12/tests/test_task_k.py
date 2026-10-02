"""Tests for the k-hop traversal data layer (src/task_k.py).

Like tests/test_task.py, this file must never be allowed to rot: it pins the task
invariants the whole level-2 experiment rests on. Oracle answers are hand-written
here, never re-derived from the code under test.

Boundary policy A, generalized to k hops, is the thing most worth protecting: a
chain that would run off either end must be impossible to construct, not merely
unlikely to be sampled.
"""

import pytest
import torch

from src.task import RULE_NAMES, RULE_PRED, RULE_SUCC, make_query, make_rng
from src.task_k import (
    PAD,
    KBatch,
    KTrial,
    make_batch_k,
    make_hop_trajectory,
    sample_trial_k,
)

N, L, B = 10, 8, 64


# ---- make_hop_trajectory: hand-computed oracles ----------------------------

# sequence, rule, item_pos, k, expected chain z_0..z_k
_ORACLES = [
    (torch.tensor([3, 7, 1, 9, 4]), RULE_SUCC, 1, 1, [7, 1]),
    (torch.tensor([3, 7, 1, 9, 4]), RULE_SUCC, 0, 3, [3, 7, 1, 9]),
    (torch.tensor([3, 7, 1, 9, 4]), RULE_PRED, 4, 1, [4, 9]),
    (torch.tensor([3, 7, 1, 9, 4]), RULE_PRED, 4, 4, [4, 9, 1, 7, 3]),
    (torch.tensor([5, 2, 8, 0, 6, 1]), RULE_SUCC, 2, 3, [8, 0, 6, 1]),
    (torch.tensor([5, 2, 8, 0, 6, 1]), RULE_PRED, 3, 2, [0, 8, 2]),
]


@pytest.mark.parametrize("sequence, rule, item_pos, k, expected", _ORACLES)
def test_make_hop_trajectory_matches_hand_oracle(sequence, rule, item_pos, k, expected):
    item, hop_items, answer = make_hop_trajectory(sequence, rule, item_pos, k)
    assert hop_items.tolist() == expected
    assert item.item() == expected[0]
    assert answer.item() == expected[-1]
    assert hop_items.shape == (k + 1,)


def test_k1_trajectory_agrees_with_level1_make_query():
    """k=1 must reproduce level 1 exactly: hop_items = [item, answer]."""
    seq = torch.tensor([3, 7, 1, 9, 4])
    for rule in (RULE_SUCC, RULE_PRED):
        for item_pos in range(len(seq)):
            legal = (rule == RULE_SUCC and item_pos < len(seq) - 1) or (
                rule == RULE_PRED and item_pos > 0
            )
            if not legal:
                continue
            item1, answer1, _ = make_query(seq, rule, item_pos)
            item, hop_items, answer = make_hop_trajectory(seq, rule, item_pos, 1)
            assert item.item() == item1.item()
            assert answer.item() == answer1.item()
            assert hop_items.tolist() == [item1.item(), answer1.item()]


# ---- boundary policy A, generalized to k hops ------------------------------

def test_chain_running_off_the_tail_raises():
    seq = torch.tensor([3, 7, 1, 9, 4])  # L=5
    # succ from pos 3 with k=2 would need pos 5, which does not exist.
    with pytest.raises(AssertionError, match="no answer under boundary policy A"):
        make_hop_trajectory(seq, RULE_SUCC, item_pos=3, k=2)


def test_chain_running_off_the_head_raises():
    seq = torch.tensor([3, 7, 1, 9, 4])
    # pred from pos 1 with k=2 would need pos -1.
    with pytest.raises(AssertionError, match="no answer under boundary policy A"):
        make_hop_trajectory(seq, RULE_PRED, item_pos=1, k=2)


def test_k_must_be_in_range():
    seq = torch.tensor([3, 7, 1, 9, 4])  # L=5, so k <= 4
    with pytest.raises(AssertionError, match="need 1 <= k <= L-1"):
        make_hop_trajectory(seq, RULE_SUCC, item_pos=0, k=5)
    with pytest.raises(AssertionError, match="need 1 <= k <= L-1"):
        make_hop_trajectory(seq, RULE_SUCC, item_pos=0, k=0)


def test_unknown_rule_raises_value_error():
    seq = torch.tensor([3, 7, 1, 9, 4])
    with pytest.raises(ValueError, match="Unknown rule"):
        make_hop_trajectory(seq, rule=99, item_pos=0, k=1)


# ---- KTrial.__post_init__ rejects inconsistent trials ----------------------

def _valid_trial() -> KTrial:
    seq = torch.tensor([3, 7, 1, 9, 4])
    item, hop_items, answer = make_hop_trajectory(seq, RULE_SUCC, item_pos=0, k=3)
    return KTrial(sequence=seq, item=item, rule=RULE_SUCC, k=3,
                  hop_items=hop_items, answer=answer, item_pos=0)


def test_valid_trial_constructs():
    t = _valid_trial()
    assert t.hop_items.tolist() == [3, 7, 1, 9]


def test_post_init_rejects_wrong_answer():
    seq = torch.tensor([3, 7, 1, 9, 4])
    _, hop_items, _ = make_hop_trajectory(seq, RULE_SUCC, item_pos=0, k=3)
    with pytest.raises(AssertionError, match="answer must be hop_items"):
        KTrial(sequence=seq, item=seq[0], rule=RULE_SUCC, k=3,
               hop_items=hop_items, answer=torch.tensor(4), item_pos=0)


def test_post_init_rejects_hop_items_of_wrong_length():
    seq = torch.tensor([3, 7, 1, 9, 4])
    with pytest.raises(AssertionError, match=r"hop_items must be"):
        KTrial(sequence=seq, item=seq[0], rule=RULE_SUCC, k=3,
               hop_items=torch.tensor([3, 7, 1]), answer=torch.tensor(1), item_pos=0)


def test_post_init_rejects_broken_chain():
    seq = torch.tensor([3, 7, 1, 9, 4])
    # Right shape, right endpoints, but a corrupted middle node.
    bad = torch.tensor([3, 0, 1, 9])
    with pytest.raises(AssertionError, match=r"hop_items\[1\] is not"):
        KTrial(sequence=seq, item=seq[0], rule=RULE_SUCC, k=3,
               hop_items=bad, answer=torch.tensor(9), item_pos=0)


def test_post_init_rejects_item_not_at_item_pos():
    seq = torch.tensor([3, 7, 1, 9, 4])
    _, hop_items, answer = make_hop_trajectory(seq, RULE_SUCC, item_pos=0, k=3)
    with pytest.raises(AssertionError):
        KTrial(sequence=seq, item=seq[0], rule=RULE_SUCC, k=3,
               hop_items=hop_items, answer=answer, item_pos=2)  # 3 is at pos 0, not 2


# ---- sampling ---------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_sampled_trials_are_self_consistent(k):
    gen = make_rng(0)
    for _ in range(200):
        t = sample_trial_k(N, L, gen, k=k)  # KTrial.__post_init__ re-validates
        assert t.k == k
        assert t.item.item() == t.sequence[t.item_pos].item()
        assert len(torch.unique(t.sequence)) == L


def test_sampled_item_pos_respects_the_boundary():
    """succ never starts where its chain would overrun; pred symmetric."""
    gen = make_rng(1)
    for _ in range(500):
        t = sample_trial_k(N, L, gen, k_choices=(1, 2, 3))
        if t.rule == RULE_SUCC:
            assert t.item_pos <= L - 1 - t.k
        else:
            assert t.item_pos >= t.k


def test_k_choices_are_all_reachable_and_balanced():
    gen = make_rng(2)
    ks = torch.tensor([sample_trial_k(N, L, gen, k_choices=(1, 2, 3)).k for _ in range(3000)])
    counts = torch.bincount(ks, minlength=4)
    assert counts[1] > 0 and counts[2] > 0 and counts[3] > 0
    fracs = counts[1:4].float() / 3000
    assert torch.all((fracs > 0.28) & (fracs < 0.39)), fracs  # ~1/3 each


def test_rule_is_balanced():
    gen = make_rng(3)
    rules = torch.tensor([sample_trial_k(N, L, gen, k=2).rule for _ in range(3000)])
    p_succ = (rules == RULE_SUCC).float().mean().item()
    assert 0.47 < p_succ < 0.53, p_succ


# ---- KBatch: stacking and padding ------------------------------------------

def test_batch_shapes_and_answer_alignment():
    gen = make_rng(0)
    batch = make_batch_k(N, L, B, gen, k_choices=(1, 2, 3))
    assert isinstance(batch, KBatch)
    assert batch.sequences.shape == (B, L)
    assert batch.items.shape == (B,)
    assert batch.hop_items.shape == (B, 3 + 1)  # k_max = max(k_choices) = 3
    for b in range(B):
        k = batch.ks[b].item()
        assert batch.answers[b].item() == batch.hop_items[b, k].item()
        assert batch.items[b].item() == batch.hop_items[b, 0].item()


def test_hop_items_padding_is_the_sentinel_beyond_k():
    gen = make_rng(5)
    batch = make_batch_k(N, L, B, gen, k_choices=(1, 2, 3))
    for b in range(B):
        k = batch.ks[b].item()
        assert torch.all(batch.hop_items[b, : k + 1] != PAD)  # real chain, no sentinel
        assert torch.all(batch.hop_items[b, k + 1:] == PAD)   # rest is all sentinel


def test_kmax_is_fixed_by_the_request_not_the_draw():
    """Width is max(k_choices), even if this particular draw missed the top k."""
    gen = make_rng(7)
    batch = make_batch_k(N, L, 4, gen, k_choices=(1, 2, 5))
    assert batch.hop_items.shape[1] == 5 + 1


def test_fixed_k_batch_has_no_padding():
    gen = make_rng(8)
    batch = make_batch_k(N, L, B, gen, k=2)
    assert batch.hop_items.shape == (B, 3)  # k+1 columns, all real
    assert torch.all(batch.hop_items != PAD)


# ---- generator isolation (same discipline as test_task.py) -----------------

def test_data_is_reproducible_from_the_generator():
    a = make_batch_k(N, L, B, make_rng(123), k_choices=(1, 2, 3))
    b = make_batch_k(N, L, B, make_rng(123), k_choices=(1, 2, 3))
    assert torch.equal(a.sequences, b.sequences)
    assert torch.equal(a.hop_items, b.hop_items)
    assert torch.equal(a.ks, b.ks)


def test_data_is_isolated_from_the_global_rng():
    torch.manual_seed(0)
    a = make_batch_k(N, L, B, make_rng(1), k_choices=(1, 2, 3))
    torch.manual_seed(99999)  # perturb the global stream
    b = make_batch_k(N, L, B, make_rng(1), k_choices=(1, 2, 3))
    assert torch.equal(a.sequences, b.sequences), "sampling must not touch the global RNG"
