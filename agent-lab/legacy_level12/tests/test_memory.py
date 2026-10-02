"""Tests for src/memory.py.

The memory is the ground truth the controller queries. If it is wrong, the
sanity check in step 3 fails for reasons that have nothing to do with attention,
and the training in step 4 optimises against a lie.

Two kinds of oracle appear here, and the distinction matters:

  - Hand-computed constants (`[3, 7, 1, 9, 4]` -> the successor of 7 is token 1).
    These pin the *definition*. Nothing in src/ can move them.
  - `_naive_memory`, a slow reference implementation written to look like the
    maths rather than to be fast. It pins the *vectorised implementation* against
    an independent one. It is deliberately never deleted: it is the only thing
    that catches an off-by-one when someone re-derives the shifts.
"""

import pytest
import torch

from src.memory import attend, make_memory, split_value
from src.task import RULE_SUCC, make_batch, make_rng

N = 10  # number of distinct item tokens
L = 5   # sequence length
D = 32  # embedding dim
B = 4   # batch size

# The one sequence we reason about by hand.
#   position:      0  1  2  3  4
SEQ = torch.tensor([3, 7, 1, 9, 4])
BATCHED_SEQ = SEQ.unsqueeze(0)  # [1, L]


@pytest.fixture
def embeddings() -> torch.Tensor:
    return torch.randn(N, D, generator=make_rng(0))


def _naive_memory(sequences: torch.Tensor, embeddings: torch.Tensor):
    """Reference implementation. Reads like the definition; do not optimise it.

    keys[b, i]   = E[s_i]
    values[b, i] = [E[s_{i-1}] ; E[s_{i+1}]], zeros where the neighbour is missing
    """
    batch, length = sequences.shape
    d = embeddings.shape[-1]
    keys = torch.zeros(batch, length, d, dtype=embeddings.dtype)
    values = torch.zeros(batch, length, 2 * d, dtype=embeddings.dtype)
    zero = torch.zeros(d, dtype=embeddings.dtype)

    for b in range(batch):
        for i in range(length):
            keys[b, i] = embeddings[sequences[b, i]]
            pred = zero if i == 0 else embeddings[sequences[b, i - 1]]
            succ = zero if i == length - 1 else embeddings[sequences[b, i + 1]]
            values[b, i] = torch.cat([pred, succ])
    return keys, values


# --------------------------------------------------------------------------
# Ground truth. Every expected index below was worked out by a human.
# --------------------------------------------------------------------------

def test_keys_are_the_item_embeddings(embeddings):
    keys, _ = make_memory(BATCHED_SEQ, embeddings)
    for i, token in enumerate([3, 7, 1, 9, 4]):
        assert torch.equal(keys[0, i], embeddings[token])


@pytest.mark.parametrize(
    "i, want_pred, want_succ",
    [
        (1, 3, 1),  # neighbours of 7 are 3 and 1  -- token 1, not token 9
        (2, 7, 9),  # neighbours of 1 are 7 and 9
        (3, 1, 4),  # neighbours of 9 are 1 and 4
    ],
)
def test_values_hold_the_right_neighbours(embeddings, i, want_pred, want_succ):
    _, values = make_memory(BATCHED_SEQ, embeddings)
    assert torch.equal(values[0, i, :D], embeddings[want_pred]), "first half must be pred"
    assert torch.equal(values[0, i, D:], embeddings[want_succ]), "second half must be succ"


def test_pred_half_comes_first(embeddings):
    """Guards the layout against a global swap of the two halves.

    Reversing them still trains, still converges, and answers every query with
    the wrong neighbour.
    """
    _, values = make_memory(BATCHED_SEQ, embeddings)
    pred, succ = split_value(values)
    assert torch.equal(pred[0, 1], embeddings[3])
    assert torch.equal(succ[0, 1], embeddings[1])


def test_boundary_halves_are_zero_and_the_others_are_not(embeddings):
    _, values = make_memory(BATCHED_SEQ, embeddings)
    pred, succ = split_value(values)
    assert bool((pred[0, 0] == 0).all()), "the head has no predecessor"
    assert bool((succ[0, L - 1] == 0).all()), "the tail has no successor"
    # The *other* half of each boundary slot must still carry a real embedding,
    # otherwise a query on the head or the tail loses its answer.
    assert torch.equal(succ[0, 0], embeddings[7])
    assert torch.equal(pred[0, L - 1], embeddings[9])


# --------------------------------------------------------------------------
# The vectorised implementation against an independent reference.
# --------------------------------------------------------------------------

def test_matches_the_naive_reference(embeddings):
    sequences = make_batch(N, L, 64, make_rng(1)).sequences
    keys_fast, values_fast = make_memory(sequences, embeddings)
    keys_slow, values_slow = _naive_memory(sequences, embeddings)
    # Pure gather and copy, no arithmetic: the results must be bit-identical.
    assert torch.equal(keys_fast, keys_slow)
    assert torch.equal(values_fast, values_slow)


def test_shapes(embeddings):
    sequences = make_batch(N, L, B, make_rng(2)).sequences
    keys, values = make_memory(sequences, embeddings)
    assert keys.shape == (B, L, D)
    assert values.shape == (B, L, 2 * D)


def test_keys_come_from_the_table_that_was_passed_in(embeddings):
    """The fatal level-1 bug is two different embedding tables.

    If `make_memory` ever built its own, content matching against a query encoded
    with the model's table would be meaningless. This pins that it uses ours.
    """
    sequences = make_batch(N, L, B, make_rng(3)).sequences
    keys, _ = make_memory(sequences, embeddings)
    assert torch.equal(keys, embeddings[sequences])


def test_works_on_a_single_unbatched_sequence(embeddings):
    keys_1d, values_1d = make_memory(SEQ, embeddings)
    keys_2d, values_2d = make_memory(BATCHED_SEQ, embeddings)
    assert keys_1d.shape == (L, D)
    assert values_1d.shape == (L, 2 * D)
    assert torch.equal(keys_1d, keys_2d[0])
    assert torch.equal(values_1d, values_2d[0])


def test_degenerate_length_two_sequence(embeddings):
    """L == 2: both slots have exactly one zero half. Must not be rejected."""
    _, values = make_memory(torch.tensor([[3, 7]]), embeddings)
    pred, succ = split_value(values)
    assert bool((pred[0, 0] == 0).all())
    assert torch.equal(succ[0, 0], embeddings[7])
    assert torch.equal(pred[0, 1], embeddings[3])
    assert bool((succ[0, 1] == 0).all())


def test_rejects_a_non_matrix_embedding_table(embeddings):
    with pytest.raises(AssertionError):
        make_memory(BATCHED_SEQ, embeddings.unsqueeze(0))


# --------------------------------------------------------------------------
# split_value
# --------------------------------------------------------------------------

def test_split_value_roundtrip(embeddings):
    _, values = make_memory(BATCHED_SEQ, embeddings)
    pred, succ = split_value(values)
    assert pred.shape == succ.shape == (1, L, D)
    assert torch.equal(torch.cat([pred, succ], dim=-1), values)


# --------------------------------------------------------------------------
# dtype / device inheritance, and gradient flow.
# --------------------------------------------------------------------------

def test_zero_halves_inherit_the_embedding_dtype():
    """A hardcoded `torch.zeros(d)` would silently promote everything to float64.

    torch.cat type-promotes rather than raising, so this is the only place the
    regression would show up.
    """
    table = torch.randn(N, D, dtype=torch.float64)
    keys, values = make_memory(BATCHED_SEQ, table)
    assert keys.dtype == torch.float64
    assert values.dtype == torch.float64


def test_gradients_reach_exactly_the_rows_in_the_sequence():
    """No detach: the memory is differentiable w.r.t. the shared table.

    And only the L rows actually present in the sequence receive gradient --
    a memory that touched other rows would be leaking information.
    """
    table = torch.randn(N, D, requires_grad=True)
    keys, values = make_memory(BATCHED_SEQ, table)
    assert keys.requires_grad and values.requires_grad

    (keys.sum() + values.sum()).backward()
    touched = (table.grad.abs().sum(dim=-1) > 0).nonzero().flatten()
    assert sorted(touched.tolist()) == sorted(SEQ.tolist())


# --------------------------------------------------------------------------
# The two modules meet.
# --------------------------------------------------------------------------

def test_memory_consumes_a_task_batch(embeddings):
    """`Batch.sequences` is the only field memory is allowed to see."""
    batch = make_batch(N, L, B, make_rng(4))
    keys, values = make_memory(batch.sequences, embeddings)
    assert keys.shape == (B, L, D)
    assert values.shape == (B, L, 2 * D)

    # The answer to every query in the batch really is sitting in the memory, in
    # the half the rule selects. This is the property step 3 leans on.
    pred, succ = split_value(values)
    rows = torch.arange(B)
    retrieved_succ = succ[rows, batch.item_pos]
    retrieved_pred = pred[rows, batch.item_pos]
    is_succ = batch.rules == RULE_SUCC
    retrieved = torch.where(is_succ.unsqueeze(-1), retrieved_succ, retrieved_pred)
    assert torch.equal(retrieved, embeddings[batch.answers])


# --------------------------------------------------------------------------
# attend: reading the memory.
# --------------------------------------------------------------------------

def test_attend_returns_a_probability_distribution(embeddings):
    keys, values = make_memory(BATCHED_SEQ, embeddings)
    retrieved, attn = attend(embeddings[SEQ[1]].unsqueeze(0), keys, values)
    assert attn.shape == (1, L)
    assert retrieved.shape == (1, 2 * D)
    assert bool((attn >= 0).all())
    assert torch.allclose(attn.sum(dim=-1), torch.ones(1))


@pytest.mark.parametrize("i", range(L))
def test_attend_peaks_on_the_queried_item(embeddings, i):
    """Content matching: querying with an item's embedding finds that item's slot."""
    keys, values = make_memory(BATCHED_SEQ, embeddings)
    _, attn = attend(embeddings[SEQ[i]].unsqueeze(0), keys, values)
    assert attn.argmax(dim=-1).item() == i


def test_attend_is_a_weighted_sum_of_the_values(embeddings):
    keys, values = make_memory(BATCHED_SEQ, embeddings)
    retrieved, attn = attend(embeddings[SEQ[2]].unsqueeze(0), keys, values)
    manual = (attn.unsqueeze(-1) * values).sum(dim=-2)
    assert torch.allclose(retrieved, manual, atol=1e-6)


def test_attend_scales_the_scores_by_one_over_sqrt_d():
    """The 1/sqrt(d) temperature. Nothing else in the suite would notice it going missing.

    Dropping it leaves every argmax unchanged, so accuracy stays at 100% and the
    untrained sanity check still passes. It only bites during training: scores
    grow with d, the softmax saturates, and the gradient through attention dies.
    """
    keys = torch.tensor([[2.0, 0.0, 0.0, 0.0],      # [L=2, d=4]
                         [0.0, 2.0, 0.0, 0.0]])
    values = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # width is irrelevant here
    query = torch.tensor([2.0, 0.0, 0.0, 0.0])

    _, attn = attend(query, keys, values)

    # raw scores are [4, 0]; divided by sqrt(4) they are [2, 0]
    assert torch.allclose(attn, torch.softmax(torch.tensor([2.0, 0.0]), dim=-1), atol=1e-6)
    # Hand-computed: e^2 / (e^2 + 1) = 0.8808. Unscaled it would be 0.9820.
    assert abs(attn[0].item() - 0.8808) < 1e-3


def test_attend_rejects_a_query_of_the_wrong_width(embeddings):
    keys, values = make_memory(BATCHED_SEQ, embeddings)
    with pytest.raises(AssertionError):
        attend(torch.randn(1, D + 1), keys, values)


def test_attend_unbatched_matches_batched(embeddings):
    keys_1d, values_1d = make_memory(SEQ, embeddings)
    retrieved_1d, attn_1d = attend(embeddings[SEQ[1]], keys_1d, values_1d)
    assert attn_1d.shape == (L,)
    assert retrieved_1d.shape == (2 * D,)

    keys_2d, values_2d = make_memory(BATCHED_SEQ, embeddings)
    retrieved_2d, attn_2d = attend(embeddings[SEQ[1]].unsqueeze(0), keys_2d, values_2d)
    assert torch.allclose(attn_1d, attn_2d[0])
    assert torch.allclose(retrieved_1d, retrieved_2d[0])


def test_untrained_pipeline_recovers_every_answer(embeddings):
    """The claim step 3 exists to establish, in miniature.

    A perfect controller would emit q = E[item]. With a random frozen table and
    d=32 the whole read path is then exact -- no tolerance, no "mostly".
    """
    batch = make_batch(N, L, 512, make_rng(5))
    keys, values = make_memory(batch.sequences, embeddings)
    retrieved, attn = attend(embeddings[batch.items], keys, values)

    pred, succ = split_value(retrieved)
    is_succ = (batch.rules == RULE_SUCC).unsqueeze(-1)
    selected = torch.where(is_succ, succ, pred)
    predictions = (selected @ embeddings.T).argmax(dim=-1)

    assert torch.equal(attn.argmax(dim=-1), batch.item_pos), "attention must find the item"
    assert torch.equal(predictions, batch.answers), "the retrieved half must decode to the answer"
