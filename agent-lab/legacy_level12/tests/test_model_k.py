"""Tests for the multi-step controller (src/model_k.py).

These pin the level-2 red line (the sequence reaches the controller only through
attend, and propagates only through the feedback map), the mixed-k gather, the
feedback maps F0/F1/F2, and the recurrence-usage facts that separate "used" from
"needed" (weight_hh is alive multi-step, dead under the C2 hidden reset).
"""

import inspect

import pytest
import torch

from src.memory import make_memory
from src.task import RULE_PRED, RULE_SUCC, make_rng
from src.task_k import make_batch_k
from src.model_k import (
    ControllerKConfig,
    ModelOutputK,
    MultiStepController,
    gather_final_logits,
)

N, L, D, B = 20, 10, 32, 32


def build(**overrides) -> tuple[MultiStepController, torch.Tensor]:
    cfg = ControllerKConfig(n=N, l=L, d=D, d_rule=D, h=64, **overrides)
    emb = torch.randn(N, D, generator=make_rng(0))
    return MultiStepController(cfg, emb), emb


def run(model, emb, seed, k=None, k_choices=(1, 2, 3), **fwd):
    gen = make_rng(seed)
    batch = make_batch_k(N, L, B, gen, k=k, k_choices=k_choices)
    keys, values = make_memory(batch.sequences, emb)
    out = model(batch.items, batch.rules, keys, values, **fwd)
    return batch, out


# ---- shapes and gather ------------------------------------------------------

def test_output_shapes_carry_the_step_axis():
    model, emb = build(k_max=3)
    batch, out = run(model, emb, seed=1)
    assert isinstance(out, ModelOutputK)
    assert out.logits.shape == (B, 3, N)
    assert out.attn.shape == (B, 3, L)
    assert out.hidden.shape == (B, 3, 64)
    assert out.node_emb.shape == (B, 3, D)


def test_gather_final_logits_picks_step_k_minus_1():
    logits = torch.randn(4, 3, N)
    ks = torch.tensor([1, 2, 3, 2])
    got = gather_final_logits(logits, ks)
    for b, k in enumerate(ks.tolist()):
        assert torch.equal(got[b], logits[b, k - 1])


def test_gather_rejects_k_out_of_range():
    logits = torch.randn(4, 3, N)
    with pytest.raises(AssertionError, match=r"every k must be in"):
        gather_final_logits(logits, torch.tensor([1, 2, 4, 2]))  # 4 > k_max=3


def test_node_emb_step0_is_the_start_item_embedding():
    model, emb = build(k_max=3)
    batch, out = run(model, emb, seed=2)
    assert torch.equal(out.node_emb[:, 0], emb[batch.items])


# ---- the red line -----------------------------------------------------------

@pytest.mark.parametrize("rule_schedule", ["every_step", "step0_only"])
def test_step0_hidden_and_query_ignore_the_sequence(rule_schedule):
    """Two disjoint sequences + same (item, rule) -> identical h_0, q_0.

    The sequence must reach the controller only through attend, so the first
    hidden and query (computed before any attend) cannot depend on it. logits[:, 0]
    *should* differ, because that is where the memory enters.
    """
    model, emb = build(k_max=2, rule_schedule=rule_schedule)
    model.eval()

    seq_a = torch.tensor([[3, 7, 1, 9, 4, 2, 5, 8, 6, 0]])
    seq_b = torch.tensor([[0, 7, 6, 5, 2, 8, 1, 4, 9, 3]])  # 7 at same position, rest reordered
    items = torch.tensor([7])
    rules = torch.tensor([RULE_SUCC])

    with torch.no_grad():
        ka, va = make_memory(seq_a, emb)
        kb, vb = make_memory(seq_b, emb)
        out_a = model(items, rules, ka, va)
        out_b = model(items, rules, kb, vb)

    assert torch.equal(out_a.hidden[:, 0], out_b.hidden[:, 0]), "h_0 must not see the sequence"
    assert torch.equal(out_a.query[:, 0], out_b.query[:, 0]), "q_0 must not see the sequence"
    assert not torch.equal(out_a.logits[:, 0], out_b.logits[:, 0]), "logits must differ via memory"


def test_forward_signature_has_no_sequence_argument():
    model, _ = build()
    params = list(inspect.signature(model.forward).parameters)
    assert params == ["items", "rules", "keys", "values",
                      "zero_hidden", "cut_feedback", "teacher_next"], params
    assert "sequence" not in params and "sequences" not in params


# ---- feedback maps F0 / F1 / F2 --------------------------------------------

def test_F0_feeds_the_readout_vector_back():
    """F0: e_1 = v_0, and logits_0 = v_0 @ E.T, so node_emb[:,1] @ E.T == logits[:,0]."""
    model, emb = build(k_max=2, phi="F0")
    _, out = run(model, emb, seed=3)
    recon = out.node_emb[:, 1] @ emb.T
    assert torch.allclose(recon, out.logits[:, 0], atol=1e-5)


def test_F1_feeds_the_soft_vocabulary_projection():
    model, emb = build(k_max=2, phi="F1", tau=0.7)
    _, out = run(model, emb, seed=3)
    expected = torch.softmax(out.logits[:, 0] / 0.7, dim=-1) @ emb
    assert torch.allclose(out.node_emb[:, 1], expected, atol=1e-6)


def test_F2_feeds_the_hard_snapped_embedding():
    """F2 forward value is E[argmax logits_0], despite the straight-through gradient."""
    model, emb = build(k_max=2, phi="F2")
    _, out = run(model, emb, seed=3)
    expected = emb[out.logits[:, 0].argmax(dim=-1)]
    # Straight-through: forward value is e_soft + (e_hard - e_soft), which equals
    # e_hard mathematically but not bit-exactly in float, so allclose not equal.
    assert torch.allclose(out.node_emb[:, 1], expected, atol=1e-5)


def test_F2_straight_through_lets_gradient_flow_to_the_head():
    model, emb = build(k_max=2, phi="F2")
    _, out = run(model, emb, seed=3)
    gather_final_logits(out.logits, torch.full((B,), 2)).sum().backward()
    w = dict(model.named_parameters())["head.0.weight"]
    assert w.grad is not None and w.grad.abs().sum() > 0, "STE must pass gradient through F2"


# ---- controls: cut_feedback -------------------------------------------------

def test_cut_feedback_freezes_the_query_node():
    """C3: every step re-queries E[z_0]; node_emb is constant across steps."""
    model, emb = build(k_max=3, phi="F0")
    batch, out = run(model, emb, seed=4, cut_feedback=True)
    e0 = emb[batch.items]
    for t in range(3):
        assert torch.equal(out.node_emb[:, t], e0)


def test_teacher_forcing_feeds_the_true_next_node():
    """teacher_next overrides the feedback: node_emb[:, t>=1] == E[z_t]."""
    model, emb = build(k_max=3, phi="F0")
    gen = make_rng(9)
    batch = make_batch_k(N, L, B, gen, k=3)  # fixed k=3, no padding
    keys, values = make_memory(batch.sequences, emb)
    teacher_next = batch.hop_items[:, 1:]     # z_1, z_2, z_3
    out = model(batch.items, batch.rules, keys, values, teacher_next=teacher_next)
    assert torch.equal(out.node_emb[:, 0], emb[batch.items])       # z_0 always
    assert torch.equal(out.node_emb[:, 1], emb[batch.hop_items[:, 1]])  # z_1 forced
    assert torch.equal(out.node_emb[:, 2], emb[batch.hop_items[:, 2]])  # z_2 forced


def test_teacher_next_shape_is_checked():
    model, emb = build(k_max=3)
    batch, _ = run(model, emb, seed=4, k=3)  # placeholder; build memory below
    keys, values = make_memory(batch.sequences, emb)
    with pytest.raises(AssertionError, match="teacher_next must be"):
        model(batch.items, batch.rules, keys, values,
              teacher_next=batch.hop_items[:, 1:3])  # wrong width


# ---- recurrence: used multi-step, dead under the C2 reset -------------------

@pytest.mark.parametrize("rule_schedule", ["every_step", "step0_only"])
def test_recurrent_weights_are_alive_multi_step(rule_schedule):
    """Multi-step flips level 1's dead-weight fact: W_hh now receives gradient."""
    model, emb = build(k_max=2, rule_schedule=rule_schedule)
    _, out = run(model, emb, seed=5, k=2)
    gather_final_logits(out.logits, torch.full((B,), 2)).sum().backward()
    w_hh = dict(model.named_parameters())["gru_cell.weight_hh"]
    assert w_hh.grad is not None and w_hh.grad.abs().sum() > 0, (
        "multi-step recurrence must reach weight_hh (used, not necessarily needed)"
    )


def test_zero_hidden_kills_the_recurrent_weights():
    """C2: resetting the hidden every step leaves W_hh with exactly zero gradient."""
    model, emb = build(k_max=2)
    _, out = run(model, emb, seed=5, k=2, zero_hidden=True)
    gather_final_logits(out.logits, torch.full((B,), 2)).sum().backward()
    w_hh = dict(model.named_parameters())["gru_cell.weight_hh"]
    assert w_hh.grad is not None and w_hh.grad.abs().sum() == 0, (
        "with the hidden reset, weight_hh multiplies zero and must stay untrained"
    )


def test_single_step_recurrence_is_dead_like_level_1():
    """k_max=1 recovers level 1: h0=0, so W_hh is unused."""
    model, emb = build(k_max=1)
    _, out = run(model, emb, seed=6, k=1)
    gather_final_logits(out.logits, torch.ones(B, dtype=torch.long)).sum().backward()
    w_hh = dict(model.named_parameters())["gru_cell.weight_hh"]
    assert w_hh.grad.abs().sum() == 0


# ---- parameter wiring: E frozen, everything else trained --------------------

def test_frozen_table_gets_no_gradient_the_rest_do():
    model, emb = build(k_max=3, rule_schedule="step0_only", phi="F1")
    _, out = run(model, emb, seed=7)
    gather_final_logits(out.logits, torch.full((B,), 3)).sum().backward()

    assert model.item_emb.grad is None, "the frozen table E must never get gradient"
    trained = ["rule_emb.weight", "continue_emb", "gru_cell.weight_ih",
               "to_query.weight", "head.0.weight", "head.2.weight"]
    grads = dict(model.named_parameters())
    for name in trained:
        g = grads[name].grad
        assert g is not None and g.abs().sum() > 0, f"{name} should receive gradient"


def test_step0_only_differs_from_every_step_after_step0():
    """The continue cue actually changes the computation from t>=1."""
    emb = torch.randn(N, D, generator=make_rng(0))
    cfg_a = ControllerKConfig(n=N, l=L, d=D, d_rule=D, h=64, k_max=3, rule_schedule="every_step")
    cfg_b = ControllerKConfig(n=N, l=L, d=D, d_rule=D, h=64, k_max=3, rule_schedule="step0_only")
    ma, mb = MultiStepController(cfg_a, emb), MultiStepController(cfg_b, emb)
    mb.load_state_dict(ma.state_dict())  # identical weights; only the schedule differs

    gen = make_rng(8)
    batch = make_batch_k(N, L, B, gen, k_choices=(1, 2, 3))
    keys, values = make_memory(batch.sequences, emb)
    with torch.no_grad():
        oa = ma(batch.items, batch.rules, keys, values)
        ob = mb(batch.items, batch.rules, keys, values)
    assert torch.equal(oa.hidden[:, 0], ob.hidden[:, 0]), "step 0 is identical (rule both places)"
    assert not torch.equal(oa.hidden[:, 1], ob.hidden[:, 1]), "step 1 must diverge via the cue"
