"""Tests for src/model.py.

The load-bearing test here is not a shape check -- it is the red line: the
controller must not be able to see the sequence. Everything else guards the
mechanics that make the level-1 claim measurable.
"""

import pytest
import torch

from src.memory import make_memory
from src.model import Controller, ControllerConfig, ModelOutput
from src.task import make_batch, make_rng

N = 10
L = 5
D = 32
B = 16


@pytest.fixture
def item_emb() -> torch.Tensor:
    return torch.randn(N, D, generator=make_rng(0))


def build(readout: str = "tied") -> tuple[Controller, torch.Tensor]:
    emb = torch.randn(N, D, generator=make_rng(0))
    cfg = ControllerConfig(n=N, l=L, d=D, readout=readout)
    return Controller(cfg, emb), emb


def run(model: Controller, emb: torch.Tensor, seed: int, batch_size: int = B):
    batch = make_batch(N, L, batch_size, make_rng(seed))
    keys, values = make_memory(batch.sequences, emb)
    return batch, model(batch.items, batch.rules, keys, values)


# --------------------------------------------------------------------------
# The red line: the sequence must not reach the controller.
# --------------------------------------------------------------------------

def test_hidden_depends_only_on_item_and_rule():
    """Two totally different sequences, same (item, rule) -> identical hidden.

    hidden is computed before attend, so the sequence cannot enter it. If a
    refactor ever routed the sequence into the controller, this goes red. This
    is the level-1 premise expressed as an assertion.
    """
    model, emb = build()
    model.eval()

    seq_a = torch.tensor([[3, 7, 1, 9, 4]])
    seq_b = torch.tensor([[0, 2, 5, 8, 6]])  # disjoint from seq_a
    items = torch.tensor([7])                # 7 is only in seq_a; value is irrelevant here
    # Put 7 at the same position in both so the query is identical.
    seq_b = torch.tensor([[0, 7, 5, 8, 6]])
    rules = torch.tensor([0])

    with torch.no_grad():
        ka, va = make_memory(seq_a, emb)
        kb, vb = make_memory(seq_b, emb)
        out_a = model(items, rules, ka, va)
        out_b = model(items, rules, kb, vb)

    assert torch.equal(out_a.hidden, out_b.hidden), "hidden must not depend on the sequence"
    assert torch.equal(out_a.query, out_b.query), "query must not depend on the sequence"
    # The retrieved value *should* differ -- that is the memory doing its job.
    assert not torch.equal(out_a.logits, out_b.logits), "logits should differ via the memory"


def test_forward_signature_has_no_sequence_argument():
    """A structural echo of the red line: forward cannot receive `sequences`.

    `ablate` is a diagnostic-only knob (which value half to zero); it still does
    not let the sequence in.
    """
    import inspect

    params = list(inspect.signature(Controller.forward).parameters)
    assert params == ["self", "item", "rules", "keys", "values", "ablate"]


def test_ablate_zeroing_a_half_changes_the_output():
    """Both halves, when zeroed, must actually change the logits.

    Catches an empty-slice typo (retrieved[..., d:0]) that silently makes the
    succ ablation a no-op.
    """
    model, emb = build()
    batch = make_batch(N, L, B, make_rng(1))
    keys, values = make_memory(batch.sequences, emb)
    with torch.no_grad():
        base = model(batch.items, batch.rules, keys, values).logits
        zero_pred = model(batch.items, batch.rules, keys, values, ablate="pred").logits
        zero_succ = model(batch.items, batch.rules, keys, values, ablate="succ").logits
    assert not torch.equal(base, zero_pred), "ablate='pred' must change the output"
    assert not torch.equal(base, zero_succ), "ablate='succ' must change the output"
    assert not torch.equal(zero_pred, zero_succ), "the two halves are not the same"


def test_ablate_does_not_touch_hidden_or_query():
    """Ablation happens after attend, so it must leave hidden and query untouched."""
    model, emb = build()
    batch = make_batch(N, L, B, make_rng(1))
    keys, values = make_memory(batch.sequences, emb)
    with torch.no_grad():
        base = model(batch.items, batch.rules, keys, values)
        ablated = model(batch.items, batch.rules, keys, values, ablate="succ")
    assert torch.equal(base.hidden, ablated.hidden)
    assert torch.equal(base.query, ablated.query)


def test_ablate_rejects_an_unknown_value():
    model, emb = build()
    batch = make_batch(N, L, B, make_rng(1))
    keys, values = make_memory(batch.sequences, emb)
    with pytest.raises(ValueError):
        model(batch.items, batch.rules, keys, values, ablate="both")


# --------------------------------------------------------------------------
# Shapes and output plumbing.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("readout", ["tied", "free"])
def test_output_shapes(readout):
    model, emb = build(readout)
    _, out = run(model, emb, seed=1)
    assert isinstance(out, ModelOutput)
    assert out.logits.shape == (B, N)
    assert out.attn.shape == (B, L)
    assert out.hidden.shape == (B, model.cfg.h)
    assert out.query.shape == (B, D)


def test_attn_is_a_distribution():
    model, emb = build()
    _, out = run(model, emb, seed=2)
    assert torch.allclose(out.attn.sum(dim=-1), torch.ones(B), atol=1e-6)
    assert bool((out.attn >= 0).all())


# --------------------------------------------------------------------------
# Ownership of the embedding table: frozen, shared, invisible to the optimizer.
# --------------------------------------------------------------------------

def test_item_emb_is_a_buffer_not_a_parameter():
    model, _ = build()
    param_names = {name for name, _ in model.named_parameters()}
    buffer_names = {name for name, _ in model.named_buffers()}
    assert "item_emb" in buffer_names
    assert "item_emb" not in param_names, "E must be frozen -- the optimizer must not see it"


def test_gradients_reach_the_controller_but_not_the_frozen_table():
    model, emb = build()
    _, out = run(model, emb, seed=3)
    out.logits.sum().backward()

    assert model.item_emb.grad is None, "no gradient may flow into the frozen table"
    # Everything on the feedforward path is trained. gru_cell.weight_hh is the one
    # exception and has its own test below.
    trained = ["rule_emb", "gru_cell.weight_ih", "gru_cell.bias_ih",
               "gru_cell.bias_hh", "to_query", "head"]
    for name in trained:
        got = [p.grad for n, p in model.named_parameters() if n.startswith(name)]
        assert got, f"no parameter named {name}"
        assert all(g is not None and g.abs().sum() > 0 for g in got), f"{name} got no gradient"


def test_recurrent_weights_are_dead_at_a_single_step():
    """The recurrent matrix W_hh receives exactly zero gradient, by construction.

    With one step and h0 = 0, W_hh always multiplies a zero hidden state, so the
    GRUCell is mathematically a feedforward layer here. This test pins the PLAN
    claim ("level 1 cannot argue GRU is needed") as a fact: if a future change
    made the recurrence live -- multi-step, or a nonzero h0 -- this goes red and
    tells you the regime changed.
    """
    model, emb = build()
    _, out = run(model, emb, seed=3)
    out.logits.sum().backward()

    w_hh = dict(model.named_parameters())["gru_cell.weight_hh"]
    assert w_hh.grad is not None and w_hh.grad.abs().sum() == 0, (
        "single-step h0=0 must leave the recurrent weights untrained"
    )


def test_model_and_memory_share_one_table():
    """The fatal bug is two tables. The model's E and make_memory's E are one object."""
    model, emb = build()
    assert model.item_emb.data_ptr() == emb.data_ptr()


# --------------------------------------------------------------------------
# The tied readout is what preserves the step-3 control. It must actually be
# a projection through E, not a free layer.
# --------------------------------------------------------------------------

def test_tied_readout_is_a_projection_through_E():
    model, emb = build("tied")
    _, out = run(model, emb, seed=4)
    # logits[b, k] must equal <head output_b, E_k>. Reconstruct head output from
    # the public path and confirm the readout really is `v @ E.T`.
    with torch.no_grad():
        batch = make_batch(N, L, B, make_rng(4))
        keys, values = make_memory(batch.sequences, emb)
        x = torch.cat([model.item_emb[batch.items], model.rule_emb(batch.rules)], dim=-1)
        hidden = model.gru_cell(x)
        from src.memory import attend
        retrieved, _ = attend(model.to_query(hidden), keys, values)
        v = model.head(torch.cat([hidden, retrieved], dim=-1))
        assert torch.allclose(out.logits, v @ emb.T, atol=1e-5)


# --------------------------------------------------------------------------
# Construction guards.
# --------------------------------------------------------------------------

def test_rejects_mismatched_table_shape():
    cfg = ControllerConfig(n=N, d=D)
    with pytest.raises(AssertionError):
        Controller(cfg, torch.randn(N, D + 1))
    with pytest.raises(AssertionError):
        Controller(cfg, torch.randn(N + 1, D))


# --------------------------------------------------------------------------
# It can actually learn -- a few hundred steps to well above chance on a tiny
# instance. Not a benchmark, just proof the whole path is differentiable and wired.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("readout", ["tied", "free"])
def test_overfits_a_tiny_instance(readout):
    n, l, d = 6, 3, 16
    emb = torch.randn(n, d, generator=make_rng(0))
    cfg = ControllerConfig(n=n, l=l, d=d, d_rule=d, h=32, readout=readout)
    model = Controller(cfg, emb)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    gen = make_rng(0)

    for _ in range(400):
        batch = make_batch(n, l, 64, gen)
        keys, values = make_memory(batch.sequences, emb)
        out = model(batch.items, batch.rules, keys, values)
        loss = torch.nn.functional.cross_entropy(out.logits, batch.answers)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        batch = make_batch(n, l, 1000, make_rng(999))
        keys, values = make_memory(batch.sequences, emb)
        out = model(batch.items, batch.rules, keys, values)
        acc = (out.logits.argmax(dim=-1) == batch.answers).float().mean().item()
    assert acc > 0.9, f"{readout} readout only reached {acc:.1%}"
