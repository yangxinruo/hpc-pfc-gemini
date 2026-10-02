"""Hand-crafted ground-truth relational memory (step 2 of PLAN.md).

One memory slot per sequence position i:

    keys[i]   = E[s_i]                       # the content-matching address
    values[i] = [E[s_{i-1}] ; E[s_{i+1}]]    # pred half first, succ half second

Localisation (content matching against `keys`) is separated from selection
(picking a half of `values` by rule). That split is the whole point: it mirrors
the hypothesis that HPC holds the relational structure while PFC holds the rule.

**This module owns the [pred; succ] layout.** Nothing outside it should slice a
value by hand -- go through `split_value`. The layout is deliberately the
reverse of the rule codes in task.py (RULE_SUCC=0, RULE_PRED=1), so writing
`values[..., rule * d:]` is a silent bug waiting to happen.

Boundary policy A (see the decision log in PLAN.md): the head has no predecessor
and the tail has no successor, so those halves are filled with zeros. Under
policy A they are never selected as an answer. A zero half can only shrink the
norm of the retrieved vector, never inject a wrong direction -- and if attention
ever peaks on the wrong end, the retrieved half is ~0 and the argmax degenerates,
which is a loud failure signal rather than a plausible wrong answer.

The embedding table is a parameter of the *model*, not of the data. It is passed
in, never constructed here: the same table must encode both the memory and the
query, or content matching does not hold. Gradients flow through `keys` and
`values` back into it (no detach); freezing it is the caller's decision.

Shapes: sequences [..., L] long, embeddings [N, d]
     -> keys [..., L, d], values [..., L, 2d]

`make_memory` writes the memory, `attend` reads it. Both live here so that the
retrieval maths has exactly one implementation: the untrained sanity check and
the trained controller must exercise the same code, or the check proves nothing
about the thing that gets trained.

Run `python -m src.memory` to print one memory and read the relational structure
straight off it by eye.
"""

import math

import torch


def split_value(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split values [..., 2d] into their (pred, succ) halves, in that order."""
    d = values.shape[-1] // 2
    return values[..., :d], values[..., d:]


def make_memory(
    sequences: torch.Tensor, embeddings: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the ground-truth relational memory for a sequence or a batch of them.

    Args:
        sequences: [..., L] long. Items must be pairwise distinct within a
            sequence, otherwise two slots share a key and content matching is
            ambiguous. `task.py` guarantees this.
        embeddings: [N, d]. The shared table; see the module docstring.

    Returns:
        (keys [..., L, d], values [..., L, 2d]).
    """
    assert embeddings.ndim == 2, f"embeddings must be [N, d], got {tuple(embeddings.shape)}"

    x = embeddings[sequences]  # [..., L, d] the sequence's embeddings
    keys = x  # at level 1 the key *is* the item embedding; that may not stay true

    # zeros_like inherits dtype, device and the leading batch dims from x.
    zeros = torch.zeros_like(x[..., :1, :])              # [..., 1, d]
    x_pred = torch.cat([zeros, x[..., :-1, :]], dim=-2)  # x_pred[i] = x[i - 1]
    x_succ = torch.cat([x[..., 1:, :], zeros], dim=-2)   # x_succ[i] = x[i + 1]
    values = torch.cat([x_pred, x_succ], dim=-1)         # [..., L, 2d]
    return keys, values


def attend(
    query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the memory with scaled dot-product attention. Soft, hence differentiable.

    Soft attention rather than a hard table lookup so that the mechanism is
    identical at every level of PLAN.md: only the source of the memory changes.

    Args:
        query: [..., d]. What to look for. The controller produces this; the
            untrained sanity check just uses the queried item's embedding.
        keys: [..., L, d]
        values: [..., L, 2d]

    Returns:
        (retrieved [..., 2d], attn [..., L]).

    `attn` is the diagnostic the whole level hangs on: it should peak on the slot
    holding the queried item. Note that "close to one-hot" is not "one-hot" --
    with a random table, d=32 and L=5 the peak sits near 0.97 and the worst trial
    near 0.81. That is what the 1/sqrt(d) temperature buys, not a defect.
    """
    d = query.shape[-1]
    assert keys.shape[-1] == d, f"query dim {d} != key dim {keys.shape[-1]}"

    scores = torch.einsum("...d,...ld->...l", query, keys) / math.sqrt(d)
    attn = torch.softmax(scores, dim=-1)                      # [..., L]
    retrieved = torch.einsum("...l,...lv->...v", attn, values)  # [..., 2d]
    return retrieved, attn


if __name__ == "__main__":
    # Demo, not a test. Reads the relational structure back out of the memory so
    # it can be checked by eye, as PLAN.md step 2 requires.
    from src.task import make_batch, make_rng

    N, L, d, B = 10, 5, 32, 4

    gen = make_rng(0)
    embeddings = torch.randn(N, d, generator=gen)
    batch = make_batch(N, L, B, gen)

    keys, values = make_memory(batch.sequences, embeddings)
    print(f"keys   {tuple(keys.shape)}")
    print(f"values {tuple(values.shape)}")

    def decode(vec: torch.Tensor) -> str:
        """Which token's embedding is this? '.' for a zero (boundary) half."""
        if bool((vec == 0).all()):
            return "."
        hit = (embeddings == vec).all(dim=-1).nonzero().flatten()
        return str(hit.item()) if hit.numel() == 1 else "?"

    pred, succ = split_value(values)
    for b in range(2):
        print(f"\nsequence {batch.sequences[b].tolist()}")
        for i in range(L):
            print(f"  slot {i}   key={decode(keys[b, i])}"
                  f"   pred={decode(pred[b, i])}   succ={decode(succ[b, i])}")
