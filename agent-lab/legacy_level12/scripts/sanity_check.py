"""Untrained sanity check -- step 3 of PLAN.md, the "approach B" readout.

This is the linchpin of level 1. Nothing is trained. It answers exactly one
question: does the pipeline

    sequence -> memory -> content matching -> retrieve -> select half by rule

recover the ground-truth answer, on pure maths, with a random frozen embedding
table? If it does, every remaining failure belongs to the controller or to the
training loop, and step 4 can be debugged with three suspects instead of six.

The controller is skipped on purpose. The attention query is simply the queried
item's embedding,

    q = E[item]

which is what a perfect controller would emit. The readout is tied to the same
table (`selected @ E.T`) rather than the free MLP of approach A. So this script
measures the memory and the attention, and nothing else.

Acceptance line: with d=32 the readout accuracy must be exactly 100%, and the
attention peak must land on the queried item in 100% of trials. Anything less is
a bug, not a tolerance. The attention peak *value*, however, is around 0.97 --
do not read that as a failure.

    .venv/bin/python -m scripts.sanity_check
"""

import torch

from src.memory import attend, make_memory, split_value
from src.task import RULE_NAMES, RULE_PRED, RULE_SUCC, make_batch, make_rng

N = 10    # number of distinct item tokens
L = 5     # sequence length
D = 32    # embedding dim
B = 2000  # trials
SEED = 0

# The capacity check sweeps d. The point is to show the pipeline is *able* to
# fail: a check that passed for every d would say nothing about d=32.
D_SWEEP = (8, 16, 32, 64)


def run(n: int, length: int, d: int, batch_size: int, seed: int):
    """Run the untrained pipeline once. Returns (batch, attn, predictions)."""
    gen = make_rng(seed)

    # Random and frozen. Memory and query share this one table, or content
    # matching is meaningless (see the 2026-07-10 decision log).
    embeddings = torch.randn(n, d, generator=gen)
    batch = make_batch(n, length, batch_size, gen)

    keys, values = make_memory(batch.sequences, embeddings)

    # No controller. This is the query a perfect controller would emit.
    query = embeddings[batch.items]                 # [B, d]
    retrieved, attn = attend(query, keys, values)   # [B, 2d], [B, L]

    # Localisation happened above (content matching). Selection happens here.
    pred_half, succ_half = split_value(retrieved)
    is_succ = (batch.rules == RULE_SUCC).unsqueeze(-1)
    selected = torch.where(is_succ, succ_half, pred_half)   # [B, d]

    # Tied readout: which item embedding is the retrieved half closest to?
    predictions = (selected @ embeddings.T).argmax(dim=-1)  # [B]
    return batch, attn, predictions


def main() -> int:
    batch, attn, predictions = run(N, L, D, B, SEED)

    correct = predictions == batch.answers
    accuracy = correct.float().mean().item()
    peak_pos = attn.argmax(dim=-1)
    peak_on_item = (peak_pos == batch.item_pos).float().mean().item()
    peaks = attn.max(dim=-1).values

    print(f"N={N}  L={L}  d={D}  trials={B}  seed={SEED}   (nothing is trained)")
    print(f"chance level = 1/N = {1 / N:.1%}\n")

    print(f"readout accuracy          {accuracy:9.4%}   (must be exactly 100%)")
    for rule in (RULE_SUCC, RULE_PRED):
        mask = batch.rules == rule
        # Split by rule. If the two value halves were swapped, one of these is
        # 100% and the other 0%, while the total sits at a plausible-looking 50%.
        print(f"  rule={RULE_NAMES[rule]:<5s}              "
              f"{correct[mask].float().mean():9.4%}   (n={int(mask.sum())})")

    print(f"\nattention peak on the item {peak_on_item:9.4%}   (must be 100%)")
    print(f"attention peak value       mean {peaks.mean():.3f}  std {peaks.std():.3f}"
          f"  min {peaks.min():.3f}")
    print("  ^ not 1.0, and that is correct: softmax at temperature 1/sqrt(d)")

    print("\nthree trials, attention over the L slots:")
    for i in range(3):
        rule = RULE_NAMES[batch.rules[i].item()]
        row = "  ".join(f"{a:.2f}" for a in attn[i].tolist())
        gold, got = batch.answers[i].item(), predictions[i].item()
        verdict = "ok" if gold == got else "WRONG"
        print(f"  seq {batch.sequences[i].tolist()}   "
              f"query ({batch.items[i].item()}, {rule}) -> gold {gold}, got {got}  [{verdict}]")
        print(f"    attn  {row}    peak at slot {peak_pos[i].item()}, "
              f"item_pos {batch.item_pos[i].item()}")

    print("\ncapacity check -- the pipeline must be able to fail:")
    for d in D_SWEEP:
        swept_batch, swept_attn, swept_pred = run(N, L, d, B, SEED)
        acc = (swept_pred == swept_batch.answers).float().mean().item()
        hit = (swept_attn.argmax(dim=-1) == swept_batch.item_pos).float().mean().item()
        print(f"  d={d:3d}   readout {acc:9.4%}   peak-on-item {hit:9.4%}"
              f"   mean peak {swept_attn.max(dim=-1).values.mean():.3f}")

    passed = accuracy == 1.0 and peak_on_item == 1.0
    print()
    print("PASS -- the pipeline is mathematically sound; step 4 may proceed." if passed else
          "FAIL -- do NOT add a controller. The bug is in data, memory, or attention.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
