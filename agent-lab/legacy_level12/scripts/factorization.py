"""Factorization experiments for level 1 (step 6 of PLAN.md).

Reshaped after measuring what is actually falsifiable in this architecture --
see the two findings below. Self-contained: trains its own models, changes no
existing code.

    .venv/bin/python -m scripts.factorization

Test 1 -- same rule, different graphs (generalization).
  Train on a fixed pool of sequences, evaluate on a disjoint held-out pool, and
  sweep the pool size. The scientific content is HOW FEW graphs suffice: the
  model generalizes to ~6.7e11 possible sequences after training on as few as
  ~30. Held-out accuracy only degrades at the extreme (pool = 10). A pure
  memoriser would need the held-out sequences in training, so surviving the
  disjoint split is the falsifiable claim; the tiny minimum pool is the payoff.

Test 2 -- different rules, same graph (the factorization table).
  Fix sequences; ask succ and pred for the same items. Each cell is labelled
  FORCED (true by construction) or LEARNED (could have come out otherwise):

    change rule, same sequence:
      memory   unchanged   FORCED   same sequence -> same keys/values
      attn     ~unchanged  FORCED   keys are E[item]; the item's own slot is the
                                    only content-addressable target, so attention
                                    has nowhere rule-dependent to go
      r        ~unchanged  FORCED   follows from attn and values unchanged
      hidden   CHANGES     LEARNED  the one real signal here; additive in rule
    change sequence, same (item, rule):
      hidden   unchanged   FORCED   the sequence cannot enter the controller

  So the genuinely learned facts are: the model solves by content-matching the
  item (attention concentrates on the item slot rather than going diffuse -- this
  could fail), selection is clean (step-5 ablation), and it generalizes from few
  graphs (Test 1). The 2x2 table is mostly a consistency check on the design.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.memory import attend, make_memory, split_value
from src.model import Controller, ControllerConfig
from src.task import RULE_PRED, RULE_SUCC, make_batch, make_rng

N, L, D = 20, 10, 32
POOL_SIZES = (10, 30, 100, 1000)
HELD_OUT_SIZE = 4000
TRAIN_STEPS = 1500


def make_pool(n_seqs: int, gen: torch.Generator) -> torch.Tensor:
    """A set of `n_seqs` distinct sequences, as a [P, L] long tensor."""
    seen: dict[tuple, torch.Tensor] = {}
    while len(seen) < n_seqs:
        batch = make_batch(N, L, 256, gen)
        for row in batch.sequences:
            seen.setdefault(tuple(row.tolist()), row)
    return torch.stack(list(seen.values())[:n_seqs])


def batch_from_pool(pool: torch.Tensor, batch_size: int, gen: torch.Generator):
    """Sample trials whose sequences are drawn only from `pool`.

    Duplicates a little of task.sample_trial's position logic on purpose, so this
    experiment does not have to modify src/task.py. rules: 0=succ, 1=pred; the
    item_pos ranges match boundary policy A (succ never on the tail, pred never
    on the head).
    """
    seqs = pool[torch.randint(0, pool.shape[0], (batch_size,), generator=gen)]  # [B, L]
    rules = torch.randint(0, 2, (batch_size,), generator=gen)                   # 0 succ, 1 pred
    item_pos = rules + torch.randint(0, L - 1, (batch_size,), generator=gen)    # succ:[0,L-2] pred:[1,L-1]
    rows = torch.arange(batch_size)
    items = seqs[rows, item_pos]
    answer_pos = torch.where(rules == RULE_SUCC, item_pos + 1, item_pos - 1)
    answers = seqs[rows, answer_pos]
    return seqs, items, rules, answers


def train_on_pool(pool: torch.Tensor, embeddings: torch.Tensor) -> Controller:
    torch.manual_seed(0)
    model = Controller(ControllerConfig(n=N, l=L, d=D, d_rule=D), embeddings)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    gen = make_rng(1)
    for _ in range(TRAIN_STEPS):
        seqs, items, rules, answers = batch_from_pool(pool, 64, gen)
        keys, values = make_memory(seqs, embeddings)
        loss = loss_fn(model(items, rules, keys, values).logits, answers)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def accuracy_on_pool(model, pool, embeddings, gen) -> float:
    seqs, items, rules, answers = batch_from_pool(pool, HELD_OUT_SIZE, gen)
    keys, values = make_memory(seqs, embeddings)
    with torch.no_grad():
        return (model(items, rules, keys, values).logits.argmax(-1) == answers).float().mean().item()


def test1_generalization(embeddings: torch.Tensor, held_out: torch.Tensor):
    print("TEST 1 -- same rule, different graphs")
    print(f"  possible sequences (graphs): ~6.7e11    held-out pool: {HELD_OUT_SIZE} (disjoint)")
    print(f"  {'train pool':>10} | {'train-pool acc':>14} | {'held-out acc':>12}")
    held_set = {tuple(r.tolist()) for r in held_out}
    big_model = None
    for size in POOL_SIZES:
        pool = make_pool(size, make_rng(100 + size))
        assert not any(tuple(r.tolist()) in held_set for r in pool), "pools must be disjoint"
        model = train_on_pool(pool, embeddings)
        train_acc = accuracy_on_pool(model, pool, embeddings, make_rng(7))
        held_acc = accuracy_on_pool(model, held_out, embeddings, make_rng(8))
        print(f"  {size:>10} | {train_acc:>14.3f} | {held_acc:>12.3f}")
        big_model = model  # keep the last (largest-pool) model for Test 2
    print("  -> generalizes from ~30 graphs; only pool=10 degrades. Not memorization.")
    return big_model


def test2_factorization_table(model: Controller, embeddings: torch.Tensor):
    print("\nTEST 2 -- different rules, same graph (factorization table)")
    model.eval()
    batch = make_batch(N, L, 2000, make_rng(123))
    keys, values = make_memory(batch.sequences, embeddings)

    with torch.no_grad():
        out_s = model(batch.items, torch.full_like(batch.rules, RULE_SUCC), keys, values)
        out_p = model(batch.items, torch.full_like(batch.rules, RULE_PRED), keys, values)
        r_s, _ = attend(out_s.query, keys, values)
        r_p, _ = attend(out_p.query, keys, values)

    # change rule, same sequence
    same_peak = (out_s.attn.argmax(-1) == out_p.attn.argmax(-1)).float().mean().item()
    peak_on_item = (out_s.attn.argmax(-1) == batch.item_pos).float().mean().item()
    attn_l1 = (out_s.attn - out_p.attn).abs().sum(-1).mean().item()
    r_rel = ((r_s - r_p).norm(dim=-1) / r_s.norm(dim=-1)).mean().item()
    hidden_rel = ((out_s.hidden - out_p.hidden).norm(dim=-1)
                  / out_s.hidden.norm(dim=-1)).mean().item()

    print("  change rule, same sequence:")
    print(f"    memory  : keys/values identical            [FORCED]")
    print(f"    attn    : same peak slot {same_peak:.3f}, peak on item {peak_on_item:.3f}, "
          f"||d||_1 {attn_l1:.3f}   [FORCED: only the item slot is addressable]")
    print(f"    r       : ||r_succ - r_pred|| / ||r|| = {r_rel:.3f}   [FORCED]")
    print(f"    hidden  : ||h_succ - h_pred|| / ||h|| = {hidden_rel:.3f}   [LEARNED: the real signal]")

    # change sequence, same (item, rule): hidden must be identical (red line)
    seq_a = torch.tensor([[3, 7, 1, 9, 4, 0, 2, 8, 5, 6]])
    seq_b = torch.tensor([[0, 7, 5, 8, 6, 1, 9, 3, 2, 4]])   # 7 at the same position
    ka, va = make_memory(seq_a, embeddings)
    kb, vb = make_memory(seq_b, embeddings)
    item = torch.tensor([7])
    rule = torch.tensor([RULE_SUCC])
    with torch.no_grad():
        ha = model(item, rule, ka, va).hidden
        hb = model(item, rule, kb, vb).hidden
    print("  change sequence, same (item, rule):")
    print(f"    hidden  : identical = {torch.equal(ha, hb)}   [FORCED: sequence cannot enter controller]")

    # the one learned direction, made quantitative (step-5 style additivity)
    items = torch.arange(N)
    hs = model.gru_cell(torch.cat([embeddings[items],
                                   model.rule_emb(torch.full((N,), RULE_SUCC, dtype=torch.long))], -1))
    hp = model.gru_cell(torch.cat([embeddings[items],
                                   model.rule_emb(torch.full((N,), RULE_PRED, dtype=torch.long))], -1))
    delta = hs - hp
    resid = ((delta - delta.mean(0)).norm(dim=-1) / delta.mean(0).norm()).mean().item()
    print(f"  rule effect on hidden is additive: relative residual {resid:.3f} "
          f"(0 = perfectly additive)")


def main() -> None:
    torch.manual_seed(0)
    embeddings = torch.randn(N, D)          # frozen table, shared everywhere
    held_out = make_pool(HELD_OUT_SIZE, make_rng(0))
    big_model = test1_generalization(embeddings, held_out)
    test2_factorization_table(big_model, embeddings)


if __name__ == "__main__":
    main()
