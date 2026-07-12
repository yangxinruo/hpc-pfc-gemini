"""GRU controller + cross-attention + readout (step 4 of PLAN.md).

The controller never sees the sequence. It receives only the query (item, rule),
runs one GRU step, projects the hidden state to an attention query, and reads the
memory through `attend` (the same function the untrained sanity check used, so
step 3's 100% is this model's ceiling). The retrieved value is concatenated with
the hidden state and read out to N-way logits.

Red line: `hidden` is computed *before* attend, so it depends only on (item, rule),
never on the sequence. That is the whole premise of level 1, and it is testable.

Readout, chosen by cfg.readout:
    "tied" (A', default): v = MLP([hidden; r]) in R^d, then logits = v @ E.T.
        Same form as the sanity-check readout, so the step-3 control still holds.
    "free" (A): logits = MLP([hidden; r]) in R^N directly.

Single step with h0 = 0, so the GRUCell is mathematically a feedforward layer
here -- level 1 cannot argue "GRU is needed". The cell is kept only so the
interface survives when level 2 adds multi-step reasoning. See PLAN.md.

Run `python -m src.model` for a shape-check demo.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from src.memory import attend


@dataclass(frozen=True)
class ControllerConfig:
    n: int = 10           # number of item tokens
    l: int = 5            # sequence length (used by callers, not by the model)
    d: int = 32           # item embedding dim
    d_rule: int = 32      # rule embedding dim
    h: int = 64           # GRU hidden size
    readout: str = "tied"  # "tied" = plan A', "free" = plan A
    head_hidden: int = 128


@dataclass(frozen=True)
class ModelOutput:
    logits: torch.Tensor   # [B, N] feeds the loss
    attn:   torch.Tensor   # [B, L] diagnostic: peak should land on item_pos
    hidden: torch.Tensor   # [B, h] diagnostic: additive decomposition by (item, rule)
    query:  torch.Tensor   # [B, d] diagnostic: cos(query, E[item])


class Controller(nn.Module):
    def __init__(self, cfg: ControllerConfig, item_emb: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        d, d_rule, h, n = cfg.d, cfg.d_rule, cfg.h, cfg.n
        assert item_emb.shape == (n, d), f"item_emb must be [n, d]={(n, d)}, got {tuple(item_emb.shape)}"

        # The frozen shared table E. A buffer, not a Parameter: it moves with
        # .to(device) and lands in state_dict, but the optimizer never sees it.
        self.register_buffer("item_emb", item_emb)
        # The rule table is learnable, unlike E.
        self.rule_emb = nn.Embedding(2, d_rule)

        self.gru_cell = nn.GRUCell(d + d_rule, h)
        self.to_query = nn.Linear(h, d)
        self.head = nn.Sequential(
            nn.Linear(h + 2 * d, cfg.head_hidden),
            nn.ReLU(),
            nn.Linear(cfg.head_hidden, d if cfg.readout == "tied" else n),
        )

    def forward(self, item, rules, keys, values, ablate=None) -> ModelOutput:
        # item_emb is a tensor -> index it; rule_emb is an nn.Embedding -> call it.
        x = torch.cat([self.item_emb[item], self.rule_emb(rules)], dim=-1)  # [B, d + d_rule]
        hidden = self.gru_cell(x)                    # h0 defaults to zeros on x's device
        query = self.to_query(hidden)                # [B, d]
        retrieved, attn = attend(query, keys, values)  # [B, 2d], [B, L]
        if ablate is not None:
            # Zero one half of the retrieved value. Layout is [pred; succ], pred
            # first, matching memory.split_value. Clone so the in-place zeroing
            # does not mutate attend's output.
            d = self.cfg.d
            retrieved = retrieved.clone()
            if ablate == "pred":
                retrieved[..., :d] = 0
            elif ablate == "succ":
                retrieved[..., d:] = 0
            else:
                raise ValueError(f"ablate must be 'pred', 'succ', or None, got {ablate!r}")
        feat = torch.cat([hidden, retrieved], dim=-1)   # [B, h + 2d]
        if self.cfg.readout == "tied":               # plan A'
            logits = self.head(feat) @ self.item_emb.T  # [B, d] @ [d, N] -> [B, N]
        else:                                        # plan A
            logits = self.head(feat)                 # [B, N]
        return ModelOutput(logits=logits, attn=attn, hidden=hidden, query=query)


if __name__ == "__main__":
    from src.memory import make_memory
    from src.task import make_batch, make_rng

    cfg = ControllerConfig()
    gen = make_rng(0)
    item_emb = torch.randn(cfg.n, cfg.d, generator=gen)
    model = Controller(cfg, item_emb)

    batch = make_batch(cfg.n, cfg.l, 4, gen)
    keys, values = make_memory(batch.sequences, item_emb)
    out = model(batch.items, batch.rules, keys, values)

    print(f"logits {tuple(out.logits.shape)}   attn {tuple(out.attn.shape)}   "
          f"hidden {tuple(out.hidden.shape)}   query {tuple(out.query.shape)}")
