"""Multi-step GRU controller with iterative relational retrieval (level 2A).

This is the level-2 controller. Unlike level 1's single GRU step, it runs a loop:
given (start item, rule, k), at each step it queries the SAME hand-crafted memory
through the SAME `attend`, retrieves the current node's neighbours, reads out a
next-node vector, and feeds it back as the next step's query. k is NOT fed to the
controller -- the external loop just runs `cfg.k_max` steps and the loss gathers
each trial's own step k-1. See scratch/level2_arch.md / PLAN.md §第二级.

    e_0 = E[z_0]                              # start item embedding
    for t in 0 .. k_max-1:
        ctrl = rule_vec (every_step)  |  rule_vec at t=0 else continue_emb (step0_only)
        h_t      = GRUCell([e_t; ctrl], h_{t-1})     # h_{-1} = 0
        q_t      = W_q h_t
        r_t, a_t = attend(q_t, keys, values)
        v_t      = MLP([h_t; r_t]) in R^d            # tied readout; MLP picks the half
        logits_t = v_t @ E.T                          # decodes z_{t+1}
        e_{t+1}  = Phi(v_t, logits_t)

Red line (tested): h_0 and q_0 are computed from (item, rule) alone, before any
attend, so they cannot depend on the sequence. The sequence reaches the controller
only through attend(), and only propagates across steps through the feedback Phi.

Feedback map Phi, the level's first-class axis (cfg.phi):
    F0 (free)   : e_{t+1} = v_t
    F1 (soft)   : e_{t+1} = softmax(logits_t / tau) @ E
    F2 (hard)   : e_{t+1} = E[argmax logits_t], straight-through for the gradient

rule_schedule:
    every_step : rule embedding is concatenated at every step (clean hop composition;
                 recurrence stays idle -- C2 should survive)
    step0_only : rule only at t=0, a learned continue cue afterwards, so the rule
                 must be carried in the hidden state (C2 should break on rule retention)

Readout is always tied (F0 needs v_t in R^d). Run `python -m src.model_k` for a
shape-check demo.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from src.memory import attend

RULE_SCHEDULES = ("every_step", "step0_only")
PHIS = ("F0", "F1", "F2")


@dataclass(frozen=True)
class ControllerKConfig:
    n: int = 20            # number of item tokens
    l: int = 10            # sequence length (used by callers, not by the model)
    d: int = 32            # item embedding dim
    d_rule: int = 32       # rule / cue embedding dim
    h: int = 64            # GRU hidden size
    head_hidden: int = 128
    k_max: int = 3         # number of unrolled steps
    rule_schedule: str = "every_step"  # see module docstring
    phi: str = "F0"        # feedback map: "F0" | "F1" | "F2"
    tau: float = 1.0       # temperature for F1 / F2

    def __post_init__(self):
        assert self.rule_schedule in RULE_SCHEDULES, (
            f"rule_schedule must be one of {RULE_SCHEDULES}, got {self.rule_schedule!r}"
        )
        assert self.phi in PHIS, f"phi must be one of {PHIS}, got {self.phi!r}"
        assert self.k_max >= 1, f"k_max must be >= 1, got {self.k_max}"


@dataclass(frozen=True)
class ModelOutputK:
    """Per-step tensors, T = k_max. The loss gathers logits at each trial's k-1."""

    logits:   torch.Tensor  # [B, T, N] per-step decode; logits[:, t] targets z_{t+1}
    attn:     torch.Tensor  # [B, T, L] diagnostic A_t: peak should land on pos(z_t)
    hidden:   torch.Tensor  # [B, T, h] diagnostic: trajectory / recurrence
    query:    torch.Tensor  # [B, T, d] diagnostic: cos(query, E[z_t])
    node_emb: torch.Tensor  # [B, T, d] the e_t fed in at each step; off-manifold check


def gather_final_logits(logits: torch.Tensor, ks: torch.Tensor) -> torch.Tensor:
    """Pick each trial's final-step logits: logits[b, ks[b]-1] -> [B, N].

    This is how a single batch can mix different k without bucketing: the loop
    always runs k_max steps, and only the row's own answer step feeds the loss.
    """
    B, T, Nn = logits.shape
    assert ks.shape == (B,), f"ks must be [B]={(B,)}, got {tuple(ks.shape)}"
    assert int(ks.min()) >= 1 and int(ks.max()) <= T, (
        f"every k must be in [1, k_max={T}], got min={int(ks.min())} max={int(ks.max())}"
    )
    idx = (ks - 1).view(B, 1, 1).expand(B, 1, Nn)  # [B, 1, N]
    return logits.gather(1, idx).squeeze(1)         # [B, N]


class MultiStepController(nn.Module):
    def __init__(self, cfg: ControllerKConfig, item_emb: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        d, d_rule, h, n = cfg.d, cfg.d_rule, cfg.h, cfg.n
        assert item_emb.shape == (n, d), (
            f"item_emb must be [n, d]={(n, d)}, got {tuple(item_emb.shape)}"
        )

        # Frozen shared table E: a buffer, so the optimizer never sees it but it
        # rides along with .to(device) and state_dict. Same discipline as level 1.
        self.register_buffer("item_emb", item_emb)
        self.rule_emb = nn.Embedding(2, d_rule)
        # Learned "keep going" cue used by step0_only at t >= 1, so the rule slot
        # stays the same width (d_rule) and both schedules share one loop.
        self.continue_emb = nn.Parameter(torch.randn(d_rule))

        self.gru_cell = nn.GRUCell(d + d_rule, h)
        self.to_query = nn.Linear(h, d)
        self.head = nn.Sequential(
            nn.Linear(h + 2 * d, cfg.head_hidden),
            nn.ReLU(),
            nn.Linear(cfg.head_hidden, d),  # tied readout -> R^d
        )

    def _phi(self, v: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Feedback map e_{t+1} from the readout vector v_t and its logits."""
        phi = self.cfg.phi
        if phi == "F0":
            return v
        probs = torch.softmax(logits / self.cfg.tau, dim=-1)
        e_soft = probs @ self.item_emb                       # [B, d]
        if phi == "F1":
            return e_soft
        # F2: hard argmax, straight-through (forward is the snapped embedding, the
        # gradient flows as if it were the soft projection).
        e_hard = self.item_emb[logits.argmax(dim=-1)]        # [B, d]
        return e_soft + (e_hard - e_soft).detach()

    def forward(
        self,
        items: torch.Tensor,
        rules: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        zero_hidden: bool = False,
        cut_feedback: bool = False,
        teacher_next: torch.Tensor | None = None,
    ) -> ModelOutputK:
        """Run the k_max-step loop.

        Args:
            items: [B] start item tokens (z_0). NOT the sequence -- the controller
                never receives the sequence, only this query.
            rules: [B] RULE_SUCC / RULE_PRED.
            keys, values: the memory, [B, L, d] and [B, L, 2d].
            zero_hidden: control C2. Reset the hidden to 0 before every step, so the
                recurrence carries nothing across steps. Isolates whether recurrence
                is load-bearing.
            cut_feedback: control C3. Feed E[z_0] back at every step instead of the
                retrieved node, so the loop cannot walk. k=1 is unaffected; k>=2 breaks.
            teacher_next: [B, k_max] true next-node tokens (z_1..z_{k_max}) to feed in
                place of the model's own feedback. Diagnostic control: teacher-forced
                training + free-rollout eval isolates credit assignment from the
                feedback interface. -1 padding is clamped (unused for finished trials).
        """
        if teacher_next is not None:
            want = (items.shape[0], self.cfg.k_max)
            assert teacher_next.shape == want, (
                f"teacher_next must be [B, k_max]={want}, got {tuple(teacher_next.shape)}"
            )
        cfg = self.cfg
        E = self.item_emb
        B = items.shape[0]

        rule_vec = self.rule_emb(rules)          # [B, d_rule]
        e0 = E[items]                            # [B, d] = E[z_0]
        e_t = e0
        h_prev = torch.zeros(B, cfg.h, device=items.device, dtype=E.dtype)  # h_{-1}

        logits_t, attn_t, hidden_t, query_t, node_t = [], [], [], [], []
        for t in range(cfg.k_max):
            if cfg.rule_schedule == "every_step" or t == 0:
                ctrl = rule_vec
            else:  # step0_only, t >= 1
                ctrl = self.continue_emb.expand(B, -1)

            x = torch.cat([e_t, ctrl], dim=-1)                # [B, d + d_rule]
            h_in = torch.zeros_like(h_prev) if zero_hidden else h_prev
            h = self.gru_cell(x, h_in)                        # [B, h]
            q = self.to_query(h)                              # [B, d]
            r, a = attend(q, keys, values)                    # [B, 2d], [B, L]
            v = self.head(torch.cat([h, r], dim=-1))          # [B, d]
            logits = v @ E.T                                  # [B, N]

            node_t.append(e_t)
            logits_t.append(logits)
            attn_t.append(a)
            hidden_t.append(h)
            query_t.append(q)

            if cut_feedback:
                e_t = e0                                          # C3
            elif teacher_next is not None:
                e_t = E[teacher_next[:, t].clamp(min=0)]          # teacher forcing
            else:
                e_t = self._phi(v, logits)                        # e_{t+1}
            h_prev = h

        stk = lambda xs: torch.stack(xs, dim=1)
        return ModelOutputK(
            logits=stk(logits_t), attn=stk(attn_t), hidden=stk(hidden_t),
            query=stk(query_t), node_emb=stk(node_t),
        )


if __name__ == "__main__":
    from src.memory import make_memory
    from src.task_k import make_batch_k
    from src.task import make_rng

    cfg = ControllerKConfig(k_max=3, rule_schedule="every_step", phi="F1")
    gen = make_rng(0)
    item_emb = torch.randn(cfg.n, cfg.d, generator=gen)
    model = MultiStepController(cfg, item_emb)

    batch = make_batch_k(cfg.n, cfg.l, 4, gen, k_choices=(1, 2, 3))
    keys, values = make_memory(batch.sequences, item_emb)
    out = model(batch.items, batch.rules, keys, values)
    final = gather_final_logits(out.logits, batch.ks)

    print(f"logits {tuple(out.logits.shape)}   attn {tuple(out.attn.shape)}   "
          f"hidden {tuple(out.hidden.shape)}   node_emb {tuple(out.node_emb.shape)}")
    print(f"gathered final logits {tuple(final.shape)}   ks {batch.ks.tolist()}")
