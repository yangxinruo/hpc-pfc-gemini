"""PFC for M0: a stub that returns given logits (no state, no parameters).

The GRU of spec 3.7 replaces it in a later milestone; step() only needs the call
pfc(state, inp) -> PFCOut.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PFCOut:
    cmd_logits: torch.Tensor                  # (B, N_COMMANDS)
    cue_logits: torch.Tensor                  # (B, V + 3)
    y: torch.Tensor | None = None             # answer logits, (B, n_answers)
    z: torch.Tensor | None = None             # hidden state


class StubPFC:
    """Returns the logits of step inp.t: cmd_logits (T, B, N_COMMANDS), cue_logits (T, B, V + 3)."""

    n_neurons = 0

    def __init__(self, cmd_logits: torch.Tensor, cue_logits: torch.Tensor, y: torch.Tensor | None = None):
        if cmd_logits.shape[:2] != cue_logits.shape[:2]:
            raise ValueError(f"cmd and cue logits need the same (T, B), got {cmd_logits.shape}, {cue_logits.shape}")
        self.cmd_logits = cmd_logits
        self.cue_logits = cue_logits
        self.y = y

    def __call__(self, state, inp) -> PFCOut:
        return PFCOut(self.cmd_logits[inp.t], self.cue_logits[inp.t],
                      None if self.y is None else self.y[inp.t])


class IdlePFC:
    """The same logits every step: command "stay", cue item 0. For phases where real moves drive MEC."""

    n_neurons = 0

    def __init__(self, batch: int, n_vocab: int, dtype=torch.float64):
        from hpcpfc_lab.model.mec import N_COMMANDS, STAY

        self.out = PFCOut(onehot_logits(torch.full((batch,), STAY), N_COMMANDS, dtype=dtype),
                          torch.zeros(batch, n_vocab, dtype=dtype))

    def __call__(self, state, inp) -> PFCOut:
        return self.out


def onehot_logits(index: torch.Tensor, n: int, scale: float = 1.0, dtype=torch.float64) -> torch.Tensor:
    """Logits whose argmax is `index`: scale * one_hot(index). index of any shape; adds a last axis n."""
    return scale * torch.nn.functional.one_hot(index.long(), n).to(dtype)
