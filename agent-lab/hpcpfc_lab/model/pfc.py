"""PFC: the GRU controller of spec 3.7 (M2), and the stubs of M0 / M1 (given logits, no state).

step() only needs the call pfc(state, inp) -> PFCOut. GRUPFC reads last step's readouts:

    z_t   = GRU(z_{t-1}, [tau_t, R_p x_perc, R_r x_rec, r, n_scale * n]) + sigma eps_t
    cmd   = W_cmd z_t                                  6 commands (+x, -x, +y, -y, stay, jump)
    cue   = beta E U_c z_t                             V + 3 items, bound to E
    y     = [beta E U_y z_t, W_y z_t]                  V + 3 items bound to E, then the binary classes

tau_t is the task token of step t (StepInput.token); x_perc, x_rec, r, n come from the state after step t - 1,
z_0 = 0. Illegal answer classes are masked by the task (it knows the rule), not here. No write gate yet
(writes by PFC are a candidate, spec 6). With tie_item_heads False the item heads are plain linear maps.

With a layer of CA1 cells (ModelConfig.memory = "slots", v3.x, or "fields", v3.4) the GRU input is
[tau_t, R_p x_perc, R_r x_rec, r, n, a_0, v_in, v_out]: n is of order 1 already and is not scaled by n_scale; a_0 (the
blank signal) is there with blank_to_pfc, the two headings (4 numbers) with heading = "landmark" (model spec v3.3
section 9). PFCOut.w_logits is the write gate of spec v3.1 section 5, step 2b (a candidate): only stub controllers
give it; GRUPFC has no write head.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class PFCOut:
    cmd_logits: torch.Tensor                  # (B, N_COMMANDS)
    cue_logits: torch.Tensor                  # (B, V + 3)
    y: torch.Tensor | None = None             # answer logits, (B, n_answers)
    z: torch.Tensor | None = None             # hidden state
    w_logits: torch.Tensor | None = None      # (B, 2) write gate (no write, write); None: PFC does not write
    ctx_logits: torch.Tensor | None = None    # (B, 2) active context choice (E1, E2); None: task supplies env
    # Logits with the same values as cmd_logits / cue_logits / ctx_logits and another gradient path, for the imitation
    # loss (tasks.route_rollout.SplitGradPFC with answer_path "closed"). None: the loss uses cmd_logits / cue_logits
    imit_cmd_logits: torch.Tensor | None = None
    imit_cue_logits: torch.Tensor | None = None
    imit_ctx_logits: torch.Tensor | None = None
    imit_w_logits: torch.Tensor | None = None


class StubPFC:
    """Returns the logits of step inp.t: cmd_logits (T, B, N_COMMANDS), cue_logits (T, B, V + 3), and optionally
    answer logits y (T, B, n_answers) and write-gate logits w_logits (T, B, 2)."""

    n_neurons = 0

    def __init__(self, cmd_logits: torch.Tensor, cue_logits: torch.Tensor, y: torch.Tensor | None = None,
                 w_logits: torch.Tensor | None = None, ctx_logits: torch.Tensor | None = None):
        if cmd_logits.shape[:2] != cue_logits.shape[:2]:
            raise ValueError(f"cmd and cue logits need the same (T, B), got {cmd_logits.shape}, {cue_logits.shape}")
        self.cmd_logits = cmd_logits
        self.cue_logits = cue_logits
        self.y = y
        self.w_logits = w_logits
        self.ctx_logits = ctx_logits

    def __call__(self, state, inp) -> PFCOut:
        return PFCOut(self.cmd_logits[inp.t], self.cue_logits[inp.t],
                      None if self.y is None else self.y[inp.t],
                      w_logits=None if self.w_logits is None else self.w_logits[inp.t],
                      ctx_logits=None if self.ctx_logits is None else self.ctx_logits[inp.t])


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


class GRUPFC(nn.Module):
    """The trained PFC (spec 3.7). Its parameters: the GRU, R_p, R_r and the heads; exit 1's P_r lives in HPCModel.

    E is the model's embedding (a non-persistent buffer, shared, not trained). n_binary: answer classes after the
    V + 3 items (stage A: 2; 0 for the route tasks of v3.x, whose answers are the V + 3 items: then there is no W_y).
    """

    def __init__(self, cfg, E: torch.Tensor, token_dim: int, n_binary: int):
        super().__init__()
        from hpcpfc_lab.model.mec import N_COMMANDS

        dt = cfg.torch_dtype
        n_vocab, n_s = E.shape
        self.cfg = cfg
        self.n_vocab, self.n_binary, self.token_dim = n_vocab, n_binary, token_dim
        self.register_buffer("E", E.detach().to(dt), persistent=False)
        self.R_p = nn.Linear(n_s, cfg.d_read, bias=False, dtype=dt)
        self.R_r = nn.Linear(n_s, cfg.d_read, bias=False, dtype=dt)
        self.gru = nn.GRUCell(token_dim + 2 * cfg.d_read + cfg.d_r + cfg.n_hpc_scalars, cfg.n_z, dtype=dt)
        self.W_cmd = nn.Linear(cfg.n_z, N_COMMANDS, dtype=dt)
        if cfg.tie_item_heads:
            self.U_c = nn.Linear(cfg.n_z, n_s, bias=False, dtype=dt)
            self.U_y = nn.Linear(cfg.n_z, n_s, bias=False, dtype=dt)
        else:
            self.U_c = nn.Linear(cfg.n_z, n_vocab, dtype=dt)
            self.U_y = nn.Linear(cfg.n_z, n_vocab, dtype=dt)
        self.W_y = nn.Linear(cfg.n_z, n_binary, dtype=dt) if n_binary > 0 else None
        self.W_ctx = nn.Linear(cfg.n_z, 2, dtype=dt) if cfg.context_source == "pfc" else None
        self.W_write = nn.Linear(cfg.n_z, 2, dtype=dt) if cfg.pfc_write else None

    @property
    def n_neurons(self) -> int:
        return self.cfg.n_z

    def item_logits(self, head: nn.Linear, z: torch.Tensor, E_ep: torch.Tensor | None = None) -> torch.Tensor:
        """(B, V + 3): beta E_j . U z when tied (E_ep: the episode's own embedding), else a plain linear head."""
        if not self.cfg.tie_item_heads:
            return head(z)
        if E_ep is None:
            return self.cfg.head_beta * head(z) @ self.E.T
        return self.cfg.head_beta * torch.einsum("bn,bvn->bv", head(z), E_ep)

    def read(self, st, inp) -> torch.Tensor:
        """The GRU's input of this step: the token and last step's readouts (module docstring)."""
        B = st.g.shape[0]
        tok = inp.token
        if tok is None:
            tok = st.g.new_zeros(B, self.token_dim)
        if self.cfg.has_ca1_layer:
            parts = [tok, self.R_p(st.x_perc), self.R_r(st.x_rec), st.r, st.n.unsqueeze(-1)]
            if self.cfg.blank_to_pfc:
                parts.append(st.blank.unsqueeze(-1))
            if self.cfg.heading == "landmark":
                parts += [st.v_in, st.v_out]
            if self.cfg.blank_strict:
                if st.blank_strict is None:
                    raise ValueError("blank_strict is enabled in ModelConfig, but State.blank_strict is None")
                parts.append(st.blank_strict.unsqueeze(-1))
            return torch.cat(parts, dim=-1)
        return torch.cat([tok, self.R_p(st.x_perc), self.R_r(st.x_rec), st.r,
                          self.cfg.n_scale * st.n.unsqueeze(-1)], dim=-1)

    def answer_logits(self, z: torch.Tensor, E_ep: torch.Tensor | None = None) -> torch.Tensor:
        y = self.item_logits(self.U_y, z, E_ep)
        if self.W_y is not None:
            y = torch.cat([y, self.W_y(z)], dim=-1)
        return y

    def forward(self, st, inp) -> PFCOut:
        x = self.read(st, inp)
        z_prev = st.z if st.z is not None else x.new_zeros(x.shape[0], self.cfg.n_z)
        z = self.gru(x, z_prev)
        if self.cfg.noise_sigma > 0:
            z = z + self.cfg.noise_sigma * torch.randn_like(z)
        E_ep = getattr(inp, "E", None)
        ctx_logits = None if self.W_ctx is None else self.W_ctx(z)
        w_logits = None if self.W_write is None else self.W_write(z)
        return PFCOut(self.W_cmd(z), self.item_logits(self.U_c, z, E_ep), self.answer_logits(z, E_ep), z,
                      w_logits=w_logits, ctx_logits=ctx_logits)
