"""One time step of the v1.1 model (spec section 4), batched.

Order within a step: PFC reads last step's readouts and issues a command and a cue -> S superficial
layer -> MEC moves (a real move overrides PFC's command) or jumps -> CA3 address -> CA1 prediction
and mismatch -> S deep layer (x_rec) -> one-shot writes -> exit 1 for the next step.

    cmd    = st_onehot(cmd_logits)                       +x, -x, +y, -y, stay, jump
    cue    = st_onehot(cue_logits);  x_cue = E^T cue       (E: the episode's own if inp.E is given)
             on rows inp.hard: a one-hot without gradient, drawn from the softmax on rows inp.sample (M2e)
    g      = shift(g, move)                              real move
           = move(g, cmd_moves) + cmd_jump jump(W_gh relu(W_hs x_cue))   otherwise
             one-hot MEC: move = sum_k cmd_k shift(g, k), jump = per-module WTA
             phasor MEC (v2.0): move = (sum_k cmd_k) R(sum_k cmd_k v_k) g, jump = each (cos, sin) pair normalized
    h      = relu(W_hg g - theta)
    s_hat  = W_sh h;  x = x_perc if observed else x_cue;  e = x - s_hat;  n = ||e||^2 / N_s
    x_rec  = clean(s_hat)                                 backward at cfg.beta_clean_bwd if set (M2d)
           = 0 (BLANK) where nu(h) > cfg.blank_tau        nu = delta h^T P h / |h|^2, P of W_sh before the write
    write  W_sh <- (h -> E[o]),  W_hs <- (E[o] -> h)     where observed and write is on
    r      = P h

Fixed weights (W_hg, W_gh, E, the move permutations or rotations) are buffers; the only parameter here is
exit 1's P (P_r in spec v1.2; the trained PFC and its readers R_p, R_r are in model.pfc). Lesion "pfc_alone" (ModelConfig.lesion): on query steps PFC reads x_rec = r = n = 0 and
its commands leave MEC where it is. The sequence scaffold W_vh and the "follow" command (stage C),
the other lesions and the velocity / exit-1 / cue-route variants are not implemented yet.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.model import fastweights as fwm
from hpcpfc_lab.model.build import FixedWeights, PhasorFixed
from hpcpfc_lab.model.ca1 import compare
from hpcpfc_lab.model.ca3 import CA3
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.cortex import Cortex
from hpcpfc_lab.model.fastweights import FastWeight
from hpcpfc_lab.model.mec import JUMP, MEC, N_MOVES
from hpcpfc_lab.model.mec_phasor import PhasorMEC
from hpcpfc_lab.model.pfc import PFCOut
from hpcpfc_lab.model.st import choose


class HPCModel(nn.Module):
    """MEC, CA3, S and exit 1 with their fixed weights; the fast weights live in State."""

    def __init__(self, cfg: ModelConfig, fixed: FixedWeights | PhasorFixed, E: np.ndarray, seed: int = 0):
        super().__init__()
        dtype = cfg.torch_dtype
        if isinstance(fixed, PhasorFixed) != (cfg.mec == "phasor"):
            raise ValueError(f"fixed weights {type(fixed).__name__} do not match mec {cfg.mec!r}")
        if E.shape[1] != cfg.n_s:
            raise ValueError(f"E has {E.shape[1]} columns, expected n_s = {cfg.n_s}")
        self.cfg = cfg
        if cfg.mec == "phasor":
            if fixed.W_hg.shape != (cfg.n_h, 6 * len(fixed.periods)):
                raise ValueError(f"W_hg has shape {fixed.W_hg.shape}, expected {(cfg.n_h, 6 * len(fixed.periods))}")
            self.mec = PhasorMEC(fixed.periods, fixed.offsets, fixed.side, dtype)
            self.ca3 = CA3(fixed.W_hg, fixed.W_gh, fixed.theta, dtype)
        else:
            sc = fixed.scaffold
            if sc.W_pg.shape != (cfg.n_h, sc.grid.n_grid):
                raise ValueError(f"W_hg has shape {sc.W_pg.shape}, expected {(cfg.n_h, sc.grid.n_grid)}")
            self.mec = MEC(sc.grid, fixed.wta_scale, dtype)
            self.ca3 = CA3(sc.W_pg, sc.W_gp, cfg.theta, dtype)
        self.cortex = Cortex(E, cfg.beta_clean, dtype)
        self.exit1 = nn.Linear(cfg.n_h, cfg.d_r, bias=False, dtype=dtype)
        gen = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            self.exit1.weight.copy_(torch.randn(cfg.d_r, cfg.n_h, generator=gen, dtype=dtype) / np.sqrt(cfg.n_h))

    @property
    def n_s(self) -> int:
        return self.cortex.n_s

    @property
    def n_h(self) -> int:
        return self.ca3.n_h

    def empty_fast(self, batch: int) -> tuple[FastWeight, FastWeight]:
        """Cleared W_sh (h -> s) and W_hs (s -> h)."""
        c, dt = self.cfg, self.cfg.torch_dtype
        dev = self.cortex.E.device
        return (fwm.empty(batch, self.n_s, self.n_h, c.write_rule, c.rls_delta, dt, dev),
                fwm.empty(batch, self.n_h, self.n_s, c.write_rule, c.rls_delta, dt, dev))

    def init_state(self, start_pos) -> State:
        """Start of an episode at positions start_pos (B, 2): MEC there, fast weights cleared."""
        g = self.mec.encode(np.asarray(start_pos).reshape(-1, 2))
        h = self.ca3.address(g)
        B = g.shape[0]
        zeros = torch.zeros(B, self.n_s, dtype=g.dtype, device=g.device)
        W_sh, W_hs = self.empty_fast(B)
        return State(g=g, h=h, x_perc=zeros, x_rec=zeros, r=self.exit1(h),
                     n=torch.zeros(B, dtype=g.dtype, device=g.device), W_sh=W_sh, W_hs=W_hs)

    def recall_at(self, st: State, g: torch.Tensor) -> torch.Tensor:
        """s_hat at grid states g (B, N_g) from the current W_sh (evaluation)."""
        return st.W_sh.read(self.ca3.address(g))

    def jump_target(self, st: State, x_cue: torch.Tensor) -> torch.Tensor:
        """Hard jump destination jump(W_gh relu(W_hs x_cue)) (evaluation)."""
        u = self.ca3.grid_input(torch.relu(st.W_hs.read(x_cue)))
        return self.mec.jump(u, self.cfg.beta_wta).detach()


@dataclass(frozen=True)
class State:
    """What a step leaves for the next one (batch on axis 0)."""

    g: torch.Tensor          # (B, N_g) MEC
    h: torch.Tensor          # (B, N_h) CA3
    x_perc: torch.Tensor     # (B, N_s) S superficial, percept
    x_rec: torch.Tensor      # (B, N_s) S deep
    r: torch.Tensor          # (B, d_r) exit 1
    n: torch.Tensor          # (B,) CA1 mismatch
    W_sh: FastWeight
    W_hs: FastWeight
    z: torch.Tensor | None = None   # PFC hidden state (None for the stub)

    def expand(self, batch: int) -> State:
        """A batch-1 state as `batch` identical episodes (views, no copy), e.g. one study phase
        followed by many queries."""
        ex = lambda a: None if a is None else a.expand(batch, *a.shape[1:])
        return State(g=ex(self.g), h=ex(self.h), x_perc=ex(self.x_perc), x_rec=ex(self.x_rec), r=ex(self.r),
                     n=ex(self.n), W_sh=self.W_sh.expand(batch), W_hs=self.W_hs.expand(batch), z=ex(self.z))


@dataclass(frozen=True)
class StepInput:
    """What the task gives at step t. -1 in obs / move means none."""

    t: int
    obs: torch.Tensor        # (B,) long, item index or -1
    move: torch.Tensor       # (B,) long, index into mec.MOVES or -1 (then PFC's command applies)
    write: torch.Tensor      # (B,) bool, write where an item is observed
    token: torch.Tensor | None = None
    query: torch.Tensor | None = None   # (B,) bool, query phase (where lesions apply); None = nowhere
    E: torch.Tensor | None = None       # (B, V + 3, N_s) per-episode embedding (variant resample_items); None = fixed E
    hard: torch.Tensor | None = None    # (B,) bool, command and cue are one-hots without gradient (REINFORCE, M2e)
    sample: torch.Tensor | None = None  # (B,) bool, subset of hard: command and cue drawn from their softmax

    @classmethod
    def make(cls, t: int, batch: int, obs=-1, move=-1, write=False, token=None, query=False) -> StepInput:
        """Scalars are broadcast to the batch."""
        def vec(v, dtype):
            return torch.as_tensor(v, dtype=dtype).expand(batch).clone()
        return cls(t, vec(obs, torch.long), vec(move, torch.long), vec(write, torch.bool), token,
                   vec(query, torch.bool))


def without_hpc(st: State, where: torch.Tensor) -> State:
    """st with the readouts PFC gets from HPC (x_rec, r, n) set to 0 where `where` (B,) is True."""
    keep = (~where).to(st.r.dtype)
    return dataclasses.replace(st, x_rec=st.x_rec * keep.unsqueeze(-1), r=st.r * keep.unsqueeze(-1), n=st.n * keep)


@dataclass(frozen=True)
class StepOut:
    """Diagnostics of one step."""

    cmd: torch.Tensor        # (B, N_COMMANDS) straight-through one-hot (softmax if relaxed)
    cue: torch.Tensor        # (B, V + 3)
    x_cue: torch.Tensor      # (B, N_s)
    s_hat: torch.Tensor      # (B, N_s)
    e: torch.Tensor          # (B, N_s)
    y: torch.Tensor | None   # answer logits from PFC
    u: torch.Tensor | None   # (B, N_g) jump input W_gh relu(W_hs x_cue); None if every element moved for real
    pfc: PFCOut | None = None   # PFC's raw output (logits before the straight-through argmax), for the losses
    nu: torch.Tensor | None = None   # (B,) address novelty of h before the step's write (only with cfg.blank_tau)


def step(model: HPCModel, pfc, st: State, inp: StepInput, relaxed: bool = False) -> tuple[State, StepOut]:
    """One time step. relaxed=True replaces every argmax by its softmax (finite-difference checks only)."""
    cfg, mec, ca3, cortex = model.cfg, model.mec, model.ca3, model.cortex
    pfc_alone = (cfg.lesion == "pfc_alone" and inp.query is not None and bool(inp.query.any()))

    # 1. PFC reads last step's readouts and issues commands
    out = pfc(without_hpc(st, inp.query) if pfc_alone else st, inp)
    cmd = choose(out.cmd_logits, inp.hard, inp.sample, relaxed)
    cue = choose(out.cue_logits, inp.hard, inp.sample, relaxed)

    # 2. S, superficial layer
    seen = inp.obs >= 0
    x_perc = cortex.perc(inp.obs, inp.E)
    x_cue = cortex.cue(cue, inp.E)

    # 3. MEC: a real move overrides PFC's command
    has_move = inp.move >= 0
    u = None
    if bool(has_move.all()):
        g = mec.shift(st.g, inp.move)
    else:
        g_move = mec.move(st.g, cmd[:, :N_MOVES])
        u = ca3.grid_input(torch.relu(st.W_hs.read(x_cue)))
        g = g_move + cmd[:, JUMP:JUMP + 1] * mec.jump(u, cfg.beta_wta, relaxed)
        if bool(has_move.any()):
            g = torch.where(has_move.unsqueeze(-1), mec.shift(st.g, inp.move.clamp(min=0)), g)
        if pfc_alone:   # PFC's commands have no effect on MEC
            g = torch.where((inp.query & ~has_move).unsqueeze(-1), st.g, g)

    # 4. CA3 address
    h = ca3.address(g)

    # 5. CA1: prediction and mismatch; exit 2 into the deep layer
    s_hat = st.W_sh.read(h)
    e, n = compare(s_hat, torch.where(seen.unsqueeze(-1), x_perc, x_cue))
    x_rec = cortex.clean(s_hat, inp.E, cfg.beta_clean_bwd)
    nu = None
    if cfg.blank_tau is not None:   # READ reports BLANK on a new address (model spec 6.3)
        with torch.no_grad():
            nu = fwm.novelty(st.W_sh, h, cfg.rls_delta)
        x_rec = torch.where((nu > cfg.blank_tau).unsqueeze(-1), torch.zeros_like(x_rec), x_rec)

    # 6. one-shot writes where an item is observed and writing is on
    W_sh, W_hs = st.W_sh, st.W_hs
    wmask = seen & inp.write
    if bool(wmask.any()):
        hw, sw = (h, x_perc) if cfg.write_grad else (h.detach(), x_perc.detach())
        W_sh = fwm.write(W_sh, hw, sw, wmask)
        W_hs = fwm.write(W_hs, sw, hw, wmask)

    # 7. exit 1, read by PFC at t + 1
    r = model.exit1(h)
    new = State(g=g, h=h, x_perc=x_perc, x_rec=x_rec, r=r, n=n, W_sh=W_sh, W_hs=W_hs, z=out.z)
    return new, StepOut(cmd=cmd, cue=cue, x_cue=x_cue, s_hat=s_hat, e=e, y=out.y, u=u, pfc=out, nu=nu)
