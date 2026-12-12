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

v3.x (ModelConfig.memory = "slots"; model spec v3.1 section 5, v3.3 section 9): the CA1 slot layer (model.ca1_slots)
takes the place of W_sh, W_hs, nu and clean, in the same order within a step (_step_slots):

    2b     PFC's write (candidate; only when PFC gives a write gate): at the cell it has just read, before the move
    2c     the real move of this step is the departure heading of the cell allocated by last step's percept write
    g      = shift(g, move)                                   real move
           = move(g, cmd_moves) + cmd_jump normalize(sum_j a^x_j V_g[j] + a^x_0 g)    otherwise; a^x: query by content
    h      = relu(W_hg g - theta)
    a      = query by position;  x_rec = sum_j a_j V_x[j];  blank = a_0;  n = 1 - sum_j a_j cos(K_x[j], x)
             v_in, v_out = sum_j a_j V_in[j], sum_j a_j V_out[j]                      (heading = "landmark")
    write  percept write at the arrival cell (no-op on a match, overwrite on a mismatch, allocate on a blank);
           a newly allocated cell gets the entry heading
    r      = P h

v3.4 (ModelConfig.memory = "fields"; model spec v3.4 sections 4 and 7): the CA1 fields layer (model.ca1_fields) in the
slot layer's place, the same order within a step (_step_fields). CA1's activity is h; with k = h / |h|:

    2b     PFC's write, as above: W <- W + (x_cue - W k) k^T at the place it has just read (no heading)
    2c     the real move of this step is the departure heading of the memory created by last step's percept write
    g      = move(g, cmd_moves) + cmd_jump normalize((1 - a^x_0) normalize(W_gh a^x) + a^x_0 g)
             a^x: query by content, a softmax over the cells that hold something; W_gh fixed (jump_decode "centres")
    x_hat  = W k;  s = |x_hat|;  b = f(s)                       f: logistic by default (field_readout)
    x_rec  = b x_hat / s;  blank = 1 - b;  n = 1 - b cos(x_hat, x);  v_in, v_out = (b / s) V_in k, (b / s) V_out k
    write  percept write W <- W + (x_perc - W k) k^T (nothing changes on a match); where it creates a memory
           (s <= tau_write before it) the entry heading is written too
    r      = P h                                               exit 1 reads CA1's activity, which is h here

v3.5.1 adds two same-step deep-to-superficial identities to v3.5's RLS pathway. LEC relays only the embedded
PFC cue. MEC relays the normalized jump candidate before fallback and command selection. Neither stores state.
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
from hpcpfc_lab.model.ca1_fields import FieldMemory, FieldParams, PathsFieldMemory
from hpcpfc_lab.model.ca1_rls import RLSFieldMemory, RLSFieldParams
from hpcpfc_lab.model.ca1_slots import SlotMemory, SlotParams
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
        self.seed = int(seed)
        self._gain_cache: dict[int, torch.Tensor] = {}
        self._ca3_nbr_cache: torch.Tensor | None = None
        n_h = cfg.ca3_cells
        if cfg.mec == "phasor":
            if fixed.W_hg.shape != (n_h, 6 * len(fixed.periods)):
                raise ValueError(f"W_hg has shape {fixed.W_hg.shape}, expected {(n_h, 6 * len(fixed.periods))}")
            self.mec = PhasorMEC(fixed.periods, fixed.offsets, fixed.side, dtype)
            self.ca3 = CA3(fixed.W_hg, fixed.W_gh, fixed.theta, dtype)
        else:
            sc = fixed.scaffold
            if sc.W_pg.shape != (n_h, sc.grid.n_grid):
                raise ValueError(f"W_hg has shape {sc.W_pg.shape}, expected {(n_h, sc.grid.n_grid)}")
            self.mec = MEC(sc.grid, fixed.wta_scale, dtype)
            self.ca3 = CA3(sc.W_pg, sc.W_gp, cfg.theta, dtype)
        self.cortex = Cortex(E, cfg.beta_clean, dtype)
        self.lec_cue_relay = nn.Identity() if cfg.lec_cue_relay else None
        self.mec_target_relay = nn.Identity() if cfg.mec_target_relay else None
        self.exit1 = nn.Linear(n_h, cfg.d_r, bias=False, dtype=dtype)
        gen = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            self.exit1.weight.copy_(torch.randn(cfg.d_r, n_h, generator=gen, dtype=dtype) / np.sqrt(n_h))
        self.slot_prm = SlotParams.from_config(cfg) if cfg.memory == "slots" else None
        self.field_prm = FieldParams.from_config(cfg) if cfg.memory == "fields" else None
        self.rls_field_prm = RLSFieldParams.from_config(cfg) if (
            cfg.memory == "fields" and cfg.field_write == "rls") else None
        if cfg.memory == "fields":   # CA1 -> MEC, fixed: cell (i, r) projects the grid code at its field centre p_i
            w_gh = self.mec.encode(fixed.centres).T.clone()
            if cfg.ca1_copies > 1:
                w_gh = w_gh.repeat_interleave(cfg.ca1_copies, dim=1)
            self.register_buffer("ca1_W_gh", w_gh, persistent=False)
        self.ca3_centres = getattr(fixed, "centres", None)   # (N_h, 2) field centres of the lattice code (numpy)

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

    def empty_slots(self, batch: int) -> SlotMemory:
        """A cleared CA1 slot memory (memory = "slots")."""
        c = self.cfg
        return SlotMemory.empty(batch, c.n_a, self.n_h, self.n_s, self.mec.n_g, self.slot_prm, key_nnz=c.slot_key_nnz,
                                heading=c.heading == "landmark", dtype=c.torch_dtype, device=self.cortex.E.device)

    def _get_env_gain(self, env_id: int) -> torch.Tensor:
        """Fixed log-normal CA1 gain vector (N_a,) for environment `env_id` (model spec v3.5 section 2.5)."""
        dev, dt = self.cortex.E.device, self.cfg.torch_dtype
        g = self._gain_cache.get(env_id)
        if g is None:
            m = float(self.cfg.context_gain_sd)
            z = np.random.default_rng([self.seed, 1, int(env_id)]).standard_normal((self.n_h, self.cfg.ca1_copies))
            gamma = np.exp(m * z.reshape(-1) - 0.5 * m * m)
            g = torch.as_tensor(gamma, dtype=dt, device=dev)
            self._gain_cache[env_id] = g
        elif g.device != dev or g.dtype != dt:
            g = g.to(device=dev, dtype=dt)
            self._gain_cache[env_id] = g
        return g

    def env_gain(self, env: torch.Tensor | None, batch: int) -> torch.Tensor:
        """Batch of CA1 gain vectors (B, N_a) for environment ids `env` (None: env 0 everywhere)."""
        if self.cfg.context != "gain":
            return torch.ones(batch, self.cfg.ca1_cells, dtype=self.cfg.torch_dtype, device=self.cortex.E.device)
        if env is None:
            return self._get_env_gain(0).unsqueeze(0).expand(batch, -1)
        vals = [int(e) for e in env.reshape(-1).tolist()]
        if len(vals) == 1 or all(v == vals[0] for v in vals):
            return self._get_env_gain(vals[0]).unsqueeze(0).expand(batch, -1)
        return torch.stack([self._get_env_gain(v) for v in vals], dim=0)

    def ca3_nbr(self) -> torch.Tensor:
        """Fixed CA3 place-field neighborhood kernel relu(k(p_i - p_j) - theta) of shape (N_h, N_h), cached lazily."""
        dev, dt = self.cortex.E.device, self.cfg.torch_dtype
        if self._ca3_nbr_cache is None or self._ca3_nbr_cache.device != dev or self._ca3_nbr_cache.dtype != dt:
            W = self.ca3.W_hg.to(device=dev, dtype=dt)
            n_waves = W.shape[1] // 2
            self._ca3_nbr_cache = torch.relu(float(n_waves) * (W @ W.T) - float(self.ca3.theta))
        return self._ca3_nbr_cache

    def ca1_activity(self, h: torch.Tensor, env: torch.Tensor | None = None,
                     gain_mult: torch.Tensor | None = None) -> torch.Tensor:
        """CA1 activity a (B, N_a) from CA3 activity h (B, N_h): R copies times fixed env gains (and optional noise)."""
        a = h if self.cfg.ca1_copies == 1 else h.repeat_interleave(self.cfg.ca1_copies, dim=-1)
        if self.cfg.context == "gain":
            a = a * self.env_gain(env, h.shape[0])
        if gain_mult is not None:
            a = a * gain_mult.to(device=a.device, dtype=a.dtype)
        return a

    def ca1_activity_gain(self, h: torch.Tensor, gain: torch.Tensor,
                          gain_mult: torch.Tensor | None = None) -> torch.Tensor:
        """CA1 activity a (B, N_a) from CA3 activity h (B, N_h) multiplied by an explicit gain tensor (B, N_a)."""
        a = h if self.cfg.ca1_copies == 1 else h.repeat_interleave(self.cfg.ca1_copies, dim=-1)
        a = a * gain
        if gain_mult is not None:
            a = a * gain_mult.to(device=a.device, dtype=a.dtype)
        return a

    def _apply_cleanup(self, rd, x: torch.Tensor, E_ep: torch.Tensor | None,
                       cleanup_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply optional vocabulary cleanup to a FieldRead; blank stays from raw s, mismatch uses cleaned x_dir."""
        if self.cfg.item_cleanup == "off":
            return rd.x_rec, rd.n
        eps = self.field_prm.eps
        x_dir = self.cortex.cleanup(rd.x_hat, mode=self.cfg.item_cleanup, beta=self.cfg.cleanup_beta,
                                    E_ep=E_ep, vocab_mask=cleanup_mask, eps=eps)
        x_rec = rd.b.unsqueeze(-1) * x_dir
        cos_x = (x_dir * x).sum(dim=-1) / (
            torch.sqrt((x_dir * x_dir).sum(dim=-1) + eps * eps) * torch.sqrt((x * x).sum(dim=-1) + eps * eps) + eps
        )
        return x_rec, 1.0 - rd.b * cos_x

    def _blank_strict(self, s: torch.Tensor) -> torch.Tensor:
        """Strict blank signal a_0^strict = 1 - sigmoid(beta_strict * (s - tau_strict)) (model spec v3.5 section 2.7)."""
        return 1.0 - torch.sigmoid(self.cfg.blank_strict_beta * (s - self.cfg.blank_strict_tau))

    def empty_fields(self, batch: int) -> FieldMemory | RLSFieldMemory | PathsFieldMemory:
        """A cleared CA1 fields memory (memory = "fields", delta or rls, optionally wrapped in PathsFieldMemory)."""
        c = self.cfg
        n_g = self.mec.n_g if c.jump_decode in ("stored", "stored_rls") else 0
        if c.field_write == "rls":
            base = RLSFieldMemory.empty(batch, c.ca1_cells, self.n_s, self.rls_field_prm,
                                        heading=c.heading == "landmark", n_g=n_g, dtype=c.torch_dtype,
                                        device=self.cortex.E.device)
        else:
            base = FieldMemory.empty(batch, c.ca1_cells, self.n_s, self.field_prm, heading=c.heading == "landmark",
                                     n_g=n_g, dtype=c.torch_dtype, device=self.cortex.E.device)
        return PathsFieldMemory.empty(base) if c.context == "paths" else base

    def init_state(self, start_pos, env: torch.Tensor | None = None) -> State:
        """Start of an episode at positions start_pos (B, 2): MEC there, fast weights cleared.

        memory "slots": the readouts are those of the empty memory: x_rec = 0, blank = 1 and n = 1 (nothing is stored
        here), headings 0, no newly allocated cell. memory "fields": the same, read from the empty memory by the
        step's own formula (blank = 1 - f(0), which is 1 - 3e-4 for the logistic readout)."""
        g = self.mec.encode(np.asarray(start_pos).reshape(-1, 2))
        h = self.ca3.address(g)
        B = g.shape[0]
        zeros = torch.zeros(B, self.n_s, dtype=g.dtype, device=g.device)
        if self.cfg.memory == "fields":
            mem = self.empty_fields(B)
            a = self.ca1_activity(h, env)
            rd = mem.read(a, zeros, env=env) if isinstance(mem, PathsFieldMemory) else mem.read(a, zeros)
            x_rec, n = self._apply_cleanup(rd, zeros, None, None)
            keep_a = self.cfg.ca1_copies > 1 or self.cfg.context == "gain" or self.cfg.field_write == "rls"
            return State(g=g, h=h, x_perc=zeros, x_rec=x_rec, r=self.exit1(h), n=n, W_sh=None, W_hs=None,
                         mem=mem, blank=rd.blank, v_in=rd.v_in, v_out=rd.v_out,
                         new_cell=torch.full((B,), -1, dtype=torch.long, device=g.device),
                         ca1_a=a if keep_a else None, blank_strict=self._blank_strict(rd.s))
        if self.cfg.memory == "slots":
            one = torch.ones(B, dtype=g.dtype, device=g.device)
            v0 = torch.zeros(B, 2, dtype=g.dtype, device=g.device) if self.cfg.heading == "landmark" else None
            return State(g=g, h=h, x_perc=zeros, x_rec=zeros, r=self.exit1(h), n=one, W_sh=None, W_hs=None,
                         mem=self.empty_slots(B), blank=one, v_in=v0, v_out=v0,
                         new_cell=torch.full((B,), -1, dtype=torch.long, device=g.device))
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
    W_sh: FastWeight | None  # memory "linear" (None with the slot memory)
    W_hs: FastWeight | None
    z: torch.Tensor | None = None   # PFC hidden state (None for the stub)
    # memory "slots" and "fields" (v3.x); all None with the linear memory
    mem: SlotMemory | FieldMemory | RLSFieldMemory | PathsFieldMemory | None = None   # the CA1 cells' fast synapses
    blank: torch.Tensor | None = None      # (B,) null weight a_0 of the query by position (fields: 1 - b)
    v_in: torch.Tensor | None = None       # (B, 2) entry heading read at this place (heading "landmark")
    v_out: torch.Tensor | None = None      # (B, 2) departure heading
    new_cell: torch.Tensor | None = None   # (B,) long: the cell/key index this step's percept write created, -1 if none
    ca1_a: torch.Tensor | None = None      # (B, N_a) CA1 activity (v3.5 fields with copies / gain / RLS; None = st.h)
    blank_strict: torch.Tensor | None = None  # (B,) strict blank signal a_0^strict (v3.5 fields; None elsewhere)

    def expand(self, batch: int) -> State:
        """A batch-1 state as `batch` identical episodes (views, no copy), e.g. one study phase
        followed by many queries."""
        ex = lambda a: None if a is None else a.expand(batch, *a.shape[1:])
        if self.mem is not None:
            return State(g=ex(self.g), h=ex(self.h), x_perc=ex(self.x_perc), x_rec=ex(self.x_rec), r=ex(self.r),
                         n=ex(self.n), W_sh=None, W_hs=None, z=ex(self.z), mem=self.mem.expand(batch),
                         blank=ex(self.blank), v_in=ex(self.v_in), v_out=ex(self.v_out), new_cell=ex(self.new_cell),
                         ca1_a=ex(self.ca1_a), blank_strict=ex(self.blank_strict))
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
    drift: torch.Tensor | None = None   # (B, 2) extra displacement in cells added to this step's move, real or
    #                                     commanded (path-integration noise given by a check; a jump is not displaced).
    #                                     Phasor MEC with memory "slots" or "fields" only; the model has no noise
    env: torch.Tensor | None = None     # (B,) long environment id for CA1 gain remapping (v3.5); None = env 0
    env_bank: torch.Tensor | None = None  # (B, 2) long [E1, E2] episode env ids for PFC active context selection
    cleanup_mask: torch.Tensor | None = None  # optional (V + 3,) or (B, V + 3) bool mask restricting item cleanup
    gain_mult: torch.Tensor | None = None     # optional (B, N_a) multiplicative perturbation on CA1 activity (check G)

    @classmethod
    def make(cls, t: int, batch: int, obs=-1, move=-1, write=False, token=None, query=False, env=None,
             env_bank=None) -> StepInput:
        """Scalars are broadcast to the batch."""
        def vec(v, dtype):
            return torch.as_tensor(v, dtype=dtype).expand(batch).clone()
        env_t = None if env is None else vec(env, torch.long)
        bank_t = None if env_bank is None else torch.as_tensor(env_bank, dtype=torch.long).expand(batch, 2).clone()
        return cls(t, vec(obs, torch.long), vec(move, torch.long), vec(write, torch.bool), token,
                   vec(query, torch.bool), env=env_t, env_bank=bank_t)


def without_hpc(st: State, where: torch.Tensor) -> State:
    """st with the readouts PFC gets from HPC (x_rec, r, n; with the slot memory also the blank a_0 and the headings)
    set to 0 where `where` (B,) is True."""
    keep = (~where).to(st.r.dtype)
    new = dataclasses.replace(st, x_rec=st.x_rec * keep.unsqueeze(-1), r=st.r * keep.unsqueeze(-1), n=st.n * keep)
    if st.mem is None:
        return new
    mul = lambda a: None if a is None else a * (keep if a.dim() == 1 else keep.unsqueeze(-1))
    return dataclasses.replace(new, blank=mul(st.blank), blank_strict=mul(st.blank_strict),
                               v_in=mul(st.v_in), v_out=mul(st.v_out))


@dataclass(frozen=True)
class StepOut:
    """Diagnostics of one step."""

    cmd: torch.Tensor        # (B, N_COMMANDS) straight-through one-hot (softmax if relaxed)
    cue: torch.Tensor        # (B, V + 3)
    x_cue: torch.Tensor      # (B, N_s)
    s_hat: torch.Tensor | None   # (B, N_s); None with the slot memory (its readout is State.x_rec)
    e: torch.Tensor | None       # (B, N_s); None with the slot memory
    y: torch.Tensor | None   # answer logits from PFC
    u: torch.Tensor | None   # (B, N_g) jump input W_gh relu(W_hs x_cue); None if every element moved for real
    pfc: PFCOut | None = None   # PFC's raw output (logits before the straight-through argmax), for the losses
    nu: torch.Tensor | None = None   # (B,) address novelty of h before the step's write (only with cfg.blank_tau)
    a: torch.Tensor | None = None        # (B, N_a + 1) slot memory: activity of the query by position (before the write)
    a_jump: torch.Tensor | None = None   # (B, N_a + 1) slot / fields memory: activity of the query by content (the
    #                                      jump); None if every element moved for real
    s: torch.Tensor | None = None        # (B,) fields memory: strength |W h / |h|| of the read by position (before
    #                                      the write); its `a` is None (CA1's activity is State.h)
    ctx: torch.Tensor | None = None      # (B, 2) straight-through one-hot active context selection (context_source='pfc')
    wrote: torch.Tensor | None = None    # (B,) bool: whether step 2b executed a PFC write; None if no w_logits


def step(model: HPCModel, pfc, st: State, inp: StepInput, relaxed: bool = False) -> tuple[State, StepOut]:
    """One time step. relaxed=True replaces every argmax by its softmax (finite-difference checks only)."""
    if model.cfg.memory == "slots":
        return _step_slots(model, pfc, st, inp, relaxed)
    if model.cfg.memory == "fields":
        return _step_fields(model, pfc, st, inp, relaxed)
    if inp.drift is not None:
        raise ValueError("StepInput.drift is only implemented for memory 'slots' and 'fields'")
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


def _step_slots(model: HPCModel, pfc, st: State, inp: StepInput, relaxed: bool = False) -> tuple[State, StepOut]:
    """One time step with the CA1 slot memory (memory = "slots"; model spec v3.1 section 5, v3.3 section 9)."""
    cfg, mec, ca3, cortex = model.cfg, model.mec, model.ca3, model.cortex
    heading = cfg.heading == "landmark"
    pfc_alone = (cfg.lesion == "pfc_alone" and inp.query is not None and bool(inp.query.any()))

    # 1. PFC reads last step's readouts (x_perc, x_rec, r, n, blank, headings) and issues commands
    out = pfc(without_hpc(st, inp.query) if pfc_alone else st, inp)
    cmd = choose(out.cmd_logits, inp.hard, inp.sample, relaxed)
    cue = choose(out.cue_logits, inp.hard, inp.sample, relaxed)

    # 2. S, superficial layer
    seen = inp.obs >= 0
    x_perc = cortex.perc(inp.obs, inp.E)
    x_cue = cortex.cue(cue, inp.E)
    has_move = inp.move >= 0
    mem = st.mem

    # 2b. candidate: PFC's write at the cell it has just read (st.h, st.g), before the move. The gate is a hard
    #     choice; it has no effect on a step with an observation, nor on lesioned steps of pfc_alone. When
    #     cfg.pfc_write is True (GRUPFC write head), passive carried steps (has_move) also do not trigger writes.
    wrote = None
    if out.w_logits is not None:
        if cfg.pfc_write:
            w_oh = choose(out.w_logits, inp.hard, inp.sample, relaxed)
            gate = (w_oh[:, 1] > 0.5) & ~seen & ~has_move
        else:
            gate = (out.w_logits.argmax(dim=-1) == 1) & ~seen
        if pfc_alone:
            gate = gate & ~inp.query
        wrote = gate
        if bool(gate.any()):
            hw, gw, xw = (st.h, st.g, x_cue) if cfg.write_grad else (st.h.detach(), st.g.detach(), x_cue.detach())
            mem, _ = mem.write(hw, gw, xw, gate)

    # 2c. departure heading: the real move of this step goes to the cell allocated by last step's percept write
    #     (a real "stay" is not a departure: the cell keeps its 0, and it is too late one step after)
    if heading:
        v_move = mec.velocities[inp.move.clamp(min=0)]
        leaving = (st.new_cell >= 0) & has_move & inp.write & (v_move != 0).any(dim=-1)
        if bool(leaving.any()):
            mem = mem.set_out(st.new_cell, v_move, leaving)

    # 3. MEC: a real move overrides PFC's command
    a_jump = None
    if bool(has_move.all()):
        g = mec.shift(st.g, inp.move)
        if inp.drift is not None:
            g = mec.displace(g, inp.drift)
    else:
        g_move = mec.move(st.g, cmd[:, :N_MOVES])
        if inp.drift is not None:
            g_move = mec.displace(g_move, inp.drift)
        a_jump = mem.attend(st.h, x_cue, gains=(cfg.slot_jump_gain_h, 1.0), query="content")
        # the null slot returns the current g: with no match the pointer stays where it is (slot_jump_miss "stay")
        g_jump = mec.jump(mem.read_g(a_jump) + a_jump[:, :1] * st.g)
        g = g_move + cmd[:, JUMP:JUMP + 1] * g_jump
        if bool(has_move.any()):
            g_real = mec.shift(st.g, inp.move.clamp(min=0))
            if inp.drift is not None:
                g_real = mec.displace(g_real, inp.drift)
            g = torch.where(has_move.unsqueeze(-1), g_real, g)
        if pfc_alone:   # PFC's commands have no effect on MEC
            g = torch.where((inp.query & ~has_move).unsqueeze(-1), st.g, g)

    # 4. CA3 address
    h = ca3.address(g)

    # 5. CA1, query by position: exit 2, blank, mismatch and the headings, all from the same activity a
    x = torch.where(seen.unsqueeze(-1), x_perc, x_cue)        # what EC3 carries: the comparison target
    a = mem.attend(h, None, gains=(1.0, 0.0), query="position")
    x_rec = mem.read_x(a)
    blank = a[:, 0]
    n = mem.mismatch(a, x)
    v_in, v_out = mem.read_heading(a) if heading else (None, None)

    # 6. percept write at the arrival cell; a newly allocated cell also gets the entry heading
    new_cell = torch.full_like(inp.obs, -1)
    wmask = seen & inp.write
    if bool(wmask.any()):
        hw, gw, sw = (h, g, x_perc) if cfg.write_grad else (h.detach(), g.detach(), x_perc.detach())
        entry = mec.velocities[inp.move.clamp(min=0)] * has_move.unsqueeze(-1).to(g.dtype) if heading else None
        mem, new_cell = mem.write(hw, gw, sw, wmask, v_in=entry)

    # 7. exit 1, read by PFC at t + 1
    r = model.exit1(h)
    new = State(g=g, h=h, x_perc=x_perc, x_rec=x_rec, r=r, n=n, W_sh=None, W_hs=None, z=out.z, mem=mem, blank=blank,
                v_in=v_in, v_out=v_out, new_cell=new_cell)
    return new, StepOut(cmd=cmd, cue=cue, x_cue=x_cue, s_hat=None, e=None, y=out.y, u=None, pfc=out, a=a,
                        a_jump=a_jump, wrote=wrote)


def _step_fields(model: HPCModel, pfc, st: State, inp: StepInput, relaxed: bool = False) -> tuple[State, StepOut]:
    """One time step with the CA1 fields memory (memory = "fields"; v3.4 delta or v3.5 RLS + gains + cleanup)."""
    cfg, mec, ca3, cortex = model.cfg, model.mec, model.ca3, model.cortex
    heading = cfg.heading == "landmark"
    rls = cfg.field_write == "rls"
    stored = cfg.jump_decode in ("stored", "stored_rls")
    pfc_alone = (cfg.lesion == "pfc_alone" and inp.query is not None and bool(inp.query.any()))
    prev_a = st.ca1_a if st.ca1_a is not None else st.h

    # 1. PFC reads last step's readouts (x_perc, x_rec, r, n, blank, headings) and issues commands
    out = pfc(without_hpc(st, inp.query) if pfc_alone else st, inp)
    cmd = choose(out.cmd_logits, inp.hard, inp.sample, relaxed)
    cue = choose(out.cue_logits, inp.hard, inp.sample, relaxed)
    ctx = None
    eff_env = inp.env
    gain_override = None
    if cfg.context_source == "pfc" and out.ctx_logits is not None:
        ctx = choose(out.ctx_logits, inp.hard, inp.sample, relaxed)
        pfc_ctx_mask = inp.query if (inp.query is not None and not pfc_alone) else None
        if pfc_ctx_mask is not None and bool(pfc_ctx_mask.any()):
            B = st.g.shape[0]
            if inp.env_bank is None or inp.env_bank.shape != (B, 2):
                raise ValueError(f"context_source='pfc' requires StepInput.env_bank of shape {(B, 2)}, "
                                 f"got {None if inp.env_bank is None else tuple(inp.env_bank.shape)}")
            if cfg.context == "gain":
                g_e1 = model.env_gain(inp.env_bank[:, 0], B)
                g_e2 = model.env_gain(inp.env_bank[:, 1], B)
                gain_pfc = ctx[:, 0:1] * g_e1 + ctx[:, 1:2] * g_e2
                if bool(pfc_ctx_mask.all()):
                    gain_override = gain_pfc
                else:
                    gain_override = torch.where(pfc_ctx_mask.unsqueeze(-1), gain_pfc, model.env_gain(inp.env, B))
            elif cfg.context == "paths":
                env_pfc = torch.where(ctx.argmax(dim=-1) == 1, inp.env_bank[:, 1], inp.env_bank[:, 0])
                base_env = inp.env if inp.env is not None else torch.zeros_like(env_pfc)
                eff_env = torch.where(pfc_ctx_mask, env_pfc, base_env)

    # 2. LEC: perception enters superficially. The deep recall readout stays separate from the PFC cue.
    seen = inp.obs >= 0
    x_perc = cortex.perc(inp.obs, inp.E)
    cue_deep = cortex.cue(cue, inp.E)
    x_cue = model.lec_cue_relay(cue_deep) if model.lec_cue_relay is not None else cue_deep
    has_move = inp.move >= 0
    mem = st.mem

    # 2b. PFC's write at the key it has just read (prev_a), before the move: the content x_cue, no heading.
    is_paths = isinstance(mem, PathsFieldMemory)
    wrote = None
    if out.w_logits is not None:
        if cfg.pfc_write:
            w_oh = choose(out.w_logits, inp.hard, inp.sample, relaxed)
            gate = (w_oh[:, 1] > 0.5) & ~seen & ~has_move
        else:
            gate = (out.w_logits.argmax(dim=-1) == 1) & ~seen
        if pfc_alone:
            gate = gate & ~inp.query
        wrote = gate
        if bool(gate.any()):
            aw, gw, xw = (prev_a, st.g, x_cue) if cfg.write_grad else (prev_a.detach(), st.g.detach(), x_cue.detach())
            if is_paths:
                res = mem.write(aw, xw, gate, g=gw if stored else None, env=eff_env, rls=rls)
                mem = res[0]
            elif rls:
                mem, _, _ = mem.write(aw, xw, gate, g=gw if stored else None)
            else:
                mem, _ = mem.write(aw, xw, gate, g=gw if stored else None)

    # 2c. departure heading: the real move of this step goes to the memory created by last step's percept write.
    if heading:
        v_move = mec.velocities[inp.move.clamp(min=0)]
        leaving = (st.new_cell >= 0) & has_move & inp.write & (v_move != 0).any(dim=-1)
        if bool(leaving.any()):
            if is_paths:
                if rls:
                    mem = mem.set_out_target(st.new_cell, v_move, leaving, env=eff_env)
                else:
                    mem = mem.write_out(prev_a if cfg.write_grad else prev_a.detach(), v_move, leaving, env=eff_env)
            elif rls:
                mem = mem.set_out_target(st.new_cell, v_move, leaving)
            else:
                mem = mem.write_out(prev_a if cfg.write_grad else prev_a.detach(), v_move, leaving)

    # 3. MEC: a real move overrides PFC's command
    a_jump = None
    if bool(has_move.all()):
        g = mec.shift(st.g, inp.move)
        if inp.drift is not None:
            g = mec.displace(g, inp.drift)
    else:
        g_move = mec.move(st.g, cmd[:, :N_MOVES])
        if inp.drift is not None:
            g_move = mec.displace(g_move, inp.drift)
        if relaxed or cmd.requires_grad or bool((cmd[:, JUMP] != 0).any()):
            cur_gain = (gain_override if gain_override is not None else model.env_gain(eff_env, st.g.shape[0])) if (
                cfg.context == "gain" and (cfg.jump_decode == "gain_corrected" or (rls and cfg.content_query_gain != "off"))
            ) else None
            q_gain = cur_gain if (rls and cfg.content_query_gain != "off") else None
            q_nbr = model.ca3_nbr() if (rls and cfg.content_query_gain == "ca3_pool") else None
            if is_paths:
                a_jump = mem.recall(x_cue, mode=cfg.content_query if rls else None, env=eff_env,
                                    gain=q_gain, ca3_nbr=q_nbr)
            elif rls:
                a_jump = mem.recall(x_cue, mode=cfg.content_query, gain=q_gain, ca3_nbr=q_nbr)
            else:
                a_jump = mem.recall(x_cue)
            # back to MEC through the fixed W_gh (optionally gain-corrected) or the stored grid codes
            gain = cur_gain if (cfg.jump_decode == "gain_corrected" and cfg.context == "gain") else None
            if is_paths:
                u_jump = mem.read_g(a_jump, model.ca1_W_gh, gain=gain if rls else None, env=eff_env)
            elif rls:
                u_jump = mem.read_g(a_jump, model.ca1_W_gh, gain=gain)
            elif gain is not None:
                u_jump = (a_jump[:, 1:] / gain) @ model.ca1_W_gh.T
            else:
                u_jump = mem.read_g(a_jump, model.ca1_W_gh)
            # Only the decoded candidate crosses the MEC relay. The superficial grid owns fallback and motion.
            candidate_deep = mec.jump(u_jump)
            target = model.mec_target_relay(candidate_deep) if model.mec_target_relay is not None else candidate_deep
            g_jump = mec.jump((1.0 - a_jump[:, :1]) * target + a_jump[:, :1] * st.g)
            g = g_move + cmd[:, JUMP:JUMP + 1] * g_jump
        else:
            g = g_move
        if bool(has_move.any()):
            g_real = mec.shift(st.g, inp.move.clamp(min=0))
            if inp.drift is not None:
                g_real = mec.displace(g_real, inp.drift)
            g = torch.where(has_move.unsqueeze(-1), g_real, g)
        if pfc_alone:   # PFC's commands have no effect on MEC
            g = torch.where((inp.query & ~has_move).unsqueeze(-1), st.g, g)

    # 4. CA3 address; CA1 = R copies of CA3 times fixed environment gains (or PFC-selected gains)
    h = ca3.address(g)
    if gain_override is not None:
        a = model.ca1_activity_gain(h, gain_override, inp.gain_mult)
    else:
        a = model.ca1_activity(h, eff_env, inp.gain_mult)

    # 5. CA1, read by position: blank from raw strength s, optional vocabulary cleanup, mismatch after cleanup
    x = torch.where(seen.unsqueeze(-1), x_perc, x_cue)        # what EC3 carries: the comparison target
    rd = mem.read(a, x, env=eff_env) if is_paths else mem.read(a, x)
    x_rec, n = model._apply_cleanup(rd, x, inp.E, inp.cleanup_mask)
    nu = rd.nu if rls else None

    # 6. percept write at the arrival place; where it creates a memory the entry heading is written too
    new_cell = torch.full_like(inp.obs, -1)
    wmask = seen & inp.write
    if bool(wmask.any()):
        aw, gw, sw = (a, g, x_perc) if cfg.write_grad else (a.detach(), g.detach(), x_perc.detach())
        entry = mec.velocities[inp.move.clamp(min=0)] * has_move.unsqueeze(-1).to(g.dtype) if heading else None
        if is_paths:
            if rls:
                mem, _, new_cell = mem.write(aw, sw, wmask, v_in=entry, g=gw if stored else None, env=eff_env, rls=True)
            else:
                mem, created = mem.write(aw, sw, wmask, v_in=entry, g=gw if stored else None, env=eff_env, rls=False)
                new_cell = torch.where(created, aw.argmax(dim=-1), new_cell)
        elif rls:
            mem, _, new_cell = mem.write(aw, sw, wmask, v_in=entry, g=gw if stored else None)
        else:
            mem, created = mem.write(aw, sw, wmask, v_in=entry, g=gw if stored else None)
            new_cell = torch.where(created, aw.argmax(dim=-1), new_cell)

    # 7. exit 1, read by PFC at t + 1: always CA3's h (no environment gains)
    r = model.exit1(h)
    keep_a = cfg.ca1_copies > 1 or cfg.context == "gain" or rls
    new = State(g=g, h=h, x_perc=x_perc, x_rec=x_rec, r=r, n=n, W_sh=None, W_hs=None, z=out.z, mem=mem,
                blank=rd.blank, v_in=rd.v_in, v_out=rd.v_out, new_cell=new_cell, ca1_a=a if keep_a else None,
                blank_strict=model._blank_strict(rd.s))
    return new, StepOut(cmd=cmd, cue=cue, x_cue=x_cue, s_hat=None, e=None, y=out.y, u=None, pfc=out, nu=nu,
                        a_jump=a_jump, s=rd.s, ctx=ctx, wrote=wrote)
