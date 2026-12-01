"""CA1 fields layer: one CA1 cell per CA3 cell, a memory is a content pattern bound to the cells active at a place
(model spec v3.4 section 4; ModelConfig.memory = "fields").

CA1 cell i gets its proximal input from CA3 cell i alone (fixed weight 1), so CA1's activity is h and every cell has
the place field of its CA3 cell. Its fast synapses, all 0 at the start of an episode:

    K_x[i]            EC3 -> CA1, distal; the same tensor is V_x[i], CA1 -> EC deep layer: the content, with a
                      strength proportional to the cell's activity at the write. Row i here is column i of the
                      spec's matrix W (N_s x N_a)
    V_in[i], V_out[i] CA1 -> PFC: the heading the place was entered with and left with (2-D)
    rho[i]            |K_x[i]|, the binding strength (0: the cell holds nothing). Not a synapse: a cached norm

There is no position key (the place field is the key) and no "used" flag. With k = h / |h|:

Read by position (spec 4.2), no softmax over memories; each memory weighs in by how alike its place and this one are:

    x_hat = W k,   s = |x_hat|,   b = f(s)
    x_rec = b x_hat / s,   blank = 1 - b,   n = 1 - b cos(x_hat, x),   v_in = (b / s) V_in k,   v_out = (b / s) V_out k

    f (FieldParams.readout):  "logistic"  sigmoid(beta_h (s - tau_h))            the default
                              "divisive"  min(1, (1 + c) s / (s + c))            s / (s + c) if not div_norm
                              "raw"       min(s, 1)
    The spec names the two alternatives without a formula; these are the agent's definitions (handoff
    2026-11-22_v34-m0-ca1-fields.md): the three differ in f alone, and "divisive" is scaled to b = 1 on a landmark.

Write (spec 4.3), error x activity, one rule for the three cases (blank: plain Hebbian; same content: e = 0, nothing
changes; other content: overwritten in one step):

    e = x - W k,   W <- W + e k^T                   skipped where |e| <= skip_eps
    created = the read before the write had s <= tau_write: this write makes a new memory (else it rewrites one)

Headings (spec 4.4), the same rule on V_in / V_out: a percept write that creates a memory also writes the entry
heading, V_in <- V_in + (v - V_in k) k^T; write_out puts the departure heading on the same cells one step later.
Rewrites and later visits leave the headings alone.

Query by content (spec 4.5): a softmax with a null slot over the cells that hold something, each cell's weight
times its binding strength,

    d_i = cos(K_x[i], x),   a = softmax([beta_x tau_x, beta_x d_i + log rho_i]),   a[0]: nothing found

so the cells of one landmark share its weight in proportion to rho, i.e. a is that landmark's k. Back to MEC
(read_g): u = W_gh a, W_gh[:, i] = the grid code at cell i's field centre (fixed; jump_decode "centres"), or
u = sum_i a_i V_g[i] with V_g a third fast synapse written like V_in when a memory is created (jump_decode "stored",
v3.3's V_g: exact, kept as a switch to tell "the readouts changed" from "the landing point moved").

Batched (batch on axis 0), float64 by default, nothing is modified in place: a write returns a new FieldMemory, or the
same object when no batch element writes. h has about a dozen non-zero entries, so reads gather the active cells'
rows and writes add to them (the result equals the dense formula; cells with h = 0 contribute nothing, and get no
gradient, in both). The written values are ordinary tensors (the caller detaches them unless ModelConfig.write_grad).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

READOUTS = ("logistic", "divisive", "raw")
JUMP_DECODES = ("centres", "stored")


@dataclass(frozen=True)
class FieldParams:
    """Constants of the fields layer (ModelConfig's slot_* fields, kept under their v3.3 names, and field_*)."""

    beta_h: float
    tau_h: float
    beta_x: float
    tau_x: float
    tau_write: float
    readout: str = "logistic"
    div_const: float = 0.5
    div_norm: bool = True
    skip_eps: float = 1e-6
    eps: float = 1e-12

    def __post_init__(self):
        if self.readout not in READOUTS:
            raise ValueError(f"unknown readout {self.readout!r}; expected one of {READOUTS}")

    @classmethod
    def from_config(cls, cfg) -> FieldParams:
        return cls(float(cfg.slot_beta_h), float(cfg.slot_tau_h), float(cfg.slot_beta_x), float(cfg.slot_tau_x),
                   float(cfg.tau_write), cfg.field_readout, float(cfg.field_div_const), bool(cfg.field_div_norm),
                   float(cfg.field_skip_eps))

    def gate(self, s: torch.Tensor) -> torch.Tensor:
        """b = f(s): how much of the raw readout of strength s passes (module docstring)."""
        if self.readout == "logistic":
            return torch.sigmoid(self.beta_h * (s - self.tau_h))
        if self.readout == "divisive":
            b = s / (s + self.div_const)
            return torch.clamp((1.0 + self.div_const) * b, max=1.0) if self.div_norm else b
        return torch.clamp(s, max=1.0)


@dataclass(frozen=True)
class FieldRead:
    """A read by position (batch on axis 0). n is None when no comparison target was given; the headings are None
    when the memory stores none."""

    x_hat: torch.Tensor                 # (B, N_s) raw readout W k
    s: torch.Tensor                     # (B,) its strength |x_hat|
    b: torch.Tensor                     # (B,) f(s)
    x_rec: torch.Tensor                 # (B, N_s)
    blank: torch.Tensor                 # (B,) 1 - b
    n: torch.Tensor | None              # (B,) mismatch against the target x
    v_in: torch.Tensor | None           # (B, 2)
    v_out: torch.Tensor | None          # (B, 2)
    nu: torch.Tensor | None = None      # (B,) pre-write key novelty (RLS only)


def _norm(v: torch.Tensor, eps: float) -> torch.Tensor:
    """|v| over the last axis as sqrt(sum v^2 + eps^2) (as model.ca1_slots: a finite gradient at v = 0)."""
    return torch.sqrt((v * v).sum(dim=-1) + eps * eps)


def active_cells(h: torch.Tensor, eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """The non-zero entries of k = h / |h|: indices (B, m) and values (B, m), m = the largest number of non-zero
    entries of h in the batch (at least 1); rows with fewer are padded with cells whose value is 0."""
    with torch.no_grad():
        m = max(int((h != 0).sum(dim=1).max()), 1)
        idx = torch.topk(h.abs(), m, dim=1).indices
    return idx, torch.gather(h, 1, idx) / _norm(h, eps).unsqueeze(-1)


def _rows(T: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """T[b, idx[b, j]]: (B, m, d) from T (B, N_a, d)."""
    return torch.gather(T, 1, idx.unsqueeze(-1).expand(-1, -1, T.shape[-1]))


def _project(T: torch.Tensor, idx: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """sum_j k[b, j] T[b, idx[b, j]]: the matrix of rows T times k, (B, d)."""
    return (_rows(T, idx) * k.unsqueeze(-1)).sum(dim=1)


def _add_outer(T: torch.Tensor, idx: torch.Tensor, k: torch.Tensor, e: torch.Tensor,
               where: torch.Tensor) -> torch.Tensor:
    """T + e k^T on the rows `where` (B,): row idx[b, j] of batch element b gets k[b, j] e[b] (out of place)."""
    delta = k.unsqueeze(-1) * (e * where.unsqueeze(-1).to(e.dtype)).unsqueeze(1)
    return T.scatter_add(1, idx.unsqueeze(-1).expand(-1, -1, T.shape[-1]), delta.to(T.dtype))


@dataclass(frozen=True)
class FieldMemory:
    """The fast synapses of the CA1 cells of a batch of episodes."""

    prm: FieldParams
    K_x: torch.Tensor                   # (B, N_a, N_s); also V_x. Row i = column i of the spec's W
    rho: torch.Tensor                   # (B, N_a) |K_x[i]|
    V_in: torch.Tensor | None = None    # (B, N_a, 2) entry heading; None: headings off
    V_out: torch.Tensor | None = None   # (B, N_a, 2) departure heading
    V_g: torch.Tensor | None = None     # (B, N_a, N_g) only with jump_decode "stored"

    # --- construction ----------------------------------------------------------

    @classmethod
    def empty(cls, batch: int, n_a: int, n_s: int, prm: FieldParams, heading: bool = False, n_g: int = 0,
              dtype: torch.dtype = torch.float64, device=None) -> FieldMemory:
        """A cleared memory: every synapse 0. n_g > 0: with the stored grid codes of jump_decode "stored"."""
        z = lambda *shape: torch.zeros(batch, n_a, *shape, dtype=dtype, device=device)
        return cls(prm=prm, K_x=z(n_s), rho=z(), V_in=z(2) if heading else None, V_out=z(2) if heading else None,
                   V_g=z(n_g) if n_g > 0 else None)

    @property
    def batch(self) -> int:
        return self.K_x.shape[0]

    @property
    def n_a(self) -> int:
        return self.K_x.shape[1]

    @property
    def heading(self) -> bool:
        return self.V_in is not None

    @property
    def n_bound(self) -> torch.Tensor:
        """(B,) cells that hold something (rho > 0)."""
        return (self.rho > 0).sum(dim=1)

    def tensors(self) -> dict[str, torch.Tensor]:
        """Every stored tensor by name (for comparisons)."""
        out = {"K_x": self.K_x, "rho": self.rho}
        if self.heading:
            out.update(V_in=self.V_in, V_out=self.V_out)
        if self.V_g is not None:
            out["V_g"] = self.V_g
        return out

    def _replace(self, **changes) -> FieldMemory:
        fields = {"prm": self.prm, "K_x": self.K_x, "rho": self.rho, "V_in": self.V_in, "V_out": self.V_out,
                  "V_g": self.V_g}
        fields.update(changes)
        return FieldMemory(**fields)

    def expand(self, batch: int) -> FieldMemory:
        """Views with batch size `batch` of a batch-1 memory (no copy), e.g. one study phase, many queries."""
        if self.batch != 1:
            raise ValueError(f"only a batch-1 memory can be expanded, got batch {self.batch}")
        ex = lambda a: None if a is None else a.expand(batch, *a.shape[1:])
        return self._replace(K_x=ex(self.K_x), rho=ex(self.rho), V_in=ex(self.V_in), V_out=ex(self.V_out),
                             V_g=ex(self.V_g))

    # --- read by position ------------------------------------------------------

    def read(self, h: torch.Tensor, x: torch.Tensor | None = None) -> FieldRead:
        """The readouts at CA1 activity h (B, N_a); x (B, N_s): the comparison target of the mismatch n."""
        prm = self.prm
        idx, k = active_cells(h, prm.eps)
        x_hat = _project(self.K_x, idx, k)
        s = _norm(x_hat, prm.eps)
        b = prm.gate(s)
        scale = (b / (s + prm.eps)).unsqueeze(-1)
        n = None
        if x is not None:
            n = 1.0 - b * (x_hat * x).sum(dim=-1) / (s * _norm(x, prm.eps) + prm.eps)
        v_in = scale * _project(self.V_in, idx, k) if self.heading else None
        v_out = scale * _project(self.V_out, idx, k) if self.heading else None
        return FieldRead(x_hat=x_hat, s=s, b=b, x_rec=scale * x_hat, blank=1.0 - b, n=n, v_in=v_in, v_out=v_out)

    # --- writes ----------------------------------------------------------------

    def write(self, h: torch.Tensor, x: torch.Tensor, mask: torch.Tensor | None = None,
              v_in: torch.Tensor | None = None, g: torch.Tensor | None = None) -> tuple[FieldMemory, torch.Tensor]:
        """One write of content x (B, N_s) at CA1 activity h where mask (B,) is True (None: everywhere).

        v_in (B, 2): a percept write; where it creates a memory the entry heading v_in is written too (pass zeros for
        "no real move"). None (PFC's write): the headings are not touched. g (B, N_g): the grid state of the place,
        stored where a memory is created (needed with jump_decode "stored" only).

        Returns the new memory and created (B,) bool: this write made a new memory (the place read s <= tau_write
        before it). Where no batch element changes anything the same FieldMemory object is returned.
        """
        prm, B = self.prm, self.batch
        mask = torch.ones(B, dtype=torch.bool, device=self.K_x.device) if mask is None else mask.bool()
        none = torch.zeros(B, dtype=torch.bool, device=self.K_x.device)
        if not bool(mask.any()):
            return self, none
        idx, k = active_cells(h, prm.eps)
        pre = _project(self.K_x, idx, k)                               # what this place reads before the write
        e = x - pre
        with torch.no_grad():   # the two decisions are hard
            s = _norm(pre, prm.eps)
            writes = mask & (torch.linalg.vector_norm(e, dim=-1) > prm.skip_eps)
            created = writes & (s <= prm.tau_write)
        if not bool(writes.any()):
            return self, none
        K_x = _add_outer(self.K_x, idx, k, e, writes)
        touched = writes.unsqueeze(-1) & (k != 0)                      # the cells whose synapses changed
        rho_new = torch.linalg.vector_norm(_rows(K_x, idx), dim=-1)
        changes = {"K_x": K_x, "rho": self.rho.scatter(1, idx, torch.where(touched, rho_new,
                                                                           torch.gather(self.rho, 1, idx)))}
        if bool(created.any()):
            if self.heading and v_in is not None:
                v = v_in.to(self.V_in.dtype)
                changes["V_in"] = _add_outer(self.V_in, idx, k, v - _project(self.V_in, idx, k), created)
            if self.V_g is not None:
                if g is None:
                    raise ValueError("jump_decode 'stored' needs the grid state g of the place at a write")
                changes["V_g"] = _add_outer(self.V_g, idx, k, g - _project(self.V_g, idx, k), created)
        return self._replace(**changes), created

    def write_out(self, h: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> FieldMemory:
        """V_out <- V_out + (v - V_out k) k^T at CA1 activity h where mask (B,) is True: the departure heading v
        (B, 2) of the memory created at h by the previous step's percept write."""
        if not self.heading:
            raise RuntimeError("this memory stores no headings")
        where = torch.ones(self.batch, dtype=torch.bool, device=self.K_x.device) if mask is None else mask.bool()
        if not bool(where.any()):
            return self
        idx, k = active_cells(h, self.prm.eps)
        e = v.to(self.V_out.dtype) - _project(self.V_out, idx, k)
        return self._replace(V_out=_add_outer(self.V_out, idx, k, e, where))

    # --- query by content ------------------------------------------------------

    def recall(self, x: torch.Tensor) -> torch.Tensor:
        """The activity a (B, N_a + 1) of the query by content x (B, N_s); a[:, 0] is the null slot ("not found").
        Cells that hold nothing (rho = 0) get exactly 0."""
        prm, B = self.prm, self.batch
        null = torch.full((B, 1), prm.beta_x * prm.tau_x, dtype=self.K_x.dtype, device=self.K_x.device)
        with torch.no_grad():
            m = int(self.n_bound.max())
        if m == 0:
            a = torch.softmax(null, dim=1)                             # 1: nothing is stored anywhere
            return torch.cat([a, a.new_zeros(B, self.n_a)], dim=1)
        rho, idx = torch.topk(self.rho, m, dim=1)                      # the bound cells (padded with unbound ones)
        bound = rho > 0
        dot = torch.matmul(_rows(self.K_x, idx), x.unsqueeze(-1)).squeeze(-1)
        d = dot / (rho * _norm(x, prm.eps).unsqueeze(-1) + prm.eps)
        logit = prm.beta_x * d + torch.log(torch.where(bound, rho, torch.ones_like(rho)))
        logit = torch.where(bound, logit, torch.full_like(logit, float("-inf")))
        a = torch.softmax(torch.cat([null, logit], dim=1), dim=1)      # (B, m + 1)
        return torch.cat([a[:, :1], a.new_zeros(B, self.n_a).scatter(1, idx, a[:, 1:])], dim=1)

    def read_g(self, a: torch.Tensor, W_gh: torch.Tensor | None = None) -> torch.Tensor:
        """The grid input of a recalled activity a (B, N_a + 1), (B, N_g); the null slot contributes nothing here.
        With stored grid codes (jump_decode "stored"): sum_i a_i V_g[i]; else W_gh a, W_gh (N_g, N_a) fixed."""
        if self.V_g is not None:
            return torch.matmul(a[:, 1:].unsqueeze(1), self.V_g).squeeze(1)
        if W_gh is None:
            raise ValueError("jump_decode 'centres' needs the fixed weights W_gh")
        return a[:, 1:] @ W_gh.T


def _env_ids(env: torch.Tensor | None, batch: int) -> list[int]:
    if env is None:
        return [0] * batch
    return [int(e) for e in env.reshape(-1).tolist()]


@dataclass(frozen=True)
class PathsFieldMemory:
    """Orthogonal per-environment CA1 pathway control (context = "paths", model spec v3.5 section 2.5).

    Each discrete environment id encountered by an episode lazily gets its own isolated FieldMemory / RLSFieldMemory
    pathway slot, so arbitrary discrete environment ids (e.g. 0..15 train, 16..31 test) are supported without
    pre-allocating unused pathways. Pathways do not interfere and do not carry over across environments.
    """

    empty_mem: FieldMemory
    mems: tuple
    env_slots: tuple[dict[int, int], ...]

    @classmethod
    def empty(cls, empty_mem) -> PathsFieldMemory:
        return cls(empty_mem=empty_mem, mems=(), env_slots=tuple({} for _ in range(empty_mem.batch)))

    @property
    def batch(self) -> int:
        return self.empty_mem.batch

    @property
    def n_a(self) -> int:
        return self.empty_mem.n_a

    @property
    def heading(self) -> bool:
        return self.empty_mem.heading

    def expand(self, batch: int) -> PathsFieldMemory:
        if self.batch != 1:
            raise ValueError(f"only a batch-1 memory can be expanded, got batch {self.batch}")
        return PathsFieldMemory(
            empty_mem=self.empty_mem.expand(batch),
            mems=tuple(m.expand(batch) for m in self.mems),
            env_slots=tuple(dict(self.env_slots[0]) for _ in range(batch)),
        )

    def _slots_of(self, env: torch.Tensor | None) -> list[int]:
        return [self.env_slots[b].get(e, -1) for b, e in enumerate(_env_ids(env, self.batch))]

    def read(self, h: torch.Tensor, x: torch.Tensor | None = None, env: torch.Tensor | None = None) -> FieldRead:
        slots = self._slots_of(env)
        uniq = sorted(set(slots))
        if len(uniq) == 1:
            s = uniq[0]
            return self.empty_mem.read(h, x) if s < 0 else self.mems[s].read(h, x)
        dev = h.device
        slot_t = torch.tensor(slots, dtype=torch.long, device=dev)
        out = self.empty_mem.read(h, x)
        x_hat, s_val, b_val, x_rec, blank, n_val = out.x_hat, out.s, out.b, out.x_rec, out.blank, out.n
        v_in, v_out, nu = out.v_in, out.v_out, out.nu
        for s in uniq:
            if s < 0:
                continue
            rd = self.mems[s].read(h, x)
            m1 = slot_t == s
            m2 = m1.unsqueeze(-1)
            x_hat = torch.where(m2, rd.x_hat, x_hat)
            s_val = torch.where(m1, rd.s, s_val)
            b_val = torch.where(m1, rd.b, b_val)
            x_rec = torch.where(m2, rd.x_rec, x_rec)
            blank = torch.where(m1, rd.blank, blank)
            if n_val is not None and rd.n is not None:
                n_val = torch.where(m1, rd.n, n_val)
            if v_in is not None and rd.v_in is not None:
                v_in = torch.where(m2, rd.v_in, v_in)
            if v_out is not None and rd.v_out is not None:
                v_out = torch.where(m2, rd.v_out, v_out)
            if nu is not None and rd.nu is not None:
                nu = torch.where(m1, rd.nu, nu)
        return FieldRead(x_hat=x_hat, s=s_val, b=b_val, x_rec=x_rec, blank=blank, n=n_val, v_in=v_in, v_out=v_out,
                         nu=nu)

    def write(self, h: torch.Tensor, x: torch.Tensor, mask: torch.Tensor | None = None,
              v_in: torch.Tensor | None = None, g: torch.Tensor | None = None,
              env: torch.Tensor | None = None, rls: bool = False):
        B, dev = self.batch, h.device
        mask = torch.ones(B, dtype=torch.bool, device=dev) if mask is None else mask.bool()
        if not bool(mask.any()):
            none = torch.zeros(B, dtype=torch.bool, device=dev)
            if rls:
                return self, none, torch.full((B,), -1, dtype=torch.long, device=dev)
            return self, none
        envs = _env_ids(env, B)
        mems = list(self.mems)
        env_slots = [dict(d) for d in self.env_slots]
        write_rows = mask.detach().cpu().tolist()
        row_slots = [-1] * B
        for b, do_w in enumerate(write_rows):
            if not do_w:
                continue
            e = envs[b]
            s = env_slots[b].get(e)
            if s is None:
                s = len(env_slots[b])
                env_slots[b][e] = s
                if s >= len(mems):
                    mems.append(self.empty_mem)
            row_slots[b] = s
        slot_t = torch.tensor(row_slots, dtype=torch.long, device=dev)
        created = torch.zeros(B, dtype=torch.bool, device=dev)
        new_cell = torch.full((B,), -1, dtype=torch.long, device=dev) if rls else None
        for s in sorted({v for v in row_slots if v >= 0}):
            sub_mask = mask & (slot_t == s)
            if rls:
                mems[s], cr, nc = mems[s].write(h, x, sub_mask, v_in=v_in, g=g)
                created = created | cr
                new_cell = torch.where(sub_mask, nc, new_cell)
            else:
                mems[s], cr = mems[s].write(h, x, sub_mask, v_in=v_in, g=g)
                created = created | cr
        new_mem = PathsFieldMemory(empty_mem=self.empty_mem, mems=tuple(mems), env_slots=tuple(env_slots))
        return (new_mem, created, new_cell) if rls else (new_mem, created)

    def write_out(self, h: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None,
                  env: torch.Tensor | None = None) -> PathsFieldMemory:
        B, dev = self.batch, h.device
        mask = torch.ones(B, dtype=torch.bool, device=dev) if mask is None else mask.bool()
        if not bool(mask.any()):
            return self
        slots = self._slots_of(env)
        slot_t = torch.tensor(slots, dtype=torch.long, device=dev)
        mems = list(self.mems)
        for s in sorted({v for v in slots if v >= 0}):
            sub_mask = mask & (slot_t == s)
            if bool(sub_mask.any()):
                mems[s] = mems[s].write_out(h, v, sub_mask)
        return PathsFieldMemory(empty_mem=self.empty_mem, mems=tuple(mems), env_slots=self.env_slots)

    def set_out_target(self, key_idx: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None,
                       env: torch.Tensor | None = None) -> PathsFieldMemory:
        B, dev = self.batch, key_idx.device
        mask = torch.ones(B, dtype=torch.bool, device=dev) if mask is None else mask.bool()
        if not bool(mask.any()):
            return self
        slots = self._slots_of(env)
        slot_t = torch.tensor(slots, dtype=torch.long, device=dev)
        mems = list(self.mems)
        for s in sorted({v for v in slots if v >= 0}):
            sub_mask = mask & (slot_t == s)
            if bool(sub_mask.any()):
                mems[s] = mems[s].set_out_target(key_idx, v, sub_mask)
        return PathsFieldMemory(empty_mem=self.empty_mem, mems=tuple(mems), env_slots=self.env_slots)

    def recall(self, x: torch.Tensor, mode: str | None = None, env: torch.Tensor | None = None,
               gain: torch.Tensor | None = None, ca3_nbr: torch.Tensor | None = None) -> torch.Tensor:
        def _call(m):
            if mode is None:
                return m.recall(x)
            return m.recall(x, mode=mode, gain=gain, ca3_nbr=ca3_nbr)

        slots = self._slots_of(env)
        uniq = sorted(set(slots))
        if len(uniq) == 1:
            s = uniq[0]
            return _call(self.empty_mem) if s < 0 else _call(self.mems[s])
        slot_t = torch.tensor(slots, dtype=torch.long, device=x.device)
        out = _call(self.empty_mem)
        for s in uniq:
            if s < 0:
                continue
            out = torch.where((slot_t == s).unsqueeze(-1), _call(self.mems[s]), out)
        return out

    def read_g(self, a: torch.Tensor, W_gh: torch.Tensor | None = None, gain: torch.Tensor | None = None,
               env: torch.Tensor | None = None) -> torch.Tensor:
        def _call(m):
            return m.read_g(a, W_gh) if gain is None else m.read_g(a, W_gh, gain=gain)

        slots = self._slots_of(env)
        uniq = sorted(set(slots))
        if len(uniq) == 1:
            s = uniq[0]
            return _call(self.empty_mem) if s < 0 else _call(self.mems[s])
        slot_t = torch.tensor(slots, dtype=torch.long, device=a.device)
        out = _call(self.empty_mem)
        for s in uniq:
            if s < 0:
                continue
            out = torch.where((slot_t == s).unsqueeze(-1), _call(self.mems[s]), out)
        return out
