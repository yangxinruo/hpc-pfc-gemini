"""CA1 slot layer: a key-value memory with one cell per binding (model spec v3.1 section 4.4; headings: v3.3 section 5).

Each of the N_a cells has two input pathways and its output synapses, all written in one shot and cleared per episode:

    K_h[j]   CA3 -> CA1, proximal:  h / |h| of the place it was allocated at              (position pathway)
    K_x[j]   EC3 -> CA1, distal:    the content x; the same tensor is V_x[j], CA1 -> EC deep layer (content pathway)
    V_g[j]   CA1 -> MEC:            the grid state g of that place (the jump target)
    V_in[j], V_out[j]  (heading):   the heading the place was entered with and left with, 2-D vectors (v3.3)
    used[j]                         the cell holds a binding

One activation rule (G1). With p_j = cos(K_h[j], h) and d_j = cos(K_x[j], x), cos(a, b) = a . b / (|a| |b| + eps):

    u_j = m_p p_j + m_d d_j,     a = softmax(beta [tau, u_1 .. u_Na]),     unused cells at -inf

a[0] is the null slot ("CA1 does not fire"); it has no output. The three queries are three settings of the gains:

    query      (m_p, m_d)    beta     null score tau    used for
    position   (1, 0)        beta_h   tau_h             x_rec, the blank a_0, the mismatch n, the headings
    content    (lambda, 1)   beta_x   tau_x             the jump target
    conj       (1, 1)        beta_h   1 + tau_h         "is this content stored at this place" (checks; hard in write)

Readouts from an activity a:  read_x = sum_j a_j V_x[j],  read_g = sum_j a_j V_g[j],  read_heading,
mismatch(a, x) = 1 - sum_j a_j d_j.

Write (G2), a hard decision per batch element from CA1's own two pathways, over the used cells:
    max_j (p_j + d_j) > 1 + tau_w        this content is already stored here: nothing is written
    else, j* = argmax_j p_j:
        p_j* >  tau_w                    mismatch: overwrite the content of cell j*, K_x[j*] = V_x[j*] <- x
        p_j* <= tau_w (or no used cell)  blank: allocate the next unused cell (sequential), all its synapses at once
A newly allocated cell also gets V_in <- v_in and V_out <- 0; set_out writes V_out later (the step after).

Batched (batch on axis 0), float64 by default, nothing is modified in place: a write returns a new SlotMemory, or the
same object when no batch element writes. The decisions are not differentiable; the written values are ordinary
tensors (the caller detaches them unless ModelConfig.write_grad).

Keys are stored sparsely (v3.2 spec 4.1): K_h[j] as the indices and values of its at most `key_nnz` non-zero entries,
so a write copies N_a x key_nnz numbers and not N_a x N_h. key_nnz = 0 stores dense keys. A key with more non-zeros
than key_nnz raises (it is never truncated).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

QUERIES = ("position", "content", "conj")


@dataclass(frozen=True)
class SlotParams:
    """Constants of the slot layer (ModelConfig's slot_* fields)."""

    beta_h: float
    tau_h: float
    beta_x: float
    tau_x: float
    tau_write: float
    eps: float = 1e-12

    @classmethod
    def from_config(cls, cfg) -> SlotParams:
        return cls(float(cfg.slot_beta_h), float(cfg.slot_tau_h), float(cfg.slot_beta_x), float(cfg.slot_tau_x),
                   float(cfg.tau_write))

    def gain_and_null(self, query: str) -> tuple[float, float]:
        """(beta, null score) of a query (the table of spec 4.4.2)."""
        if query == "position":
            return self.beta_h, self.tau_h
        if query == "content":
            return self.beta_x, self.tau_x
        if query == "conj":
            return self.beta_h, 1.0 + self.tau_h
        raise ValueError(f"unknown query {query!r}; expected one of {QUERIES}")


def _norm(v: torch.Tensor, eps: float) -> torch.Tensor:
    """|v| over the last axis as sqrt(sum v^2 + eps^2): the plain norm to rounding for any v that is not ~0, and a
    finite (zero) gradient at v = 0 (h is exactly 0 where no CA3 cell fires, e.g. on a soft mixture of grid states)."""
    return torch.sqrt((v * v).sum(dim=-1) + eps * eps)


def _set_row(T: torch.Tensor, j: torch.Tensor, row: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
    """T (B, N_a, ...) with row j[b] of batch element b replaced by row[b] where `where` (B,) is True (out of place)."""
    sel = nn.functional.one_hot(j.clamp(min=0), T.shape[1]).bool() & where.unsqueeze(-1)       # (B, N_a)
    if T.dim() == 2:
        return torch.where(sel, row.unsqueeze(-1), T)
    return torch.where(sel.unsqueeze(-1), row.unsqueeze(1), T)


@dataclass(frozen=True)
class SlotMemory:
    """The fast synapses of the CA1 cells of a batch of episodes."""

    prm: SlotParams
    n_h: int
    K_val: torch.Tensor                 # (B, N_a, key_nnz) values of K_h's non-zeros; dense keys: (B, N_a, N_h)
    K_idx: torch.Tensor | None          # (B, N_a, key_nnz) long, their CA3 indices; None: dense keys
    K_x: torch.Tensor                   # (B, N_a, N_s); also V_x
    V_g: torch.Tensor                   # (B, N_a, N_g)
    used: torch.Tensor                  # (B, N_a) bool
    V_in: torch.Tensor | None = None    # (B, N_a, 2) entry heading; None: headings off
    V_out: torch.Tensor | None = None   # (B, N_a, 2) departure heading

    # --- construction ----------------------------------------------------------

    @classmethod
    def empty(cls, batch: int, n_a: int, n_h: int, n_s: int, n_g: int, prm: SlotParams, key_nnz: int = 0,
              heading: bool = False, dtype: torch.dtype = torch.float64, device=None) -> SlotMemory:
        """A cleared memory: every synapse 0, no cell used."""
        z = lambda *shape: torch.zeros(batch, n_a, *shape, dtype=dtype, device=device)
        sparse = 0 < key_nnz < n_h
        return cls(prm=prm, n_h=n_h, K_val=z(key_nnz if sparse else n_h),
                   K_idx=torch.zeros(batch, n_a, key_nnz, dtype=torch.long, device=device) if sparse else None,
                   K_x=z(n_s), V_g=z(n_g), used=torch.zeros(batch, n_a, dtype=torch.bool, device=device),
                   V_in=z(2) if heading else None, V_out=z(2) if heading else None)

    @property
    def batch(self) -> int:
        return self.used.shape[0]

    @property
    def n_a(self) -> int:
        return self.used.shape[1]

    @property
    def heading(self) -> bool:
        return self.V_in is not None

    @property
    def n_used(self) -> torch.Tensor:
        """(B,) cells in use; with sequential allocation also the index of the next unused cell."""
        return self.used.sum(dim=1)

    def tensors(self) -> dict[str, torch.Tensor]:
        """Every stored tensor by name (for comparisons)."""
        out = {"K_val": self.K_val, "K_x": self.K_x, "V_g": self.V_g, "used": self.used}
        if self.K_idx is not None:
            out["K_idx"] = self.K_idx
        if self.heading:
            out.update(V_in=self.V_in, V_out=self.V_out)
        return out

    def _replace(self, **changes) -> SlotMemory:
        fields = {"prm": self.prm, "n_h": self.n_h, "K_val": self.K_val, "K_idx": self.K_idx, "K_x": self.K_x,
                  "V_g": self.V_g, "used": self.used, "V_in": self.V_in, "V_out": self.V_out}
        fields.update(changes)
        return SlotMemory(**fields)

    def expand(self, batch: int) -> SlotMemory:
        """Views with batch size `batch` of a batch-1 memory (no copy), e.g. one study phase, many queries."""
        if self.batch != 1:
            raise ValueError(f"only a batch-1 memory can be expanded, got batch {self.batch}")
        ex = lambda a: None if a is None else a.expand(batch, *a.shape[1:])
        return self._replace(K_val=ex(self.K_val), K_idx=ex(self.K_idx), K_x=ex(self.K_x), V_g=ex(self.V_g),
                             used=ex(self.used), V_in=ex(self.V_in), V_out=ex(self.V_out))

    def keys_dense(self) -> torch.Tensor:
        """K_h as a dense (B, N_a, N_h) tensor (evaluation and tests)."""
        if self.K_idx is None:
            return self.K_val
        out = torch.zeros(self.batch, self.n_a, self.n_h, dtype=self.K_val.dtype, device=self.K_val.device)
        return out.scatter_add(2, self.K_idx, self.K_val)

    # --- the two pathways ------------------------------------------------------

    def position_match(self, h: torch.Tensor) -> torch.Tensor:
        """p_j = cos(K_h[j], h), (B, N_a); 0 on unused cells (their key is 0)."""
        if self.K_idx is None:
            dot = torch.matmul(self.K_val, h.unsqueeze(-1)).squeeze(-1)
        else:
            picked = torch.gather(h.unsqueeze(1).expand(-1, self.n_a, -1), 2, self.K_idx)        # h at the key's cells
            dot = (self.K_val * picked).sum(dim=-1)
        eps = self.prm.eps
        return dot / (_norm(self.K_val, eps) * _norm(h, eps).unsqueeze(-1) + eps)

    def content_match(self, x: torch.Tensor) -> torch.Tensor:
        """d_j = cos(K_x[j], x), (B, N_a); 0 on unused cells."""
        dot = torch.matmul(self.K_x, x.unsqueeze(-1)).squeeze(-1)
        eps = self.prm.eps
        return dot / (_norm(self.K_x, eps) * _norm(x, eps).unsqueeze(-1) + eps)

    # --- reads -----------------------------------------------------------------

    def attend(self, h: torch.Tensor | None, x: torch.Tensor | None, gains: tuple[float, float] = (1.0, 0.0),
               query: str | None = None) -> torch.Tensor:
        """The activity a (B, N_a + 1) of the one activation rule; a[:, 0] is the null slot.

        gains = (m_p, m_d). query names the row of the table that sets beta and the null score; by default it follows
        from the gains: m_d = 0 -> "position", gains (1, 1) -> "conj", otherwise "content". A pathway with gain 0 is
        not evaluated (its input may be None).
        """
        m_p, m_d = float(gains[0]), float(gains[1])
        if query is None:
            query = "position" if m_d == 0 else ("conj" if (m_p, m_d) == (1.0, 1.0) else "content")
        beta, tau = self.prm.gain_and_null(query)
        u = 0.0
        if m_p != 0:
            u = u + m_p * self.position_match(h)
        if m_d != 0:
            u = u + m_d * self.content_match(x)
        if not torch.is_tensor(u):
            raise ValueError("both gains are 0")
        logits = torch.where(self.used, beta * u, torch.full_like(u, float("-inf")))
        null = torch.full_like(logits[:, :1], beta * tau)
        return torch.softmax(torch.cat([null, logits], dim=1), dim=1)

    def read_x(self, a: torch.Tensor) -> torch.Tensor:
        """x_rec = sum_j a_j V_x[j], (B, N_s)."""
        return torch.matmul(a[:, 1:].unsqueeze(1), self.K_x).squeeze(1)

    def read_g(self, a: torch.Tensor) -> torch.Tensor:
        """sum_j a_j V_g[j], (B, N_g); the null slot contributes nothing here."""
        return torch.matmul(a[:, 1:].unsqueeze(1), self.V_g).squeeze(1)

    def read_heading(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """v_in = sum_j a_j V_in[j] and v_out = sum_j a_j V_out[j], each (B, 2)."""
        if not self.heading:
            raise RuntimeError("this memory stores no headings")
        w = a[:, 1:].unsqueeze(1)
        return torch.matmul(w, self.V_in).squeeze(1), torch.matmul(w, self.V_out).squeeze(1)

    def mismatch(self, a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """n = 1 - sum_j a_j d_j (B,): the cells picked by the position pathway, compared with the content x."""
        return 1.0 - (a[:, 1:] * self.content_match(x)).sum(dim=1)

    # --- writes ----------------------------------------------------------------

    def _sparse_key(self, h: torch.Tensor, where: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """h / |h| as (values, indices) of its key_nnz largest entries (dense keys: (h / |h|, None))."""
        key = h / _norm(h, self.prm.eps).unsqueeze(-1)
        if self.K_idx is None:
            return key, None
        k = self.K_idx.shape[-1]
        nnz = (key[where] != 0).sum(dim=-1)
        if nnz.numel() and int(nnz.max()) > k:
            raise RuntimeError(f"a key has {int(nnz.max())} non-zero entries, more than slot_key_nnz = {k}; "
                               "raise slot_key_nnz or use dense keys (0)")
        vals, idx = torch.topk(key, k, dim=-1)
        return vals, idx

    def write(self, h: torch.Tensor, g: torch.Tensor, x: torch.Tensor, mask: torch.Tensor | None = None,
              v_in: torch.Tensor | None = None) -> tuple[SlotMemory, torch.Tensor]:
        """One write of content x (B, N_s) at the place (h, g) where mask (B,) is True (None: everywhere).

        Returns the new memory and new_cell (B,) long: the index of the cell this write allocated, -1 where it did not
        allocate (no write, content already stored, or an overwrite). Where nothing changes for any batch element the
        same SlotMemory object is returned.
        """
        B, prm = self.batch, self.prm
        mask = torch.ones(B, dtype=torch.bool, device=self.used.device) if mask is None else mask.bool()
        none = torch.full((B,), -1, dtype=torch.long, device=self.used.device)
        if not bool(mask.any()):
            return self, none
        with torch.no_grad():   # the decision: hard, from CA1's own two pathways
            neg = torch.full((B, self.n_a), float("-inf"), dtype=h.dtype, device=h.device)
            p = torch.where(self.used, self.position_match(h.detach()), neg)
            d = torch.where(self.used, self.content_match(x.detach()), neg)
            any_used = self.used.any(dim=1)
            stored = any_used & ((p + d).max(dim=1).values > 1.0 + prm.tau_write)
            rho, j_pos = p.max(dim=1)
            hit = any_used & (rho > prm.tau_write)
            overwrite = mask & ~stored & hit
            allocate = mask & ~stored & ~hit
            j_new = self.n_used
        if bool((allocate & (j_new >= self.n_a)).any()):
            raise RuntimeError(f"out of CA1 cells: all {self.n_a} are in use (slot_full = 'error')")
        if not bool((overwrite | allocate).any()):
            return self, none
        j = torch.where(allocate, j_new, j_pos)
        K_x = _set_row(self.K_x, j, x, overwrite | allocate)
        if not bool(allocate.any()):
            return self._replace(K_x=K_x), none
        vals, idx = self._sparse_key(h, allocate)
        changes = {"K_x": K_x, "K_val": _set_row(self.K_val, j, vals, allocate),
                   "V_g": _set_row(self.V_g, j, g, allocate),
                   "used": _set_row(self.used, j, torch.ones_like(allocate), allocate)}
        if idx is not None:
            changes["K_idx"] = _set_row(self.K_idx, j, idx, allocate)
        if self.heading:
            v = torch.zeros(B, 2, dtype=self.V_in.dtype, device=self.V_in.device) if v_in is None else v_in
            changes["V_in"] = _set_row(self.V_in, j, v.to(self.V_in.dtype), allocate)
            changes["V_out"] = _set_row(self.V_out, j, torch.zeros_like(v, dtype=self.V_out.dtype), allocate)
        return self._replace(**changes), torch.where(allocate, j_new, none)

    def set_out(self, cell: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> SlotMemory:
        """V_out[cell[b]] <- v[b] (B, 2) where mask (B,) is True and cell[b] >= 0: the departure heading of the cell
        allocated by the previous step's percept write."""
        if not self.heading:
            raise RuntimeError("this memory stores no headings")
        where = cell >= 0 if mask is None else (mask.bool() & (cell >= 0))
        if not bool(where.any()):
            return self
        return self._replace(V_out=_set_row(self.V_out, cell, v.to(self.V_out.dtype), where))
