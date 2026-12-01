"""Dual-form RLS CA1 fields memory (model spec v3.5 sections 2.6 - 2.8; ModelConfig.field_write = "rls").

In weight form the fast synapses are the minimum-norm exact linear map from stored unit-norm CA1 patterns
K = [k_1, ..., k_M] (N_a x M) to targets Y = [y_1, ..., y_M] (d x M):

    [W; V_in; V_out] = Y K^+  ~=  Y (K^T K + lam I)^{-1} K^T

with lam = rls_ridge (default 1e-10, for numerical stability). Maintaining the dense N_a x N_a projection matrix P
per batch element is prohibitive at N_a = 9248, so this module stores the equivalent dual representation:

    key_idx, key_val  (B, M, S) sparse stored keys (only the ~12 R active CA1 cells per key)
    Y_x               (B, M, N_s) content targets
    Y_in, Y_out       (B, M, 2) entry and departure heading targets (when heading = True)
    Y_g               (B, M, N_g) grid targets (when jump_decode in ("stored", "stored_rls"))
    K_gram            (B, M, M) exact Gram matrix K^T K (0 on unused rows/cols)
    G_inv             (B, M, M) (K^T K + lam I)^{-1} (identity on unused diagonal, 0 off-diagonal)
    n_keys            (B,) number of stored keys per batch element (<= M)

A write at CA1 activity `a` (normalized to unit key `k = unit(a)`) follows the three cases of spec 2.6.3:
    1. Content match: |x - W k| <= skip_eps  -> no-op (same object returned when no batch row writes).
    2. Novel key:     nu = 1 - k_s^T G^{-1} k_s >= tau_nu  -> append (k, [x, v_in, 0]).
    3. Overwrite:     nu < tau_nu  -> replace the closest stored key j* = argmax_m (k . k_m) and its content x,
                      leaving its headings (and stored g) unchanged.

All operations are out-of-place and batched on axis 0. Reads and content queries preserve exact autograd with
respect to their query inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from hpcpfc_lab.model.ca1_fields import FieldParams, FieldRead, _norm, active_cells


@dataclass(frozen=True)
class RLSFieldParams:
    """Parameters of the dual-form RLS fields layer."""

    field: FieldParams
    tau_nu: float = 0.2
    ridge: float = 1e-10
    ca1_copies: int = 1
    content_query_gain: str = "off"
    content_query_gain_beta: float = 30.0

    @classmethod
    def from_config(cls, cfg) -> RLSFieldParams:
        return cls(
            field=FieldParams.from_config(cfg),
            tau_nu=float(cfg.rls_novelty_tau),
            ridge=float(cfg.rls_ridge),
            ca1_copies=int(cfg.ca1_copies),
            content_query_gain=str(cfg.content_query_gain),
            content_query_gain_beta=float(cfg.content_query_gain_beta),
        )


def _invert_gram(K_gram: torch.Tensor, n_keys: torch.Tensor, ridge: float) -> torch.Tensor:
    """(K^T K + ridge I)^{-1} on used slots [0, n_keys[b]), identity on unused slots [n_keys[b], M)."""
    B, M, _ = K_gram.shape
    if M == 0:
        return K_gram.clone()
    idx = torch.arange(M, device=K_gram.device).unsqueeze(0)
    used = idx < n_keys.unsqueeze(1)                                       # (B, M)
    mask2d = used.unsqueeze(2) & used.unsqueeze(1)
    G = torch.where(mask2d, K_gram, torch.zeros_like(K_gram))
    diag = torch.where(used, torch.full_like(G[:, :, 0], ridge), torch.ones_like(G[:, :, 0]))
    G = G + torch.diag_embed(diag)
    return torch.linalg.inv(G)


def _pad_sparse(idx: torch.Tensor, val: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad the last axis of sparse key tensors (..., S) to `width` with zeros."""
    cur = idx.shape[-1]
    if cur >= width:
        return idx, val
    pad = width - cur
    z_idx = torch.zeros(*idx.shape[:-1], pad, dtype=idx.dtype, device=idx.device)
    z_val = torch.zeros(*val.shape[:-1], pad, dtype=val.dtype, device=val.device)
    return torch.cat([idx, z_idx], dim=-1), torch.cat([val, z_val], dim=-1)


@dataclass(frozen=True)
class RLSFieldMemory:
    """Dual-form RLS memory for a batch of episodes."""

    prm: RLSFieldParams
    n_a: int
    n_s: int
    key_idx: torch.Tensor                  # (B, M, S) long
    key_val: torch.Tensor                  # (B, M, S) float
    Y_x: torch.Tensor                      # (B, M, N_s)
    K_gram: torch.Tensor                   # (B, M, M)
    G_inv: torch.Tensor                    # (B, M, M)
    n_keys: torch.Tensor                   # (B,) long
    Y_in: torch.Tensor | None = None       # (B, M, 2)
    Y_out: torch.Tensor | None = None      # (B, M, 2)
    Y_g: torch.Tensor | None = None        # (B, M, N_g)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def empty(cls, batch: int, n_a: int, n_s: int, prm: RLSFieldParams, heading: bool = False, n_g: int = 0,
              dtype: torch.dtype = torch.float64, device=None) -> RLSFieldMemory:
        z = lambda *shape, dt=dtype: torch.zeros(batch, *shape, dtype=dt, device=device)
        return cls(
            prm=prm, n_a=n_a, n_s=n_s,
            key_idx=z(0, 1, dt=torch.long), key_val=z(0, 1),
            Y_x=z(0, n_s), K_gram=z(0, 0), G_inv=z(0, 0),
            n_keys=torch.zeros(batch, dtype=torch.long, device=device),
            Y_in=z(0, 2) if heading else None,
            Y_out=z(0, 2) if heading else None,
            Y_g=z(0, n_g) if n_g > 0 else None,
        )

    @property
    def batch(self) -> int:
        return self.Y_x.shape[0]

    @property
    def capacity(self) -> int:
        return self.Y_x.shape[1]

    @property
    def heading(self) -> bool:
        return self.Y_in is not None

    @property
    def dtype(self) -> torch.dtype:
        return self.Y_x.dtype

    @property
    def device(self) -> torch.device:
        return self.Y_x.device

    @property
    def rho(self) -> torch.Tensor:
        """(B, N_a) binding strength |W[:, j]| of every CA1 cell (computed lazily and cached)."""
        cached = self._cache.get("rho")
        if cached is None:
            cached = self._compute_rho()
            self._cache["rho"] = cached
        return cached

    @property
    def n_bound(self) -> torch.Tensor:
        """(B,) number of CA1 cells with non-zero binding strength."""
        return (self.rho > 0).sum(dim=1)

    def _replace(self, **changes) -> RLSFieldMemory:
        fields = {
            "prm": self.prm, "n_a": self.n_a, "n_s": self.n_s,
            "key_idx": self.key_idx, "key_val": self.key_val, "Y_x": self.Y_x,
            "K_gram": self.K_gram, "G_inv": self.G_inv, "n_keys": self.n_keys,
            "Y_in": self.Y_in, "Y_out": self.Y_out, "Y_g": self.Y_g,
        }
        keep_rho = (
            "key_idx" not in changes and "key_val" not in changes and "Y_x" not in changes
            and "G_inv" not in changes and "n_keys" not in changes and "rho" in self._cache
        )
        fields.update(changes)
        out = RLSFieldMemory(**fields)
        if keep_rho:
            out._cache["rho"] = self._cache["rho"]
        return out

    def expand(self, batch: int) -> RLSFieldMemory:
        """Views with batch size `batch` of a batch-1 memory (no copy)."""
        if self.batch != 1:
            raise ValueError(f"only a batch-1 memory can be expanded, got batch {self.batch}")
        ex = lambda a: None if a is None else a.expand(batch, *a.shape[1:])
        out = RLSFieldMemory(
            prm=self.prm, n_a=self.n_a, n_s=self.n_s,
            key_idx=ex(self.key_idx), key_val=ex(self.key_val), Y_x=ex(self.Y_x),
            K_gram=ex(self.K_gram), G_inv=ex(self.G_inv), n_keys=ex(self.n_keys),
            Y_in=ex(self.Y_in), Y_out=ex(self.Y_out), Y_g=ex(self.Y_g),
        )
        if "rho" in self._cache:
            out._cache["rho"] = self._cache["rho"].expand(batch, -1)
        return out

    def tensors(self) -> dict[str, torch.Tensor]:
        out = {
            "key_idx": self.key_idx, "key_val": self.key_val, "Y_x": self.Y_x,
            "K_gram": self.K_gram, "G_inv": self.G_inv, "n_keys": self.n_keys,
        }
        if self.heading:
            out.update(Y_in=self.Y_in, Y_out=self.Y_out)
        if self.Y_g is not None:
            out["Y_g"] = self.Y_g
        return out

    # --- core dual-form algebra ------------------------------------------------

    def _unit_key(self, a: torch.Tensor) -> torch.Tensor:
        return a / _norm(a, self.prm.field.eps).unsqueeze(-1)

    def _dots(self, k: torch.Tensor) -> torch.Tensor:
        """K^T k (B, M) for dense vector k (B, N_a). Exact and differentiable w.r.t. k."""
        B, M, S = self.key_idx.shape
        if M == 0:
            return k.new_zeros(B, 0)
        flat_idx = self.key_idx.reshape(B, M * S)
        gathered = torch.gather(k, 1, flat_idx).reshape(B, M, S)
        return (self.key_val * gathered).sum(dim=-1)

    def _weights(self, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """k_s = K^T k and dual weights w = G^{-1} k_s, both (B, M)."""
        k_s = self._dots(k)
        if self.capacity == 0:
            return k_s, k_s
        w = torch.bmm(self.G_inv, k_s.unsqueeze(-1)).squeeze(-1)
        return k_s, w

    def novelty(self, a: torch.Tensor) -> torch.Tensor:
        """Key novelty nu = 1 - k_s^T G^{-1} k_s in [0, 1], shape (B,)."""
        k = self._unit_key(a)
        if self.capacity == 0:
            return torch.ones(self.batch, dtype=a.dtype, device=a.device)
        k_s, w = self._weights(k)
        return (1.0 - (k_s * w).sum(dim=-1)).clamp(min=0.0, max=1.0)

    def dense_W(self) -> torch.Tensor:
        """Materialize weight matrix W^T (B, N_a, N_s), mainly for tests and diagnostics."""
        B, M = self.batch, self.capacity
        W_t = torch.zeros(B, self.n_a, self.n_s, dtype=self.dtype, device=self.device)
        if M == 0:
            return W_t
        B_mat = torch.bmm(self.G_inv, self.Y_x)                           # (B, M, N_s)
        S = self.key_idx.shape[2]
        flat_idx = self.key_idx.reshape(B, M * S).unsqueeze(-1).expand(-1, -1, self.n_s)
        contrib = (self.key_val.unsqueeze(-1) * B_mat.unsqueeze(2)).reshape(B, M * S, self.n_s)
        return W_t.scatter_add(1, flat_idx, contrib)

    def _compute_rho(self, chunk: int = 8) -> torch.Tensor:
        """Binding strength rho[b, j] = |W[b, :, j]| for every CA1 cell (B, N_a).

        Uses rho_j^2 = sum_{m1, m2} K[m1, j] Q[m1, m2] K[m2, j] with Q = (G^{-1} Y_x)(G^{-1} Y_x)^T,
        evaluated in small batch chunks so memory stays modest even at B = 64, N_a = 9248.
        """
        B, M, S = self.key_idx.shape
        if M == 0:
            return torch.zeros(B, self.n_a, dtype=self.dtype, device=self.device)
        B_mat = torch.bmm(self.G_inv, self.Y_x)                            # (B, M, N_s)
        Q = torch.bmm(B_mat, B_mat.transpose(1, 2))                        # (B, M, M)
        out = torch.zeros(B, self.n_a, dtype=self.dtype, device=self.device)
        for lo in range(0, B, chunk):
            hi = min(lo + chunk, B)
            cB = hi - lo
            K_full = torch.zeros(cB, M, self.n_a, dtype=self.dtype, device=self.device)
            K_full.scatter_add_(2, self.key_idx[lo:hi], self.key_val[lo:hi])
            rho_sq = (torch.bmm(Q[lo:hi], K_full) * K_full).sum(dim=1)     # (cB, N_a)
            out[lo:hi] = torch.sqrt(rho_sq.clamp(min=0.0))
        return out

    # --- read by position ------------------------------------------------------

    def read(self, a: torch.Tensor, x: torch.Tensor | None = None) -> FieldRead:
        """Read by position at CA1 activity `a` (B, N_a); returns raw x_hat, strength s, gate b,
        un-cleaned x_rec = b x_hat / (s + eps), blank = 1 - b, mismatch n, headings.

        Note: optional vocabulary soft cleanup (spec 2.7) is applied by step() using Cortex.cleanup()
        so blank is computed from raw s and mismatch from the cleaned direction.
        """
        fprm = self.prm.field
        k = self._unit_key(a)
        if self.capacity == 0:
            x_hat = a.new_zeros(self.batch, self.n_s)
            v_in_raw = a.new_zeros(self.batch, 2) if self.heading else None
            v_out_raw = a.new_zeros(self.batch, 2) if self.heading else None
            nu = torch.ones(self.batch, dtype=a.dtype, device=a.device)
        else:
            k_s, w = self._weights(k)                                      # (B, M)
            x_hat = torch.bmm(w.unsqueeze(1), self.Y_x).squeeze(1)
            v_in_raw = torch.bmm(w.unsqueeze(1), self.Y_in).squeeze(1) if self.heading else None
            v_out_raw = torch.bmm(w.unsqueeze(1), self.Y_out).squeeze(1) if self.heading else None
            nu = (1.0 - (k_s * w).sum(dim=-1)).clamp(min=0.0, max=1.0).detach()
        s = _norm(x_hat, fprm.eps)
        b = fprm.gate(s)
        scale = (b / (s + fprm.eps)).unsqueeze(-1)
        n = None
        if x is not None:
            n = 1.0 - b * (x_hat * x).sum(dim=-1) / (s * _norm(x, fprm.eps) + fprm.eps)
        v_in = scale * v_in_raw if self.heading else None
        v_out = scale * v_out_raw if self.heading else None
        return FieldRead(x_hat=x_hat, s=s, b=b, x_rec=scale * x_hat, blank=1.0 - b, n=n, v_in=v_in, v_out=v_out,
                         nu=nu)

    # --- writes ----------------------------------------------------------------

    def write(self, a: torch.Tensor, x: torch.Tensor, mask: torch.Tensor | None = None,
              v_in: torch.Tensor | None = None, g: torch.Tensor | None = None
              ) -> tuple[RLSFieldMemory, torch.Tensor, torch.Tensor]:
        """One RLS write of content `x` (B, N_s) at CA1 activity `a` (B, N_a) where mask (B,) is True.

        Returns (new_memory, created (B,) bool, new_key_idx (B,) long with -1 where no key was created).
        Order of the three cases (spec 2.6.3):
            1. |x - W k| <= skip_eps  -> skip
            2. nu >= tau_nu           -> create (append new key)
            3. nu < tau_nu            -> overwrite closest stored key (headings / g untouched)
        """
        fprm, B, M = self.prm.field, self.batch, self.capacity
        dev = self.device
        mask = torch.ones(B, dtype=torch.bool, device=dev) if mask is None else mask.bool()
        none_b = torch.zeros(B, dtype=torch.bool, device=dev)
        none_i = torch.full((B,), -1, dtype=torch.long, device=dev)
        if not bool(mask.any()):
            return self, none_b, none_i

        k = self._unit_key(a)
        if M == 0:
            k_s = k.new_zeros(B, 0)
            pre = k.new_zeros(B, self.n_s)
            nu = torch.ones(B, dtype=k.dtype, device=dev)
        else:
            k_s, w = self._weights(k)
            pre = torch.bmm(w.unsqueeze(1), self.Y_x).squeeze(1)
            nu = (1.0 - (k_s * w).sum(dim=-1)).clamp(min=0.0, max=1.0)

        with torch.no_grad():
            err = torch.linalg.vector_norm(x - pre, dim=-1)
            writes = mask & (err > fprm.skip_eps)
            created = writes & ((self.n_keys == 0) | (nu >= self.prm.tau_nu))
            overwritten = writes & ~created
        if not bool(writes.any()):
            return self, none_b, none_i

        if self.Y_g is not None and bool(created.any()) and g is None:
            raise ValueError("stored_rls jump_decode needs the grid state g of the place at a write")

        # Sparse representation of the incoming unit keys (only for rows that actually write)
        rows = torch.nonzero(writes, as_tuple=False).squeeze(-1)
        in_idx_w, in_val_w = active_cells(a[rows], fprm.eps)               # (n_w, S_in)
        S = max(self.key_idx.shape[2], in_idx_w.shape[1])
        key_idx, key_val = _pad_sparse(self.key_idx, self.key_val, S)
        in_idx_w, in_val_w = _pad_sparse(in_idx_w, in_val_w, S)

        # Target slot for every writing batch element
        new_n_keys = self.n_keys + created.long()
        M_new = max(M, int(new_n_keys.max()))

        # Grow tensors along M by 1 if any element needs a new column
        if M_new > M:
            grow = M_new - M
            pad_m = lambda t, dt=self.dtype: torch.cat([t, torch.zeros(B, grow, *t.shape[2:], dtype=dt, device=dev)], dim=1)
            key_idx = pad_m(key_idx, torch.long)
            key_val = pad_m(key_val)
            Y_x = pad_m(self.Y_x)
            Y_in = pad_m(self.Y_in) if self.heading else None
            Y_out = pad_m(self.Y_out) if self.heading else None
            Y_g = pad_m(self.Y_g) if self.Y_g is not None else None
            K_gram = torch.zeros(B, M_new, M_new, dtype=self.dtype, device=dev)
            if M > 0:
                K_gram[:, :M, :M] = self.K_gram
            k_s_full = torch.cat([k_s, torch.zeros(B, grow, dtype=self.dtype, device=dev)], dim=1)
        else:
            key_idx = key_idx.clone()
            key_val = key_val.clone()
            Y_x = self.Y_x.clone()
            Y_in = self.Y_in.clone() if self.heading else None
            Y_out = self.Y_out.clone() if self.heading else None
            Y_g = self.Y_g.clone() if self.Y_g is not None else None
            K_gram = self.K_gram.clone()
            k_s_full = k_s

        # Determine slot index for each batch row that writes
        slot = self.n_keys.clone()
        if bool(overwritten.any()):
            m_arange = torch.arange(M, device=dev).unsqueeze(0)
            valid = m_arange < self.n_keys.unsqueeze(1)
            masked_sim = torch.where(valid, k_s, torch.full_like(k_s, float("-inf")))
            closest = masked_sim.argmax(dim=1)
            slot = torch.where(overwritten, closest, slot)

        # Apply updates out-of-place (on the cloned buffers) for rows where writes is True
        sl = slot[rows]
        key_idx[rows, sl] = in_idx_w
        key_val[rows, sl] = in_val_w.to(self.dtype)
        Y_x[rows, sl] = x[rows].to(self.dtype)

        # Update Gram matrix row and column `sl` for writing rows
        # Note: diagonal entry is |k|^2 = (in_val^2).sum(-1) (~1.0), and off-diagonals are k_s_full
        row_dots = k_s_full[rows].clone()
        row_dots[torch.arange(len(rows), device=dev), sl] = (in_val_w ** 2).sum(dim=-1).to(self.dtype)
        # Zero out any unused positions >= new_n_keys
        col_idx = torch.arange(M_new, device=dev).unsqueeze(0)
        row_dots = torch.where(col_idx < new_n_keys[rows].unsqueeze(1), row_dots, torch.zeros_like(row_dots))
        K_gram[rows, sl, :] = row_dots
        K_gram[rows, :, sl] = row_dots

        if bool(created.any()):
            c_rows = torch.nonzero(created, as_tuple=False).squeeze(-1)
            c_sl = slot[c_rows]
            if self.heading:
                if v_in is not None:
                    Y_in[c_rows, c_sl] = v_in[c_rows].to(self.dtype)
                else:
                    Y_in[c_rows, c_sl] = 0.0
                Y_out[c_rows, c_sl] = 0.0
            if self.Y_g is not None:
                Y_g[c_rows, c_sl] = g[c_rows].to(self.dtype)

        G_inv = _invert_gram(K_gram, new_n_keys, self.prm.ridge)
        new_key_idx = torch.where(created, slot, none_i)
        out = RLSFieldMemory(
            prm=self.prm, n_a=self.n_a, n_s=self.n_s,
            key_idx=key_idx, key_val=key_val, Y_x=Y_x,
            K_gram=K_gram, G_inv=G_inv, n_keys=new_n_keys,
            Y_in=Y_in, Y_out=Y_out, Y_g=Y_g,
        )
        return out, created, new_key_idx

    def set_out_target(self, key_idx: torch.Tensor, v_out: torch.Tensor,
                       mask: torch.Tensor | None = None) -> RLSFieldMemory:
        """Set the departure heading target of stored key `key_idx[b]` where mask[b] is True."""
        if not self.heading:
            raise RuntimeError("this memory stores no headings")
        where = (key_idx >= 0) if mask is None else (mask.bool() & (key_idx >= 0))
        if not bool(where.any()):
            return self
        Y_out = self.Y_out.clone()
        rows = torch.nonzero(where, as_tuple=False).squeeze(-1)
        Y_out[rows, key_idx[rows]] = v_out[rows].to(self.dtype)
        return self._replace(Y_out=Y_out)

    # --- query by content ------------------------------------------------------

    def _key_gain_alignment(self, gain: torch.Tensor, chunk: int = 8) -> torch.Tensor:
        """Per-stored-key gain consistency rho_env[b, m] = ||P_gamma k_m||_2 in [0, 1], shape (B, M).

        Within each CA3 block i (size R = ca1_copies), P_gamma projects onto span(gamma_{i,:}(e_q)).
        A key written in e_q satisfies k_{m, ir} = c_i * gamma_{ir}(e_q) and gets rho_env == 1.0 exactly;
        a key written in another environment gets rho_env ~ 0.81 (at m_e = 0.5, R = 8).
        """
        B, M, S = self.key_idx.shape
        R = int(self.prm.ca1_copies)
        if M == 0 or R <= 1:
            return torch.ones(B, M, dtype=self.dtype, device=self.device)
        n_h = self.n_a // R
        if n_h * R != self.n_a:
            raise ValueError(f"n_a={self.n_a} is not divisible by ca1_copies={R}")
        gain_dt = gain.to(dtype=self.dtype, device=self.device)
        g_sq_sum = (gain_dt.view(B, n_h, R) ** 2).sum(dim=-1)               # (B, N_h)
        flat_idx = self.key_idx.reshape(B, M * S)
        g_k = torch.gather(gain_dt, 1, flat_idx).reshape(B, M, S)          # (B, M, S)
        block_idx = torch.div(self.key_idx, R, rounding_mode="floor")      # (B, M, S)
        eps = self.prm.field.eps
        rho_sq = torch.zeros(B, M, dtype=self.dtype, device=self.device)
        for lo in range(0, B, chunk):
            hi = min(lo + chunk, B)
            cB = hi - lo
            bdot = torch.zeros(cB, M, n_h, dtype=self.dtype, device=self.device)
            bdot.scatter_add_(2, block_idx[lo:hi], self.key_val[lo:hi] * g_k[lo:hi])
            rho_sq[lo:hi] = ((bdot * bdot) / (g_sq_sum[lo:hi].unsqueeze(1) + eps)).sum(dim=-1)
        return torch.sqrt(rho_sq.clamp(min=0.0, max=1.0))

    def recall(self, x: torch.Tensor, mode: str = "w_columns", gain: torch.Tensor | None = None,
               gain_mode: str | None = None, ca3_nbr: torch.Tensor | None = None) -> torch.Tensor:
        """Activity a^x (B, N_a + 1) of the query by content `x` (B, N_s); a^x[:, 0] is the null slot.

        mode:
            "w_columns"    (default) softmax over bound cells using W[:, j] . x and cached rho_j = |W[:, j]|
            "reverse_rls"  separate EC3 -> CA1 reverse RLS weights W_rev = K Y_x^+ (model spec v3.5 section 2.8),
                           recovering the full stored CA1 key a_hat = K (Y_x Y_x^T + lam I)^{-1} Y_x x
        gain / gain_mode (optional modulation for reverse_rls):
            "off"       unmodulated reverse RLS (default)
            "prior"     gain-consistency prior weights s_m = exp(beta_g (||P_gamma k_m||_2 - 1)) inside reverse RLS
            "ca3_gate"  cell-space CA3-block projection ratio gate exp(beta_g (r_i - r_max)) on relu(W_rev x)
            "ca3_pool"  same as ca3_gate with local CA3 neighborhood pooling via fixed `ca3_nbr` (N_h, N_h)
            "mult"      negative baseline: direct multiplicative gain relu(W_rev x) * gain
        """
        if mode == "reverse_rls":
            gm = self.prm.content_query_gain if gain_mode is None else gain_mode
            return self._recall_reverse(x, gain=gain, gain_mode=gm, ca3_nbr=ca3_nbr)
        fprm, B, M = self.prm.field, self.batch, self.capacity
        null = torch.full((B, 1), fprm.beta_x * fprm.tau_x, dtype=self.dtype, device=self.device)
        if M == 0:
            a = torch.softmax(null, dim=1)
            return torch.cat([a, a.new_zeros(B, self.n_a)], dim=1)

        rho_all = self.rho                                                 # (B, N_a)
        with torch.no_grad():
            n_bound = int((rho_all > 0).sum(dim=1).max())
        if n_bound == 0:
            a = torch.softmax(null, dim=1)
            return torch.cat([a, a.new_zeros(B, self.n_a)], dim=1)

        # W[:, j] . x = sum_m K[m, j] * alpha[m], where alpha = G^{-1} (Y_x x)
        c = torch.bmm(self.Y_x, x.to(self.dtype).unsqueeze(-1)).squeeze(-1)    # (B, M)
        alpha = torch.bmm(self.G_inv, c.unsqueeze(-1)).squeeze(-1)             # (B, M)
        S = self.key_idx.shape[2]
        dot_all = torch.zeros(B, self.n_a, dtype=self.dtype, device=self.device)
        dot_all = dot_all.scatter_add(1, self.key_idx.reshape(B, M * S),
                                      (self.key_val * alpha.unsqueeze(-1)).reshape(B, M * S))

        rho, idx = torch.topk(rho_all, n_bound, dim=1)
        bound = rho > 0
        dot = torch.gather(dot_all, 1, idx)
        d = dot / (rho * _norm(x, fprm.eps).unsqueeze(-1) + fprm.eps)
        logit = fprm.beta_x * d + torch.log(torch.where(bound, rho, torch.ones_like(rho)))
        logit = torch.where(bound, logit, torch.full_like(logit, float("-inf")))
        a = torch.softmax(torch.cat([null, logit], dim=1), dim=1)          # (B, n_bound + 1)
        return torch.cat([a[:, :1], a.new_zeros(B, self.n_a).scatter(1, idx, a[:, 1:])], dim=1)

    def _recall_reverse(self, x: torch.Tensor, gain: torch.Tensor | None = None,
                        gain_mode: str = "off", ca3_nbr: torch.Tensor | None = None) -> torch.Tensor:
        """Reverse RLS content query with optional current-environment CA1 gain modulation."""
        fprm, B, M = self.prm.field, self.batch, self.capacity
        if M == 0:
            return torch.cat([torch.ones(B, 1, dtype=self.dtype, device=self.device),
                              torch.zeros(B, self.n_a, dtype=self.dtype, device=self.device)], dim=1)
        x_dt = x.to(self.dtype)
        use_gain = gain is not None and gain_mode != "off"
        X_gram = torch.bmm(self.Y_x, self.Y_x.transpose(1, 2))             # (B, M, M)
        c = torch.bmm(self.Y_x, x_dt.unsqueeze(-1)).squeeze(-1)            # (B, M)

        if use_gain and gain_mode == "prior" and self.prm.ca1_copies > 1:
            rho_env = self._key_gain_alignment(gain)                        # (B, M)
            beta_g = float(self.prm.content_query_gain_beta)
            # Floor at 1e-4 (s >= 1e-8 >> ridge 1e-10) so unique carryover items still resolve cleanly
            s_sqrt = torch.exp(0.5 * beta_g * (rho_env - 1.0)).clamp(min=1e-4)
            W_gram = X_gram * (s_sqrt.unsqueeze(2) * s_sqrt.unsqueeze(1))
            G_x_inv = _invert_gram(W_gram, self.n_keys, self.prm.ridge)
            w_rev = s_sqrt * torch.bmm(G_x_inv, (s_sqrt * c).unsqueeze(-1)).squeeze(-1)
        else:
            G_x_inv = _invert_gram(X_gram, self.n_keys, self.prm.ridge)
            w_rev = torch.bmm(G_x_inv, c.unsqueeze(-1)).squeeze(-1)        # (B, M)

        S = self.key_idx.shape[2]
        a_hat = torch.zeros(B, self.n_a, dtype=self.dtype, device=self.device)
        a_hat = a_hat.scatter_add(1, self.key_idx.reshape(B, M * S),
                                  (self.key_val * w_rev.unsqueeze(-1)).reshape(B, M * S))
        a_pos = torch.relu(a_hat)
        # Gate "not found" by positivity ratio times raw round-trip dot product (1.0 on stored items, ~0.2 on unbound)
        pos_ratio = _norm(a_pos, fprm.eps) / (_norm(a_hat, fprm.eps) + fprm.eps)

        a_mod = a_pos
        if use_gain and gain_mode in ("ca3_gate", "ca3_pool") and self.prm.ca1_copies > 1:
            R = int(self.prm.ca1_copies)
            n_h = self.n_a // R
            gain_dt = gain.to(dtype=self.dtype, device=self.device)
            a_blk = a_pos.view(B, n_h, R)
            g_blk = gain_dt.view(B, n_h, R)
            e_match = ((a_blk * g_blk).sum(dim=-1) ** 2) / ((g_blk * g_blk).sum(dim=-1) + fprm.eps)
            e_tot = (a_blk * a_blk).sum(dim=-1)
            if gain_mode == "ca3_pool":
                if ca3_nbr is None:
                    raise ValueError("content_query_gain='ca3_pool' requires fixed CA3 neighborhood matrix ca3_nbr")
                nbr = ca3_nbr.to(dtype=self.dtype, device=self.device)
                e_match = e_match @ nbr.T
                e_tot = e_tot @ nbr.T
            r_cell = torch.sqrt((e_match / (e_tot + fprm.eps)).clamp(min=0.0, max=1.0))
            active = e_tot > (1e-4 * e_tot.amax(dim=-1, keepdim=True) + fprm.eps)
            r_max = r_cell.masked_fill(~active, 0.0).amax(dim=-1, keepdim=True)
            gate = torch.exp(float(self.prm.content_query_gain_beta) * (r_cell - r_max))
            a_mod = (a_blk * gate.unsqueeze(-1)).reshape(B, self.n_a)
        elif use_gain and gain_mode == "mult":
            a_mod = a_pos * gain.to(dtype=self.dtype, device=self.device)

        rd_back = self.read(a_mod, x_dt)
        proj_back = (rd_back.x_hat * x_dt).sum(dim=-1) / (_norm(x_dt, fprm.eps) + fprm.eps)
        score = pos_ratio * proj_back
        a_0 = torch.sigmoid(fprm.beta_x * (fprm.tau_x - score)).unsqueeze(-1)
        a_cells = (1.0 - a_0) * a_mod / (a_mod.sum(dim=-1, keepdim=True) + fprm.eps)
        return torch.cat([a_0, a_cells], dim=1)

    def read_g(self, a: torch.Tensor, W_gh: torch.Tensor | None = None,
               gain: torch.Tensor | None = None) -> torch.Tensor:
        """Grid input u (B, N_g) from recalled CA1 activity `a` (B, N_a + 1).

        - stored / stored_rls: V_g a_{1:} = Y_g^T G^{-1} K^T a_{1:} (exact stored grid code)
        - gain_corrected:      W_gh (a_{1:} / gain) (un-distorts the environment gain)
        - centres:             W_gh a_{1:} (fixed field-centre weights)
        """
        a_cells = a[:, 1:]
        if self.Y_g is not None:
            if self.capacity == 0:
                return a.new_zeros(self.batch, self.Y_g.shape[-1])
            _, w = self._weights(a_cells)
            return torch.bmm(w.unsqueeze(1), self.Y_g).squeeze(1)
        if W_gh is None:
            raise ValueError("jump_decode 'centres' / 'gain_corrected' needs the fixed weights W_gh")
        if gain is not None:
            a_cells = a_cells / gain
        return a_cells @ W_gh.T
