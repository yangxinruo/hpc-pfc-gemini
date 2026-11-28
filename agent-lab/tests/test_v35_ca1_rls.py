"""Dual-form RLS CA1 fields memory (model.ca1_rls; model spec v3.5 section 2.6) against a dense numpy pinv reference."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.ca1_fields import FieldParams
from hpcpfc_lab.model.ca1_rls import RLSFieldMemory, RLSFieldParams

FPRM = FieldParams(beta_h=16.0, tau_h=0.5, beta_x=50.0, tau_x=0.5, tau_write=0.5)
PRM = RLSFieldParams(field=FPRM, tau_nu=0.2, ridge=1e-10)
N_A, N_S, N_G = 80, 16, 6
DT = torch.float64


def sparse_a(rng, n, nnz=12, start=0, overlap=False):
    """Positive sparse CA1 patterns; with overlap=True, all rows share support with log-normal gains."""
    a = np.zeros((n, N_A))
    if overlap:
        base = rng.uniform(0.2, 1.0, nnz)
        for i in range(n):
            gain = np.exp(0.7 * rng.standard_normal(nnz) - 0.5 * 0.49)
            a[i, start:start + nnz] = base * gain
    else:
        for i in range(n):
            lo = (start + i * nnz) % (N_A - nnz)
            a[i, lo:lo + nnz] = rng.uniform(0.2, 1.0, nnz)
    return torch.as_tensor(a, dtype=DT)


def unit(rng, n, d=N_S):
    return torch.as_tensor(rng.choice([-1.0, 1.0], size=(n, d)) / np.sqrt(d), dtype=DT)


def empty(batch=1, heading=True, n_g=0, prm=PRM):
    return RLSFieldMemory.empty(batch, N_A, N_S, prm, heading=heading, n_g=n_g, dtype=DT)


class DensePinvRef:
    """Plain dense numpy reference using exact (K^T K + ridge I)^{-1} / pinv (model spec v3.5 section 2.6)."""

    def __init__(self, prm: RLSFieldParams = PRM):
        self.prm = prm
        self.keys: list[np.ndarray] = []
        self.Y_x: list[np.ndarray] = []
        self.Y_in: list[np.ndarray] = []
        self.Y_out: list[np.ndarray] = []

    @staticmethod
    def unit(a: np.ndarray) -> np.ndarray:
        return a / np.sqrt(np.sum(a * a) + 1e-24)

    def _mats(self):
        if not self.keys:
            return np.zeros((N_S, N_A)), np.zeros((2, N_A)), np.zeros((2, N_A)), np.zeros((0, 0)), np.zeros((N_A, 0))
        K = np.stack(self.keys, axis=1)                                    # (N_A, M)
        G_inv = np.linalg.inv(K.T @ K + self.prm.ridge * np.eye(len(self.keys)))
        K_pinv = G_inv @ K.T                                               # (M, N_A)
        W = np.stack(self.Y_x, axis=1) @ K_pinv
        V_in = np.stack(self.Y_in, axis=1) @ K_pinv
        V_out = np.stack(self.Y_out, axis=1) @ K_pinv
        return W, V_in, V_out, G_inv, K

    def novelty(self, a: np.ndarray) -> float:
        k = self.unit(a)
        if not self.keys:
            return 1.0
        _, _, _, G_inv, K = self._mats()
        ks = K.T @ k
        return float(np.clip(1.0 - ks @ G_inv @ ks, 0.0, 1.0))

    def read(self, a: np.ndarray, x: np.ndarray) -> dict:
        p = self.prm.field
        k = self.unit(a)
        W, V_in, V_out, _, _ = self._mats()
        x_hat = W @ k
        s = float(np.sqrt(np.sum(x_hat * x_hat) + p.eps * p.eps))
        b = float(1.0 / (1.0 + np.exp(-p.beta_h * (s - p.tau_h))))
        cos = float((x_hat @ x) / (s * np.sqrt(np.sum(x * x) + p.eps * p.eps) + p.eps))
        return {
            "x_hat": x_hat, "s": s, "b": b, "x_rec": b * x_hat / (s + p.eps), "blank": 1.0 - b,
            "n": 1.0 - b * cos, "v_in": b / (s + p.eps) * (V_in @ k), "v_out": b / (s + p.eps) * (V_out @ k),
        }

    def write(self, a: np.ndarray, x: np.ndarray, v_in: np.ndarray | None = None) -> tuple[bool, int]:
        k = self.unit(a)
        W, _, _, _, K = self._mats()
        if np.linalg.norm(x - W @ k) <= self.prm.field.skip_eps:
            return False, -1
        if self.novelty(a) >= self.prm.tau_nu or not self.keys:
            self.keys.append(k)
            self.Y_x.append(x.copy())
            self.Y_in.append(np.zeros(2) if v_in is None else v_in.copy())
            self.Y_out.append(np.zeros(2))
            return True, len(self.keys) - 1
        j = int(np.argmax(K.T @ k))
        self.keys[j] = k
        self.Y_x[j] = x.copy()
        return False, -1

    def set_out(self, j: int, v_out: np.ndarray):
        self.Y_out[j] = v_out.copy()

    def recall(self, x: np.ndarray) -> np.ndarray:
        p = self.prm.field
        W, _, _, _, _ = self._mats()
        rho = np.linalg.norm(W, axis=0)
        d = (W.T @ x) / (rho * np.sqrt(np.sum(x * x) + p.eps * p.eps) + p.eps)
        with np.errstate(divide="ignore"):
            logit = np.where(rho > 0, p.beta_x * d + np.log(rho), -np.inf)
        logit = np.concatenate([[p.beta_x * p.tau_x], logit])
        w = np.exp(logit - logit.max())
        return w / w.sum()


def test_empty_rls_memory():
    mem = empty(3)
    a = torch.rand(3, N_A, dtype=DT)
    x = torch.randn(3, N_S, dtype=DT)
    rd = mem.read(a, x)
    b0 = 1.0 / (1.0 + np.exp(8.0))
    assert torch.all(rd.x_rec == 0) and torch.all(rd.v_in == 0) and torch.all(rd.v_out == 0)
    assert torch.allclose(rd.blank, torch.full((3,), 1.0 - b0, dtype=DT), atol=1e-12)
    assert torch.equal(rd.n, torch.ones(3, dtype=DT))
    assert torch.equal(mem.novelty(a), torch.ones(3, dtype=DT))
    rec = mem.recall(x)
    assert rec.shape == (3, N_A + 1) and torch.equal(rec[:, 0], torch.ones(3, dtype=DT))
    assert mem.n_bound.tolist() == [0, 0, 0] and mem.n_keys.tolist() == [0, 0, 0]


def test_overlapping_keys_separate_and_carryover():
    """Two environments on the same support: exact separation when both written, carryover ~ rho when one written."""
    rng = np.random.default_rng(10)
    a_envs = sparse_a(rng, 3, nnz=24, start=0, overlap=True)              # envs A, B, C on same place
    xs = unit(rng, 3)
    kA = a_envs[0] / a_envs[0].norm()
    kB = a_envs[1] / a_envs[1].norm()
    rho_AB = float((kA * kB).sum())
    assert 0.3 < rho_AB < 0.9

    mem = empty(1)
    # Write only in A -> read in B gives carryover rho_AB * x_A
    mem, cr1, idx1 = mem.write(a_envs[0:1], xs[0:1])
    assert cr1.tolist() == [True] and idx1.tolist() == [0]
    rd_carry = mem.read(a_envs[1:2], xs[0:1])
    assert abs(rd_carry.s.item() - rho_AB) < 1e-9
    assert torch.allclose(rd_carry.x_hat, rho_AB * xs[0:1], atol=1e-9)

    # Write different item in B -> both A and B read back with < 1e-9 cross-interference
    assert mem.novelty(a_envs[1:2]).item() > 0.2
    mem, cr2, idx2 = mem.write(a_envs[1:2], xs[1:2])
    assert cr2.tolist() == [True] and idx2.tolist() == [1]
    rd_A = mem.read(a_envs[0:1], xs[0:1])
    rd_B = mem.read(a_envs[1:2], xs[1:2])
    assert torch.allclose(rd_A.x_hat, xs[0:1], atol=1e-8)
    assert torch.allclose(rd_B.x_hat, xs[1:2], atol=1e-8)

    # Same content in A -> no-op, returns same object
    mem_same, cr3, idx3 = mem.write(a_envs[0:1], xs[0:1])
    assert mem_same is mem and cr3.tolist() == [False] and idx3.tolist() == [-1]

    # Slightly jittered key in A with new item -> overwrite (nu < tau_nu), B stays exact
    a_A_jit = a_envs[0:1] * (1.0 + 0.05 * torch.randn_like(a_envs[0:1]))
    assert mem.novelty(a_A_jit).item() < PRM.tau_nu
    mem2, cr4, idx4 = mem.write(a_A_jit, xs[2:3])
    assert cr4.tolist() == [False] and idx4.tolist() == [-1] and mem2.n_keys.tolist() == [2]
    assert torch.allclose(mem2.read(a_A_jit).x_hat, xs[2:3], atol=1e-8)
    assert torch.allclose(mem2.read(a_envs[1:2]).x_hat, xs[1:2], atol=1e-8)

    # Reverse RLS recalls the exact full key of env A without env B distortion, and stays null on unbound cue
    rec_rev = mem.recall(xs[0:1], mode="reverse_rls")[0]
    assert rec_rev[0].item() < 1e-6
    assert torch.allclose(rec_rev[1:], kA / kA.sum() * (1.0 - rec_rev[0]), atol=1e-6)
    rec_unb = mem.recall(xs[2:3], mode="reverse_rls")[0]
    assert rec_unb[0].item() > 0.99


def test_random_400_writes_match_dense_pinv():
    """400 random creates, skips, overwrites across overlapping and disjoint keys match dense pinv to 1e-8."""
    rng = np.random.default_rng(42)
    places = torch.cat([
        sparse_a(rng, 4, nnz=16, start=0, overlap=True),
        sparse_a(rng, 4, nnz=16, start=20, overlap=True),
        sparse_a(rng, 2, nnz=16, start=40, overlap=False),
    ], dim=0).numpy()
    xs = unit(rng, 8).numpy()

    mem = empty(1)
    ref = DensePinvRef()
    t = lambda arr: torch.as_tensor(arr, dtype=DT).unsqueeze(0)
    n_create = n_skip = n_over = 0

    for step_i in range(400):
        p = int(rng.integers(len(places)))
        c = int(rng.integers(len(xs)))
        # Add small noise occasionally to test overwrite with slightly shifted key
        a = places[p] * (1.0 + (0.02 * rng.standard_normal(N_A) if rng.random() < 0.3 else 0.0))
        v_in = rng.standard_normal(2)
        before = mem
        mem, cr, idx = mem.write(t(a), t(xs[c]), v_in=t(v_in))
        cr_ref, idx_ref = ref.write(a, xs[c], v_in)
        assert cr.tolist() == [cr_ref] and idx.tolist() == [idx_ref], step_i
        if mem is before:
            n_skip += 1
        elif cr_ref:
            n_create += 1
            if rng.random() < 0.7:
                v_out = rng.standard_normal(2)
                mem = mem.set_out_target(idx, t(v_out))
                ref.set_out(idx_ref, v_out)
        else:
            n_over += 1

        if step_i % 25 == 0 or step_i == 399:
            q = int(rng.integers(len(places)))
            cq = int(rng.integers(len(xs)))
            rd = mem.read(t(places[q]), t(xs[cq]))
            want = ref.read(places[q], xs[cq])
            for name in ("x_hat", "x_rec", "v_in", "v_out"):
                assert np.allclose(getattr(rd, name)[0].numpy(), want[name], atol=1e-8), (step_i, name)
            for name in ("s", "b", "blank", "n"):
                assert abs(getattr(rd, name).item() - want[name]) < 1e-8, (step_i, name)
            assert abs(mem.novelty(t(places[q])).item() - ref.novelty(places[q])) < 1e-8
            assert np.allclose(mem.recall(t(xs[cq]))[0].numpy(), ref.recall(xs[cq]), atol=1e-8), step_i

    W_ref, _, _, _, _ = ref._mats()
    assert np.allclose(mem.dense_W()[0].numpy(), W_ref.T, atol=1e-8)
    assert np.allclose(mem.rho[0].numpy(), np.linalg.norm(W_ref, axis=0), atol=1e-8)
    assert n_create >= 8 and n_over >= 100 and n_skip >= 20


def test_batched_rls_equals_single_and_expand():
    rng = np.random.default_rng(7)
    a = sparse_a(rng, 6, nnz=12, start=0, overlap=False)
    x = unit(rng, 6)
    v = torch.as_tensor(rng.standard_normal((4, 2)), dtype=DT)
    g = torch.as_tensor(rng.standard_normal((4, N_G)), dtype=DT)

    mem = empty(4, n_g=N_G)
    singles = [empty(1, n_g=N_G) for _ in range(4)]
    steps = [
        ([0, 1, 2, 3], [0, 1, 2, 3], [True, True, False, True]),
        ([1, 1, 0, 4], [4, 5, 1, 2], [True, True, True, True]),
        ([0, 2, 0, 3], [5, 3, 1, 0], [True, False, True, True]),
    ]
    for a_ord, x_ord, msk in steps:
        ai, xi = a[a_ord], x[x_ord]
        mt = torch.tensor(msk)
        mem, cr, idx = mem.write(ai, xi, mask=mt, v_in=v, g=g)
        mem = mem.set_out_target(idx, v * 0.5, mask=cr)
        for b in range(4):
            sb, crb, idxb = singles[b].write(ai[b:b + 1], xi[b:b + 1], mask=mt[b:b + 1], v_in=v[b:b + 1], g=g[b:b + 1])
            singles[b] = sb.set_out_target(idxb, v[b:b + 1] * 0.5, mask=crb)

    for b in range(4):
        assert mem.n_keys[b].item() == singles[b].n_keys[0].item()
        for q in range(6):
            rd_b = mem.read(a[q:q + 1].expand(4, -1), x[q:q + 1].expand(4, -1))
            rd_s = singles[b].read(a[q:q + 1], x[q:q + 1])
            assert torch.allclose(rd_b.x_hat[b], rd_s.x_hat[0], atol=1e-11)
            assert torch.allclose(rd_b.v_out[b], rd_s.v_out[0], atol=1e-11)
        rec_b = mem.recall(x[0:1].expand(4, -1))
        rec_s = singles[b].recall(x[0:1])
        assert torch.allclose(rec_b[b], rec_s[0], atol=1e-11)
        assert torch.allclose(mem.read_g(rec_b)[b], singles[b].read_g(rec_s)[0], atol=1e-11)

    # Expand from batch 1
    _ = singles[0].rho                                                     # populate cache before expand
    ex = singles[0].expand(3)
    rd_ex = ex.read(a[:3], x[:3])
    for i in range(3):
        assert torch.allclose(rd_ex.x_rec[i], singles[0].read(a[i:i + 1], x[i:i + 1]).x_rec[0], atol=1e-14)


def test_read_gradient_matches_dense_and_fd():
    rng = np.random.default_rng(11)
    a = sparse_a(rng, 3, nnz=16, start=0, overlap=True)
    x = unit(rng, 3)
    mem = empty(1)
    for i in range(2):
        mem, _, _ = mem.write(a[i:i + 1], x[i:i + 1], v_in=torch.as_tensor([[1.0, -0.5]], dtype=DT))
    probe = (0.7 * a[0] + 0.3 * a[2]).unsqueeze(0).clone().requires_grad_(True)
    w = torch.as_tensor(rng.standard_normal(N_S + 2), dtype=DT)

    rd = mem.read(probe)
    loss = (torch.cat([rd.x_rec, rd.v_in], dim=-1) @ w).sum()
    loss.backward()
    g_auto = probe.grad.clone()

    # Compare against finite differences on active entries
    eps = 1e-6
    active = torch.nonzero(probe[0] != 0, as_tuple=False).squeeze(-1)
    with torch.no_grad():
        for idx in active[:8]:
            p_plus = probe.detach().clone()
            p_minus = probe.detach().clone()
            p_plus[0, idx] += eps
            p_minus[0, idx] -= eps
            rp, rm = mem.read(p_plus), mem.read(p_minus)
            lp = (torch.cat([rp.x_rec, rp.v_in], dim=-1) @ w).sum()
            lm = (torch.cat([rm.x_rec, rm.v_in], dim=-1) @ w).sum()
            fd = (lp - lm) / (2 * eps)
            assert abs(g_auto[0, idx].item() - fd.item()) < 1e-7
