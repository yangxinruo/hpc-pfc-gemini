"""CA1 fields layer (model.ca1_fields; model spec v3.4 section 4), against a plain dense reference in numpy."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.ca1_fields import FieldMemory, FieldParams, active_cells

PRM = FieldParams(beta_h=16.0, tau_h=0.5, beta_x=50.0, tau_x=0.5, tau_write=0.5)
N_A, N_S, N_G = 40, 16, 6
DT = torch.float64


def sparse_h(rng, n, nnz=5, start=0):
    """Non-negative activities with `nnz` active cells each, on disjoint cells for different rows."""
    h = np.zeros((n, N_A))
    for i in range(n):
        h[i, start + i * nnz:start + (i + 1) * nnz] = rng.uniform(0.2, 1.0, nnz)
    return torch.as_tensor(h)


def unit(rng, n, d=N_S):
    return torch.as_tensor(rng.choice([-1.0, 1.0], size=(n, d)) / np.sqrt(d))


def orthogonal(rng, n):
    """n unit contents with cosine 0 between any two (rows of a Hadamard matrix with random signs)."""
    from scipy.linalg import hadamard

    rows = hadamard(N_S)[rng.permutation(N_S)[:n]] * rng.choice([-1.0, 1.0], size=(n, 1))
    return torch.as_tensor(rows / np.sqrt(N_S))


def empty(batch=1, heading=True, n_g=0, prm=PRM):
    return FieldMemory.empty(batch, N_A, N_S, prm, heading=heading, n_g=n_g, dtype=DT)


class Dense:
    """The spec's formulas on full matrices, one episode: W (N_s, N_a), V_in / V_out (2, N_a)."""

    def __init__(self, prm=PRM):
        self.prm = prm
        self.W, self.V_in, self.V_out = np.zeros((N_S, N_A)), np.zeros((2, N_A)), np.zeros((2, N_A))

    @staticmethod
    def k(h):
        return h / np.linalg.norm(h)

    def read(self, h, x):
        p, k = self.prm, self.k(h)
        x_hat = self.W @ k
        s = np.linalg.norm(x_hat)
        b = 1 / (1 + np.exp(-p.beta_h * (s - p.tau_h)))
        cos = x_hat @ x / (s * np.linalg.norm(x) + 1e-12)
        return {"x_rec": b * x_hat / (s + 1e-12), "blank": 1 - b, "n": 1 - b * cos, "s": s,
                "v_in": b / (s + 1e-12) * self.V_in @ k, "v_out": b / (s + 1e-12) * self.V_out @ k}

    def write(self, h, x, v_in=None):
        k = self.k(h)
        pre = self.W @ k
        e = x - pre
        if np.linalg.norm(e) <= self.prm.skip_eps:
            return False
        created = bool(np.linalg.norm(pre) <= self.prm.tau_write)
        self.W += np.outer(e, k)
        if created and v_in is not None:
            self.V_in += np.outer(v_in - self.V_in @ k, k)
        return created

    def write_out(self, h, v):
        k = self.k(h)
        self.V_out += np.outer(v - self.V_out @ k, k)

    def recall(self, x):
        p = self.prm
        rho = np.linalg.norm(self.W, axis=0)
        d = self.W.T @ x / (rho * np.linalg.norm(x) + 1e-12)
        with np.errstate(divide="ignore"):
            logit = np.where(rho > 0, p.beta_x * d + np.log(rho), -np.inf)
        logit = np.concatenate([[p.beta_x * p.tau_x], logit])
        w = np.exp(logit - logit.max())
        return w / w.sum()


def test_empty_memory_reads_blank():
    mem = empty(3)
    h, x = torch.rand(3, N_A, dtype=DT), torch.randn(3, N_S, dtype=DT)
    rd = mem.read(h, x)
    b0 = 1 / (1 + np.exp(8.0))                                     # f(0) of the logistic readout
    assert torch.all(rd.x_rec == 0) and torch.all(rd.v_in == 0) and torch.all(rd.v_out == 0)
    assert torch.allclose(rd.blank, torch.full((3,), 1 - b0, dtype=DT), atol=1e-12)
    assert torch.equal(rd.n, torch.ones(3, dtype=DT))
    a = mem.recall(x)
    assert a.shape == (3, N_A + 1) and torch.equal(a[:, 0], torch.ones(3, dtype=DT)) and torch.all(a[:, 1:] == 0)
    assert mem.n_bound.tolist() == [0, 0, 0] and mem.read(h).n is None


def test_readout_functions():
    s = torch.tensor([0.0, 0.25, 0.5, 1.0, 2.0], dtype=DT)
    mk = lambda **kw: FieldParams(16.0, 0.5, 50.0, 0.5, 0.5, **kw)
    assert torch.allclose(mk().gate(s), torch.sigmoid(16 * (s - 0.5)))
    assert torch.allclose(mk(readout="raw").gate(s), torch.tensor([0.0, 0.25, 0.5, 1.0, 1.0], dtype=DT))
    div = mk(readout="divisive").gate(s)                           # scaled to 1 on a landmark (s = 1), capped there
    assert torch.allclose(div, torch.tensor([0.0, 0.5, 0.75, 1.0, 1.0], dtype=DT))
    plain = mk(readout="divisive", div_norm=False).gate(s)
    assert torch.allclose(plain, s / (s + 0.5))
    with pytest.raises(ValueError, match="unknown readout"):
        mk(readout="other")


def test_the_three_cases_of_a_write():
    rng = np.random.default_rng(0)
    h, x = sparse_h(rng, 3), unit(rng, 4)
    mem = empty()
    m1, created = mem.write(h[:1], x[:1])                          # blank: plain Hebbian, W = x k^T
    k = h[0] / h[0].norm()
    assert created.tolist() == [True] and torch.allclose(m1.K_x[0], torch.outer(k, x[0]), atol=1e-15)
    assert torch.allclose(m1.rho[0], k, atol=1e-15) and m1.n_bound.tolist() == [5]
    assert torch.all(mem.K_x == 0) and torch.all(mem.rho == 0)     # nothing is modified in place
    rd = m1.read(h[:1], x[:1])
    assert abs(rd.s.item() - 1) < 1e-12 and rd.n.item() < 1e-3 and rd.blank.item() < 1e-3
    m2, created = m1.write(h[:1], x[:1])                           # the same content: nothing at all
    assert m2 is m1 and created.tolist() == [False]
    m3, created = m1.write(h[1:2], x[1:2])                         # another place
    assert created.tolist() == [True]
    m4, created = m3.write(h[:1], x[2:3])                          # other content at the first place: overwritten
    assert created.tolist() == [False]
    rd = m4.read(h[:1], x[2:3])
    assert torch.allclose(rd.x_hat, x[2:3], atol=1e-14) and rd.n.item() < 1e-3
    assert torch.equal(m4.K_x[0, 5:], m3.K_x[0, 5:]) and torch.equal(m4.rho[0, 5:], m3.rho[0, 5:])   # other cells
    assert torch.equal(m4.read(h[1:2]).x_rec, m3.read(h[1:2]).x_rec)
    assert m4.V_in is m3.V_in and m4.V_out is m3.V_out
    # a mask: only the rows where it is True write
    two = empty(2)
    m5, created = two.write(h[:2], x[:2], mask=torch.tensor([False, True]))
    assert created.tolist() == [False, True] and torch.all(m5.K_x[0] == 0) and m5.n_bound.tolist() == [0, 5]
    same, created = two.write(h[:2], x[:2], mask=torch.tensor([False, False]))
    assert same is two and not created.any()


def test_random_writes_equal_the_dense_formulas():
    """Random percept writes (new places, the same content again, other contents, overlapping places), departure
    headings and reads: the gathered implementation equals the dense matrices."""
    rng = np.random.default_rng(1)
    places = np.concatenate([sparse_h(rng, 6).numpy(), sparse_h(rng, 3, nnz=7, start=2).numpy()])   # some overlap
    xs = unit(rng, 5).numpy()
    mem, ref = empty(), Dense()
    t = lambda a: torch.as_tensor(a, dtype=DT).unsqueeze(0)
    n_created = n_skipped = 0
    for step in range(300):
        p, c = rng.integers(len(places)), rng.integers(len(xs))
        v = rng.standard_normal(2)
        before = mem
        mem, created = mem.write(t(places[p]), t(xs[c]), v_in=t(v))
        made = ref.write(places[p], xs[c], v)
        assert created.tolist() == [made]
        n_created += made
        n_skipped += int(mem is before)
        if made and rng.random() < 0.7:
            v2 = rng.standard_normal(2)
            mem = mem.write_out(t(places[p]), t(v2))
            ref.write_out(places[p], v2)
        q, cq = rng.integers(len(places)), rng.integers(len(xs))
        rd, want = mem.read(t(places[q]), t(xs[cq])), ref.read(places[q], xs[cq])
        for name in ("x_rec", "blank", "n", "s", "v_in", "v_out"):
            assert np.allclose(getattr(rd, name)[0].numpy(), want[name], atol=1e-11), (step, name)
        assert np.allclose(mem.recall(t(xs[cq]))[0].numpy(), ref.recall(xs[cq]), atol=1e-11), step
    assert np.allclose(mem.K_x[0].numpy(), ref.W.T, atol=1e-11)
    assert np.allclose(mem.rho[0].numpy(), np.linalg.norm(ref.W, axis=0), atol=1e-11)
    assert np.allclose(mem.V_in[0].numpy(), ref.V_in.T, atol=1e-11)
    assert np.allclose(mem.V_out[0].numpy(), ref.V_out.T, atol=1e-11)
    assert n_created >= 6 and n_skipped >= 10                      # both kinds of write happened


def test_batched_writes_equal_single_ones():
    rng = np.random.default_rng(2)
    h, x = sparse_h(rng, 4), unit(rng, 4)
    v = torch.as_tensor(rng.standard_normal((4, 2)))
    mem = empty(4)
    for order in ([0, 1, 2, 3], [1, 1, 3, 0], [0, 2, 2, 2]):
        idx = torch.as_tensor(order)
        mem, _ = mem.write(h[idx], x[torch.as_tensor(order[::-1])], v_in=v)
    for b in range(4):
        one = empty(1)
        for order in ([0, 1, 2, 3], [1, 1, 3, 0], [0, 2, 2, 2]):
            one, _ = one.write(h[order[b]:order[b] + 1], x[order[::-1][b]:order[::-1][b] + 1], v_in=v[b:b + 1])
        for name, tns in one.tensors().items():
            assert torch.allclose(tns[0], mem.tensors()[name][b], atol=1e-14), name


def test_headings_only_where_a_memory_is_created():
    rng = np.random.default_rng(3)
    h, x = sparse_h(rng, 2), unit(rng, 3)
    v1, v2, v3 = (torch.tensor([v], dtype=DT) for v in ([1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]))
    mem, created = empty().write(h[:1], x[:1], v_in=v1)
    mem = mem.write_out(h[:1], v2)
    rd = mem.read(h[:1])
    assert torch.allclose(rd.v_in, rd.b * v1, atol=1e-12) and torch.allclose(rd.v_out, rd.b * v2, atol=1e-12)
    over, created = mem.write(h[:1], x[1:2], v_in=v3)              # a rewrite leaves the headings
    assert created.tolist() == [False] and over.V_in is mem.V_in and over.V_out is mem.V_out
    pfc, created = empty().write(h[:1], x[:1])                     # PFC's write (no v_in): no heading
    assert created.tolist() == [True] and torch.all(pfc.V_in == 0)
    assert mem.write_out(h[:1], v2, mask=torch.tensor([False])) is mem
    with pytest.raises(RuntimeError, match="no headings"):
        empty(heading=False).write_out(h[:1], v2)
    plain = empty(heading=False).write(h[:1], x[:1], v_in=v1)[0]
    assert plain.V_in is None and plain.read(h[:1]).v_in is None and sorted(plain.tensors()) == ["K_x", "rho"]


def test_recall_shares_a_landmarks_weight_by_binding_strength():
    rng = np.random.default_rng(4)
    h, x = sparse_h(rng, 4), orthogonal(rng, 6)
    mem = empty()
    for i in range(4):
        mem, _ = mem.write(h[i:i + 1], x[i:i + 1])
    for i in range(4):
        a = mem.recall(x[i:i + 1])[0]
        k = h[i] / h[i].norm()
        assert a[0] < 1e-6 and torch.allclose(a[1:], k / k.sum() * (1 - a[0]), atol=1e-6)   # a is the place's k
    assert mem.recall(x[4:5])[0, 0] > 0.999                        # never stored: nothing found
    over, _ = mem.write(h[:1], x[5:6])                             # rewritten: the old content no longer finds it
    assert over.recall(x[:1])[0, 0] > 0.999 and over.recall(x[5:6])[0, 1:6].sum() > 0.999
    # the same content at two places: both, by binding strength
    two, _ = mem.write(h[1:2], x[:1])
    a = two.recall(x[:1])[0]
    assert abs(a[1:6].sum() - a[6:11].sum() * (h[0].sum() / h[0].norm()) / (h[1].sum() / h[1].norm())) < 1e-6


def test_back_to_mec_by_fixed_weights_or_stored_codes():
    rng = np.random.default_rng(5)
    h, x = sparse_h(rng, 3), unit(rng, 3)
    g = torch.as_tensor(rng.standard_normal((3, N_G)))
    W_gh = torch.as_tensor(rng.standard_normal((N_G, N_A)))
    mem, st = empty(), empty(n_g=N_G)
    for i in range(3):
        mem, _ = mem.write(h[i:i + 1], x[i:i + 1])
        st, _ = st.write(h[i:i + 1], x[i:i + 1], g=g[i:i + 1])
    a = mem.recall(x[1:2])
    assert torch.allclose(mem.read_g(a, W_gh), a[:, 1:] @ W_gh.T)
    u = st.read_g(st.recall(x[1:2]))
    assert torch.allclose(u / u.norm(), g[1:2] / g[1].norm(), atol=1e-9)        # the stored code, up to its length
    again, _ = st.write(h[1:2], x[2:3], g=g[:1])                   # a rewrite does not move the stored code
    assert again.V_g is st.V_g
    with pytest.raises(ValueError, match="needs the fixed weights"):
        mem.read_g(a)
    with pytest.raises(ValueError, match="needs the grid state"):
        empty(n_g=N_G).write(h[:1], x[:1])


def test_expand_and_active_cells():
    rng = np.random.default_rng(6)
    h, x = sparse_h(rng, 3), unit(rng, 3)
    mem = empty()
    for i in range(3):
        mem, _ = mem.write(h[i:i + 1], x[i:i + 1], v_in=torch.ones(1, 2, dtype=DT))
    ex = mem.expand(3)
    rd = ex.read(h, x)
    for i in range(3):
        assert torch.equal(rd.x_rec[i], mem.read(h[i:i + 1], x[i:i + 1]).x_rec[0])
    assert torch.allclose(ex.recall(x), torch.cat([mem.recall(x[i:i + 1]) for i in range(3)]), atol=1e-15)
    with pytest.raises(ValueError, match="batch-1"):
        ex.expand(2)
    mixed = torch.zeros(2, N_A, dtype=DT)
    mixed[0, [3, 9]] = torch.tensor([3.0, 4.0], dtype=DT)          # 2 active cells; the other row has none
    idx, k = active_cells(mixed)
    assert idx.shape == (2, 2) and sorted(idx[0].tolist()) == [3, 9] and torch.all(k[1] == 0)
    assert torch.allclose(k[0].sort().values, torch.tensor([0.6, 0.8], dtype=DT))


def test_read_gradient_equals_the_dense_formula():
    rng = np.random.default_rng(7)
    h, x = sparse_h(rng, 3), unit(rng, 3)
    mem = empty()
    for i in range(3):
        mem, _ = mem.write(h[i:i + 1], x[i:i + 1], v_in=torch.as_tensor(rng.standard_normal((1, 2))))
    w = torch.as_tensor(rng.standard_normal(N_S + 2))
    probe = (0.6 * h[0] + 0.4 * h[1]).unsqueeze(0)                 # between two places: both in the readout

    def dense(hh):
        k = hh / hh.norm(dim=-1, keepdim=True)
        x_hat = k @ mem.K_x[0]
        s = x_hat.norm(dim=-1)
        b = torch.sigmoid(16.0 * (s - 0.5))
        return ((b / s).unsqueeze(-1) * torch.cat([x_hat, k @ mem.V_in[0]], dim=-1) @ w).sum()

    def gathered(hh):
        rd = mem.read(hh)
        return (torch.cat([rd.x_rec, rd.v_in], dim=-1) @ w).sum()

    grads = []
    for f in (dense, gathered):
        hh = probe.clone().requires_grad_(True)
        f(hh).backward()
        grads.append(hh.grad)
    on = probe != 0
    assert torch.allclose(grads[0][on], grads[1][on], atol=1e-10) and grads[0][on].abs().max() > 1e-3
    assert torch.all(grads[1][~on] == 0)                           # cells with h = 0 get no gradient (as relu gives)
