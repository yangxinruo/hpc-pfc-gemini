"""CA1 slot layer (model.ca1_slots; model spec v3.1 section 4.4, headings v3.3 section 5)."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.ca1_slots import SlotMemory, SlotParams

PRM = SlotParams(beta_h=16.0, tau_h=0.5, beta_x=50.0, tau_x=0.5, tau_write=0.5)
N_A, N_H, N_S, N_G = 12, 40, 16, 6
DT = torch.float64


def sparse_h(rng, n, nnz=5):
    """Non-negative codes with `nnz` active cells each, on disjoint cells for different rows."""
    h = np.zeros((n, N_H))
    for i in range(n):
        h[i, i * nnz:(i + 1) * nnz] = rng.uniform(0.2, 1.0, nnz)
    return torch.as_tensor(h)


def unit(rng, n, d):
    v = rng.choice([-1.0, 1.0], size=(n, d)) / np.sqrt(d)
    return torch.as_tensor(v)


def filled(key_nnz=8, heading=False, n=5, seed=0):
    """A batch-1 memory with n bindings at distinct places and contents; returns it with (h, g, x)."""
    rng = np.random.default_rng(seed)
    h, x, g = sparse_h(rng, n), unit(rng, n, N_S), torch.as_tensor(rng.standard_normal((n, N_G)))
    mem = SlotMemory.empty(1, N_A, N_H, N_S, N_G, PRM, key_nnz=key_nnz, heading=heading, dtype=DT)
    for i in range(n):
        mem, cell = mem.write(h[i:i + 1], g[i:i + 1], x[i:i + 1])
        assert cell.tolist() == [i]
    return mem, h, g, x


def np_cos(K, q, eps=1e-12):
    return K @ q / (np.linalg.norm(K, axis=1) * np.linalg.norm(q) + eps)


def np_attend(u, used, beta, tau):
    logits = np.concatenate([[beta * tau], np.where(used, beta * u, -np.inf)])
    e = np.exp(logits - logits.max())
    return e / e.sum()


def test_empty_memory_reads_blank():
    mem = SlotMemory.empty(3, N_A, N_H, N_S, N_G, PRM, key_nnz=8, dtype=DT)
    h, x = torch.rand(3, N_H, dtype=DT), torch.randn(3, N_S, dtype=DT)
    for query, gains in (("position", (1.0, 0.0)), ("content", (0.0, 1.0)), ("conj", (1.0, 1.0))):
        a = mem.attend(h, x, gains, query)
        assert a.shape == (3, N_A + 1)
        assert torch.equal(a[:, 0], torch.ones(3, dtype=DT)) and torch.all(a[:, 1:] == 0)
    a = mem.attend(h, None)
    assert torch.all(mem.read_x(a) == 0) and torch.all(mem.read_g(a) == 0)
    assert torch.equal(mem.mismatch(a, x), torch.ones(3, dtype=DT))
    assert mem.n_used.tolist() == [0, 0, 0]


@pytest.mark.parametrize("key_nnz", [8, 0])
def test_three_queries_match_the_formula(key_nnz):
    """attend, read_x, read_g and mismatch against a plain numpy version of spec 4.4.2 / 4.4.3."""
    mem, h, g, x = filled(key_nnz)
    rng = np.random.default_rng(1)
    used = mem.used[0].numpy()
    K_h = mem.keys_dense()[0].numpy()
    K_x, V_g = mem.K_x[0].numpy(), mem.V_g[0].numpy()
    np.testing.assert_allclose(K_h[:5], (h / h.norm(dim=1, keepdim=True)).numpy(), atol=1e-15)
    # a query between two stored places, with a content between two stored contents
    hq = (0.7 * h[1] + 0.3 * h[3]).numpy()
    xq = (0.8 * x[2] + 0.2 * torch.as_tensor(rng.standard_normal(N_S))).numpy()
    p, d = np_cos(K_h, hq), np_cos(K_x, xq)
    th, tx = torch.as_tensor(hq)[None], torch.as_tensor(xq)[None]
    lam = 0.3
    cases = (("position", (1.0, 0.0), p, PRM.beta_h, PRM.tau_h),
             ("content", (0.0, 1.0), d, PRM.beta_x, PRM.tau_x),
             ("content", (lam, 1.0), lam * p + d, PRM.beta_x, PRM.tau_x),
             ("conj", (1.0, 1.0), p + d, PRM.beta_h, 1 + PRM.tau_h))
    for query, gains, u, beta, tau in cases:
        ref = np_attend(u, used, beta, tau)
        a = mem.attend(th, tx, gains, query)[0].numpy()
        np.testing.assert_allclose(a, ref, atol=1e-14)
        assert abs(a.sum() - 1) < 1e-14
    assert torch.equal(mem.attend(th, tx, (1.0, 0.0)), mem.attend(th, None, (1.0, 0.0), "position"))     # inferred
    assert torch.equal(mem.attend(th, tx, (1.0, 1.0)), mem.attend(th, tx, (1.0, 1.0), "conj"))
    assert torch.equal(mem.attend(th, tx, (lam, 1.0)), mem.attend(th, tx, (lam, 1.0), "content"))
    a = mem.attend(th, None)
    an = a[0].numpy()
    np.testing.assert_allclose(mem.read_x(a)[0].numpy(), an[1:] @ K_x, atol=1e-14)
    np.testing.assert_allclose(mem.read_g(a)[0].numpy(), an[1:] @ V_g, atol=1e-14)
    np.testing.assert_allclose(mem.mismatch(a, tx)[0].numpy(), 1 - an[1:] @ d, atol=1e-14)


def test_hit_blank_and_mismatch_values():
    mem, h, g, x = filled()
    for i in range(5):
        a = mem.attend(h[i:i + 1], None)
        own = 1 / (1 + np.exp(-PRM.beta_h * (1 - PRM.tau_h)))        # the other keys share no cell: score 0
        others = 4 * np.exp(-PRM.beta_h * PRM.tau_h)
        assert abs(a[0, 1 + i].item() - 1 / (1 + (1 + others) * np.exp(-PRM.beta_h * (1 - PRM.tau_h)))) < 1e-12
        assert a[0, 1 + i] > 0.99 * own
        assert torch.allclose(mem.read_x(a), x[i:i + 1], atol=2e-3)
        assert mem.mismatch(a, x[i:i + 1]).item() < 2e-3                           # stored content: n ~ 0
        assert abs(mem.mismatch(a, -x[i:i + 1]).item() - 2) < 4e-3                 # opposite content: n ~ 2
    blank_h = torch.zeros(1, N_H, dtype=DT)
    blank_h[0, 30:35] = 1.0
    a = mem.attend(blank_h, None)
    assert a[0, 0] > 0.99 and mem.read_x(a).norm() < 0.01 and abs(mem.mismatch(a, x[:1]).item() - 1) < 0.01


def test_sparse_and_dense_keys_agree():
    ms, h, g, x = filled(key_nnz=8)
    md, *_ = filled(key_nnz=0)
    assert ms.K_idx is not None and ms.K_val.shape == (1, N_A, 8)
    assert md.K_idx is None and md.K_val.shape == (1, N_A, N_H)
    np.testing.assert_allclose(ms.keys_dense().numpy(), md.K_val.numpy(), atol=0)
    rng = np.random.default_rng(3)
    hq = torch.as_tensor(rng.uniform(0, 1, (1, N_H)))
    xq = torch.as_tensor(rng.standard_normal((1, N_S)))
    for gains, query in (((1.0, 0.0), "position"), ((0.0, 1.0), "content"), ((1.0, 1.0), "conj")):
        np.testing.assert_allclose(ms.attend(hq, xq, gains, query).numpy(), md.attend(hq, xq, gains, query).numpy(),
                                   atol=1e-14)


def test_write_three_outcomes():
    mem, h, g, x = filled(heading=True)
    before = {k: v.clone() for k, v in mem.tensors().items()}
    # 1. the same content at the same place: nothing is written, the same object comes back
    same, cell = mem.write(h[2:3], g[2:3], x[2:3])
    assert same is mem and cell.tolist() == [-1]
    # 2. another content at the same place: only that cell's content changes
    new_x = -x[4:5]
    over, cell = mem.write(h[2:3], g[2:3] + 1.0, new_x)
    assert cell.tolist() == [-1] and over is not mem
    assert over.K_val is mem.K_val and over.K_idx is mem.K_idx and over.V_g is mem.V_g and over.used is mem.used
    assert over.V_in is mem.V_in and over.V_out is mem.V_out
    assert torch.equal(over.K_x[0, 2], new_x[0])
    rows = [i for i in range(N_A) if i != 2]
    assert torch.equal(over.K_x[0, rows], mem.K_x[0, rows])
    # 3. a new place: the next unused cell gets everything at once
    rng = np.random.default_rng(5)
    h_new = torch.zeros(1, N_H, dtype=DT)
    h_new[0, 30:36] = torch.as_tensor(rng.uniform(0.2, 1, 6))
    v = torch.tensor([[0.0, -1.0]], dtype=DT)
    alloc, cell = over.write(h_new, g[:1] * 2, x[1:2], v_in=v)
    assert cell.tolist() == [5] and alloc.n_used.tolist() == [6]
    np.testing.assert_allclose(alloc.keys_dense()[0, 5].numpy(), (h_new / h_new.norm())[0].numpy(), atol=1e-15)
    assert torch.equal(alloc.K_x[0, 5], x[1]) and torch.equal(alloc.V_g[0, 5], g[0] * 2)
    assert torch.equal(alloc.V_in[0, 5], v[0]) and torch.all(alloc.V_out[0, 5] == 0)
    # nothing was modified in place
    for k, t in mem.tensors().items():
        assert torch.equal(t, before[k]), k


def test_write_threshold_separates_overwrite_from_allocate():
    """A place whose key cosine with a stored key is above tau_write overwrites that cell; below, it allocates."""
    mem, h, g, x = filled(key_nnz=12)
    other = torch.zeros(N_H, dtype=DT)
    other[30:35] = h[0, :5]

    def mix(c):   # a code with cosine c to h[0]
        return (c * h[0] / h[0].norm() + np.sqrt(1 - c * c) * other / other.norm())[None]

    near, cell = mem.write(mix(0.6), g[:1], -x[:1])
    assert cell.tolist() == [-1] and near.n_used.tolist() == [5] and torch.equal(near.K_x[0, 0], -x[0])
    far, cell = mem.write(mix(0.4), g[:1], -x[:1])
    assert cell.tolist() == [5] and far.n_used.tolist() == [6] and torch.equal(far.K_x[0, 0], x[0])
    # the same content at a near place (p + d > 1 + tau_w): not written
    same, cell = mem.write(mix(0.6), g[:1], x[:1])
    assert same is mem
    # the same content at a far place (p + d = 1.4 < 1.5): a new cell
    again, cell = mem.write(mix(0.4), g[:1], x[:1])
    assert cell.tolist() == [5]


def test_batched_write_equals_per_element_and_respects_the_mask():
    rng = np.random.default_rng(7)
    B, T = 4, 9
    h_all, x_all = sparse_h(rng, 6), unit(rng, 3, N_S)
    place = rng.integers(0, 6, (T, B))
    item = rng.integers(0, 3, (T, B))
    mask = rng.random((T, B)) < 0.7
    g_all = torch.as_tensor(rng.standard_normal((6, N_G)))
    mem = SlotMemory.empty(B, N_A, N_H, N_S, N_G, PRM, key_nnz=8, heading=True, dtype=DT)
    single = [SlotMemory.empty(1, N_A, N_H, N_S, N_G, PRM, key_nnz=8, heading=True, dtype=DT) for _ in range(B)]
    for t in range(T):
        v = torch.as_tensor(rng.standard_normal((B, 2)))
        mem, cell = mem.write(h_all[place[t]], g_all[place[t]], x_all[item[t]], torch.as_tensor(mask[t]), v_in=v)
        for b in range(B):
            if mask[t, b]:
                single[b], c = single[b].write(h_all[place[t, b]][None], g_all[place[t, b]][None],
                                               x_all[item[t, b]][None], v_in=v[b:b + 1])
                assert c.item() == cell[b].item()
            else:
                assert cell[b].item() == -1
    for b in range(B):
        for k, tns in single[b].tensors().items():
            got = mem.tensors()[k][b]
            if k == "K_idx":   # indices of zero-valued entries are arbitrary
                assert torch.equal(mem.keys_dense()[b], single[b].keys_dense()[0])
            else:
                assert torch.equal(got, tns[0]), k


def test_capacity_and_key_width_errors():
    mem = SlotMemory.empty(1, 2, N_H, N_S, N_G, PRM, key_nnz=8, dtype=DT)
    rng = np.random.default_rng(0)
    h, x = sparse_h(rng, 3), unit(rng, 3, N_S)
    g = torch.zeros(1, N_G, dtype=DT)
    for i in range(2):
        mem, _ = mem.write(h[i:i + 1], g, x[i:i + 1])
    with pytest.raises(RuntimeError, match="out of CA1 cells"):
        mem.write(h[2:3], g, x[2:3])
    mem.write(h[0:1], g, -x[0:1])       # an overwrite still works when full
    wide = torch.rand(1, N_H, dtype=DT) + 0.1
    with pytest.raises(RuntimeError, match="slot_key_nnz"):
        SlotMemory.empty(1, 4, N_H, N_S, N_G, PRM, key_nnz=8, dtype=DT).write(wide, g, x[:1])
    SlotMemory.empty(1, 4, N_H, N_S, N_G, PRM, key_nnz=0, dtype=DT).write(wide, g, x[:1])    # dense keys take any h


def test_headings_write_once_and_read():
    mem, h, g, x = filled(heading=True, n=0)
    v_in = torch.tensor([[1.0, 0.0]], dtype=DT)
    mem, c0 = mem.write(h_ := sparse_h(np.random.default_rng(0), 2)[:1], g_ := torch.zeros(1, N_G, dtype=DT),
                        x_ := unit(np.random.default_rng(0), 1, N_S), v_in=v_in)
    v_out = torch.tensor([[0.0, 1.0]], dtype=DT)
    mem2 = mem.set_out(c0, v_out)
    assert torch.equal(mem2.V_out[0, 0], v_out[0]) and torch.equal(mem2.V_in[0, 0], v_in[0])
    assert torch.all(mem.V_out == 0)                                           # not in place
    assert mem2.set_out(torch.tensor([-1]), v_out) is mem2                      # no cell: nothing
    assert mem2.set_out(c0, v_out, torch.tensor([False])) is mem2
    a = mem2.attend(h_, None)
    vi, vo = mem2.read_heading(a)
    w = a[0, 1].item()
    assert torch.allclose(vi, w * v_in) and torch.allclose(vo, w * v_out) and w > 0.99
    # an overwrite of the content leaves the headings alone
    mem3, _ = mem2.write(h_, g_, -x_, v_in=torch.tensor([[0.0, -1.0]], dtype=DT))
    assert mem3.V_in is mem2.V_in and mem3.V_out is mem2.V_out
    plain = SlotMemory.empty(1, N_A, N_H, N_S, N_G, PRM, dtype=DT)
    with pytest.raises(RuntimeError, match="no headings"):
        plain.read_heading(plain.attend(h_, None))


def test_expand_is_a_view_and_writes_stay_separate():
    mem, h, g, x = filled()
    ex = mem.expand(3)
    assert ex.batch == 3 and ex.K_x.shape[0] == 3
    a = ex.attend(h[:3], None)
    assert all(a[i, 1 + i] > 0.99 for i in range(3))
    new, cell = ex.write(h[:3], g[:3], -x[:3], torch.tensor([True, False, True]))
    assert torch.equal(new.K_x[0, 0], -x[0]) and torch.equal(new.K_x[1, 1], x[1]) and torch.equal(new.K_x[2, 2], -x[2])
    assert torch.equal(mem.K_x[0, 0], x[0])
    with pytest.raises(ValueError):
        ex.expand(2)


def test_gradients_are_finite_also_at_h_zero():
    mem, h, g, x = filled()
    hq = (0.6 * h[0:1] + 0.4 * h[1:2]).clone().requires_grad_(True)
    xq = x[0:1].clone().requires_grad_(True)
    a = mem.attend(hq, None)
    loss = (mem.read_x(a) * x[1:2]).sum() + mem.mismatch(a, xq).sum()
    loss.backward()
    assert torch.isfinite(hq.grad).all() and hq.grad.abs().max() > 0
    assert torch.isfinite(xq.grad).all() and xq.grad.abs().max() > 0
    # finite differences on the position pathway
    eps = 1e-6
    with torch.no_grad():
        fd = torch.zeros_like(hq)
        for i in range(10):
            d = torch.zeros_like(hq)
            d[0, i] = eps
            f = lambda hh: ((mem.read_x(mem.attend(hh, None)) * x[1:2]).sum()
                            + mem.mismatch(mem.attend(hh, None), xq).sum())
            fd[0, i] = (f(hq + d) - f(hq - d)) / (2 * eps)
    assert torch.allclose(fd[0, :10], hq.grad[0, :10], atol=1e-7)
    zero = torch.zeros(1, N_H, dtype=DT, requires_grad=True)
    a = mem.attend(zero, None)
    (a[:, 1:].sum() + mem.read_x(a).sum()).backward()
    assert torch.isfinite(zero.grad).all() and a[0, 0] > 0.99


def test_write_decision_ignores_gradients_but_values_keep_them():
    mem = SlotMemory.empty(1, N_A, N_H, N_S, N_G, PRM, key_nnz=8, dtype=DT)
    rng = np.random.default_rng(0)
    h = sparse_h(rng, 1)
    x = unit(rng, 1, N_S).clone().requires_grad_(True)
    mem, _ = mem.write(h, torch.zeros(1, N_G, dtype=DT), x)
    out = mem.read_x(mem.attend(h, None)).sum()
    out.backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
